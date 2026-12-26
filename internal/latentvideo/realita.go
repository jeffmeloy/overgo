package latentvideo

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"

	"overgo/internal/capabilityruntime"
	"overgo/internal/heldfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/safetensors"
)

// RealitaRequest drives one RefA2V turn. Prompt describes the portrait
// and scene, Motion the action throughout. BudgetBytes optionally limits
// each video VAE session. The caller owns the portrait and original PCM.
type RealitaRequest media.AvatarRequest

type RealitaFrame = media.AvatarFrame

// RealitaRenderer binds the live video catalog to the MP4 renderer's frame source.
func RealitaRenderer() media.AvatarRenderer {
	prepared := realitaConditioning{live: true}
	return media.AvatarRenderer{
		Plan: func(r media.AvatarRequest) (media.AvatarClock, error) {
			plan, err := RealitaRequest(r).plan()
			return plan.AvatarClock, err
		},
		Stream: func(ctx context.Context, root string, r media.AvatarRequest, sink func(media.AvatarFrame) error) error {
			return prepared.stream(ctx, root, RealitaRequest(r), sink)
		},
	}
}

func (r RealitaRequest) plan() (RealitaPlan, error) {
	if r.Portrait == nil || r.Portrait.Bounds().Empty() || strings.TrimSpace(r.Prompt) == "" || strings.TrimSpace(r.Motion) == "" || r.Seed < 0 {
		return RealitaPlan{}, errors.New("realita: expected a portrait, global and motion prompts and nonnegative seed")
	}
	if _, _, err := performanceGrid(r.DrivingAudio); err != nil {
		return RealitaPlan{}, err
	}
	samples, rate := len(r.DrivingAudio.Samples)/int(r.DrivingAudio.Format.Channels), int(r.DrivingAudio.Format.SampleRate)
	if r.NextSpeech != nil {
		if samples > media.AvatarSpeechSeconds*rate {
			return RealitaPlan{}, errors.New("realita: first block exceeds live speech limit")
		}
		samples = media.AvatarSpeechSeconds * rate
	}
	p, err := NewRealitaSpeechPlan(samples, rate)
	if err != nil {
		return RealitaPlan{}, err
	}
	if max(r.Width, r.Height, r.Portrait.Bounds().Dx(), r.Portrait.Bounds().Dy()) > Ref2VA().MaxSide {
		return RealitaPlan{}, errors.New("realita: expected portrait and canvas sides up to 4096")
	}
	return p, FL2VA(false, false, false).CheckClip(r.Width, r.Height, p.Frames, refFPS)
}

// Comfy-Org/SenseNova-Realita 067a6670a4e3ea461782b2179d29a0601dc6a32c,
// paired with BookStudio's Qwen3-VL 32B and H3 video and audio VAEs.
func realitaFiles(root string) (latentimage.PackedFiles, error) {
	files, _ := Ref2VAFiles(root)
	files.Transformer = filepath.Join(root, "diffusion_models", "minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors")
	return files, boundFiles(map[string]string{
		files.Transformer:    "98abf2489c2b8ec98592bf93378e885cdb255dfdb3d2b7dea45e70bdcb5bb8f7",
		files.TextEncoder:    "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
		files.VAE:            strings.TrimPrefix(ref2vaVideoVAE, "file:sha256:"),
		FL2VAAudioPath(root): strings.TrimPrefix(ref2vaAudioVAE, "file:sha256:"),
		filepath.Join(files.Tokenizer, "vocab.json"):            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
		filepath.Join(files.Tokenizer, "merges.txt"):            "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
		filepath.Join(files.Tokenizer, "tokenizer_config.json"): "49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db",
	})
}

// Remember only the most recent turn's immutable conditioning on the host.
// realitaFiles checks the same pinned model bytes before every lookup.
// Audio, sampling seed and generation history belong to the new turn.
type realitaConditioning struct {
	live bool
	last atomic.Pointer[realitaPrepared]
}

type realitaKey struct {
	portrait       [sha256.Size]byte
	width, height  int
	prompt, motion string
}
type realitaPrepared struct {
	key    realitaKey
	av     latentimage.H3AVRequest
	motion []float32
	tags   []int32
}

func (r RealitaRequest) conditionKey() realitaKey {
	return realitaKey{media.PixelDigest(r.Portrait), r.Width, r.Height, r.Prompt, r.Motion}
}

func (p *realitaConditioning) prepare(ctx context.Context, files latentimage.PackedFiles, r RealitaRequest) (*realitaPrepared, error) {
	if err := context.Cause(ctx); err != nil {
		return nil, err
	}
	key := r.conditionKey()
	if prev := p.last.Load(); prev != nil && prev.key == key {
		return prev, nil
	}
	defer processmeasure.Stage(ctx, "Realita conditioning")()
	request := latentimage.Request{Width: r.Width, Height: r.Height, Prompt: r.Prompt}
	av, motion, tags, err := latentimage.ConditionRealita(ctx, files, request, r.Portrait, r.Motion, r.BudgetBytes)
	if err != nil {
		return nil, fmt.Errorf("realita conditioning: %w", err)
	}
	next := &realitaPrepared{key, av, motion, tags}
	p.last.Store(next)
	return next, nil
}

// Only a live renderer lends its idle transformer to the next turn.
// Take it out of the idle slot before any work, so eviction never closes an
// active draw. A different portrait must have the card free for its encoder.
type realitaIdle struct {
	prepared     *realitaPrepared
	path         string
	seed         int64
	model        *latentimage.Realita
	codec        fl2vaDecoder
	audioWeights map[string][]float32
	release      func() error
}

func (idle *realitaIdle) close() error {
	return errors.Join(idle.codec.session.Close(), idle.model.Close(), idle.release())
}

var idleRealita atomic.Pointer[realitaIdle]
var registerRealita = sync.OnceFunc(func() {
	capabilityruntime.ReleasesIdle(func(context.Context) (int, error) {
		if idle := idleRealita.Swap(nil); idle != nil {
			return 1, idle.close()
		}
		return 0, nil
	})
})

// A failed bind or cache copy joins its error with the release result.
// Even a successful release leaves a one-element errors.Join wrapper.
// Never treat cancellation plus another failure as a reusable session.
func cleanRealitaStop(ctx context.Context, err error) bool {
	if ctx.Err() != context.Canceled {
		return false
	}
	for err != nil && err != context.Canceled {
		joined, ok := err.(interface{ Unwrap() []error })
		if !ok || len(joined.Unwrap()) != 1 {
			return false
		}
		err = joined.Unwrap()[0]
	}
	return true
}

// StreamRealita delivers frames on a 24 Hz clock from the first complete seven-latent
// window onward. A sink error or cancellation stops the next frame and
// all future denoising. Only the original audio belongs in playback.
func StreamRealita(ctx context.Context, root string, r RealitaRequest, sink func(RealitaFrame) error) error {
	var one realitaConditioning
	return one.stream(ctx, root, r, sink)
}

func (p *realitaConditioning) stream(ctx context.Context, root string, r RealitaRequest, sink func(RealitaFrame) error) (err error) {
	if err = context.Cause(ctx); err != nil {
		return err
	}
	if sink == nil || root == "" {
		return errors.New("realita: missing model root or frame sink")
	}
	plan, err := r.plan()
	if err != nil {
		return err
	}
	release, err := heldfile.Session.Own(root)
	if err != nil {
		return err
	}
	defer func() {
		if release != nil {
			err = errors.Join(err, release())
		}
	}()
	files, err := realitaFiles(root)
	if err != nil {
		return err
	}
	idle := idleRealita.Swap(nil)
	live := p.live && r.BudgetBytes == 0
	if idle != nil && (!live || idle.path != files.Transformer || idle.seed != r.Seed || idle.prepared != p.last.Load() || idle.prepared.key != r.conditionKey()) {
		if err := idle.close(); err != nil {
			return err
		}
		idle = nil
	}
	if idle == nil {
		prepared, err := p.prepare(ctx, files, r)
		if err != nil {
			return err
		}
		idle = &realitaIdle{prepared: prepared, path: files.Transformer, seed: r.Seed}
	} else if err := idle.release(); err != nil {
		return errors.Join(err, idle.codec.session.Close(), idle.model.Close())
	}
	idle.release, release = release, nil
	var interrupted error
	// Return cancellation even when cleanup fails. Only a clean stop
	// between device operations can reuse an interrupted draw.
	defer func() {
		if interrupted != nil {
			err = errors.Join(err, interrupted)
		}
	}()
	defer func() {
		if live && err == nil && (ctx.Err() == nil || interrupted != nil) {
			registerRealita()
			if err = idle.codec.session.ReleaseStageMemory(); err == nil && idleRealita.CompareAndSwap(nil, idle) {
				return
			}
		}
		if idle.model == nil {
			err = errors.Join(err, idle.release())
		} else {
			err = errors.Join(err, idle.close())
		}
	}()
	prepared := idle.prepared
	av := prepared.av
	av.Seed, av.Frames, av.Ticks = r.Seed, plan.VideoLatents, plan.AudioLatents
	source, err := safetensors.OpenFile(FL2VAAudioPath(root))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	audioCtx, cancel := context.WithCancel(ctx)
	encoder := audioDecoder{ctx: audioCtx, source: source, weights: idle.audioWeights, streams: int(r.DrivingAudio.Format.Channels)}
	audio := make(chan realitaAudioChunk)
	go encoder.prepareAudio(plan, r, audio)
	defer func() {
		cancel()
		// Join before closing the weights or returning the borrowed samples.
		for range audio {
		}
		// The pinned codec is shared with the next turn. Speech samples,
		// activation buffers and feature history stay local to this draw.
		idle.audioWeights = encoder.weights
	}()
	end := processmeasure.Stage(ctx, "Realita prefill")
	if idle.model != nil {
		err = idle.model.Restart(ctx, av.Frames, av.Ticks)
	} else {
		idle.model, err = latentimage.OpenRealita(ctx, files.Transformer, av, prepared.motion, prepared.tags)
	}
	end()
	if err != nil {
		return fmt.Errorf("realita prefill: %w", err)
	}
	var speech []float32
	var final bool
	deliver := func(i int, rgb []float32, h, w int) error {
		err := sink(RealitaFrame{Index: i, SampleStart: plan.SampleAt(i), SampleEnd: plan.SampleAt(i + 1), RGB: rgb, Speech: speech, Final: final})
		if err == nil || err == context.Canceled && ctx.Err() == context.Canceled {
			interrupted = context.Cause(ctx)
			return interrupted
		}
		return err
	}
	// The decoder operates on seven latents regardless of turn length.
	// Share only its weights at the same resolution. All window state,
	// callback and cancellation belong to this request.
	var decoder *RealitaVideoDecoder
	if idle.codec.graph != nil {
		decoder = newRealitaVideo(ctx, r.Width, r.Height, plan, idle.codec.runWindow(ctx), deliver)
	} else {
		decoder, err = OpenRealitaVideo(ctx, root, r.Width, r.Height, plan, r.BudgetBytes, deliver)
		if err != nil {
			return err
		}
		idle.codec, decoder.release = decoder.codec, nil
	}
	defer func() { err = errors.Join(err, decoder.Close()) }()
	stopTurn := func() error {
		interrupted = context.Cause(ctx)
		return idle.model.ReleaseTurn()
	}
	for i := 0; i < plan.Chunks; i++ {
		if ctx.Err() != nil {
			return stopTurn()
		}
		end = processmeasure.Stage(ctx, "Realita audio wait")
		chunk, ok := <-audio
		end()
		if !ok {
			return stopTurn()
		}
		if cleanRealitaStop(ctx, chunk.err) {
			return stopTurn()
		}
		if chunk.err != nil {
			return fmt.Errorf("realita audio chunk %d: %w", i, chunk.err)
		}
		if chunk.final && !final {
			plan = chunk.plan
			if err := idle.model.EndSpeech(plan.VideoLatents, plan.AudioLatents); err != nil {
				return err
			}
			decoder.plan = plan
		}
		speech, final = chunk.speech, chunk.final
		end = processmeasure.Stage(ctx, "Realita sample")
		rows, err := idle.model.Sample(ctx, chunk.latent)
		end()
		// Worker.Do joins an accepted submission even on cancellation.
		if cleanRealitaStop(ctx, err) {
			return stopTurn()
		}
		if err != nil {
			return fmt.Errorf("realita video chunk %d: %w", i, err)
		}
		end = processmeasure.Stage(ctx, "Realita decode")
		err = decoder.Push(rows)
		end()
		if cleanRealitaStop(ctx, err) {
			return stopTurn()
		}
		if err != nil {
			return err
		}
	}
	err = decoder.Finish()
	if interrupted != nil {
		// The last sample has already released the turn.
		return nil
	}
	return err
}

// RenderRealita feeds the same frame stream and original audio to the MP4 muxer.
func RenderRealita(ctx context.Context, root string, r RealitaRequest) (EncodedVideo, error) {
	if r.NextSpeech != nil {
		return EncodedVideo{}, errors.New("realita: recording requires completed audio")
	}
	if _, err := r.plan(); err != nil {
		return EncodedVideo{}, err
	}
	tracks := fl2vaTracks{clip: FL2VAClip{Format: mp4Clip}, audio: func(context.Context) (media.DecodedAudio, error) { return r.DrivingAudio, nil }}
	return tracks.muxClip(ctx, refFPS, func(sink VideoFrameSink) error {
		return StreamRealita(ctx, root, r, func(f RealitaFrame) error { return sink(f.Index, f.RGB, r.Height, r.Width) })
	})
}
