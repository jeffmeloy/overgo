package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"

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
	return media.AvatarRenderer{
		Plan: func(r media.AvatarRequest) (media.AvatarClock, error) {
			plan, err := RealitaRequest(r).plan()
			return plan.AvatarClock, err
		},
		Stream: func(ctx context.Context, root string, r media.AvatarRequest, sink func(media.AvatarFrame) error) error {
			return StreamRealita(ctx, root, RealitaRequest(r), sink)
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
	p, err := NewRealitaSpeechPlan(len(r.DrivingAudio.Samples)/int(r.DrivingAudio.Format.Channels), int(r.DrivingAudio.Format.SampleRate))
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

// StreamRealita delivers 24 fps from the first complete seven-latent
// window onward. A sink error or cancellation stops the next frame and
// all future denoising. Only the original audio belongs in playback.
func StreamRealita(ctx context.Context, root string, r RealitaRequest, sink func(RealitaFrame) error) (err error) {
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
	defer func() { err = errors.Join(err, release()) }()
	files, err := realitaFiles(root)
	if err != nil {
		return err
	}
	request := latentimage.Request{Width: r.Width, Height: r.Height, Seed: r.Seed, Prompt: r.Prompt}
	end := processmeasure.Stage(ctx, "Realita conditioning")
	av, motion, tags, err := latentimage.ConditionRealita(ctx, files, request, r.Portrait, r.Motion, r.BudgetBytes)
	end()
	if err != nil {
		return fmt.Errorf("realita conditioning: %w", err)
	}
	av.Frames, av.Ticks = plan.VideoLatents, plan.AudioLatents
	end = processmeasure.Stage(ctx, "Realita prefill")
	model, err := latentimage.OpenRealita(ctx, files.Transformer, av, motion, tags)
	end()
	if err != nil {
		return fmt.Errorf("realita prefill: %w", err)
	}
	defer func() { err = errors.Join(err, model.Close()) }()
	source, err := safetensors.OpenFile(FL2VAAudioPath(root))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	encoder := audioDecoder{ctx: ctx, source: source}
	decoder, err := OpenRealitaVideo(ctx, root, r.Width, r.Height, plan, r.BudgetBytes, func(i int, rgb []float32, h, w int) error {
		return sink(RealitaFrame{Index: i, SampleStart: plan.SampleAt(i), SampleEnd: plan.SampleAt(i + 1), RGB: rgb})
	})
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, decoder.Close()) }()
	for i := range plan.Chunks {
		if err := context.Cause(ctx); err != nil {
			return err
		}
		chunk, err := plan.Chunk(i)
		if err != nil {
			return err
		}
		end = processmeasure.Stage(ctx, "Realita audio")
		audio, err := encoder.driving(r.DrivingAudio, chunk)
		end()
		if err != nil {
			return fmt.Errorf("realita audio chunk %d: %w", i, err)
		}
		end = processmeasure.Stage(ctx, "Realita sample")
		rows, err := model.Sample(ctx, audio)
		end()
		if err != nil {
			return fmt.Errorf("realita video chunk %d: %w", i, err)
		}
		end = processmeasure.Stage(ctx, "Realita decode")
		err = decoder.Push(rows)
		end()
		if err != nil {
			return err
		}
	}
	return decoder.Finish()
}

// RenderRealita feeds the same frame stream and original audio to the MP4 muxer.
func RenderRealita(ctx context.Context, root string, r RealitaRequest) (EncodedVideo, error) {
	if _, err := r.plan(); err != nil {
		return EncodedVideo{}, err
	}
	tracks := fl2vaTracks{clip: FL2VAClip{Format: mp4Clip}, audio: func(context.Context) (media.DecodedAudio, error) { return r.DrivingAudio, nil }}
	return tracks.muxClip(ctx, refFPS, func(sink VideoFrameSink) error {
		return StreamRealita(ctx, root, r, func(f RealitaFrame) error { return sink(f.Index, f.RGB, r.Height, r.Width) })
	})
}
