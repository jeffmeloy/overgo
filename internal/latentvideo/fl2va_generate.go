package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/heldfile"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
)

// FL2VAFiles names the pruned Q4_K transformer, ConvRot encoder and turbo adapter.
func FL2VAFiles(root string) (latentimage.PackedFiles, string) {
	return latentimage.PackedFiles{
		Transformer: filepath.Join(root, "minimax_h3_fl2va_pruned-Q4_K_M.gguf"),
		TextEncoder: filepath.Join(root, "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors"),
		VAE:         FL2VAVideoPath(root),
	}, filepath.Join(root, "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")
}

// The server embeds Qwen2 tokenization in its binary. Use only the matching
// local vocabulary from Qwen3-VL-Embedding-2B, not the embedding model.
func fl2vaTokenizer() (string, error) {
	roots, err := dataroot.Resolve()
	if err != nil {
		return "", err
	}
	dir := roots.References("Qwen3-VL-Embedding-2B")
	return dir, boundFiles(map[string]string{
		filepath.Join(dir, "merges.txt"):            "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
		filepath.Join(dir, "tokenizer_config.json"): "355f2b4e5bad7b01f11ef6cb68ebc176f61b95c3276092ea225b1bea0e01e95c",
		filepath.Join(dir, "vocab.json"):            "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
	})
}

// boundFiles refuses a file whose bytes have another digest than the one its path is given with.
func boundFiles(files map[string]string) error {
	for path, want := range files {
		id, err := heldfile.Session.Identity(path)
		if err != nil {
			return err
		}
		if id.DigestHex() != want {
			return fmt.Errorf("H3: %s is not the file this code reads", path)
		}
	}
	return nil
}

func (o *FL2VAOutput) bindPrompt(ctx context.Context, store artifact.Repository, root string, def recipe.Definition) error {
	if !o.profile.Connector {
		return errors.New("FL2VA: missing text connector")
	}
	files, adapter := FL2VAFiles(root)
	dir, err := fl2vaTokenizer()
	if err != nil {
		return err
	}
	files.Tokenizer = dir
	o.files = files
	for i, slot := range []struct{ role, path string }{{"text_encoder/weights", files.TextEncoder}, {"transformer/weights", files.Transformer}, {"lora/weights", adapter}} {
		id, _ := def.Dependency(recipe.DependencyModel, uint32(i+1))
		if i == 2 {
			id, _ = def.PrimaryDependency(recipe.DependencyAdapter)
		}
		m, found, err := store.Manifest(ctx, id)
		if err != nil {
			return err
		}
		if !found || len(m.Components) != 1 || m.Components[0].Name != slot.role {
			return fmt.Errorf("FL2VA: missing bound %s", slot.role)
		}
		expected := m.Components[0].Artifact
		if i == 2 {
			fileID, err := artifact.NewID(artifact.KindFile, expected.Digest())
			if err != nil {
				return err
			}
			o.lora = latentimage.FlowLoRA{File: fileID, Path: adapter, Multiplier: 1}
			continue
		}
		if err := context.Cause(ctx); err != nil {
			return err
		}
		got, err := heldfile.Session.Identity(slot.path)
		if err != nil {
			return err
		}
		if got.Digest() != expected.Digest() {
			return fmt.Errorf("FL2VA: %s differs from binding", slot.role)
		}
	}
	return nil
}

type fl2vaPrepared struct {
	clip         FL2VAClip
	conditioning latentimage.FlowConditioning
	keys, hidden []float32
	tags         []int32
}

// Stored keyframes retain their artifact identities in the run input. Direct
// draws can still supply the original inline PNG bytes.
func (o FL2VAOutput) keyframe(ctx context.Context, value, role string) (image.Image, error) {
	if !strings.Contains(value, ":") {
		return latentimage.RequestPNG(value, role)
	}
	id, err := artifact.ParseID(value)
	if err != nil {
		return nil, err
	}
	img, _, err := readStoredPicture(ctx, o.store, id)
	return img, err
}

func (o FL2VAOutput) prepare(ctx context.Context, c FL2VAClip) (fl2vaPrepared, error) {
	p := fl2vaPrepared{clip: c}
	if err := c.Validate(); err != nil {
		return p, err
	}
	if !c.generate() {
		return p, nil
	}
	r := latentimage.FlowInputs{Video: o.profile, Width: c.Video.Width, Height: c.Video.Height, Frames: c.Video.Frames, FPS: o.profile.FPS, Steps: o.profile.Steps, Seed: c.Seed, LoRA: &o.lora}
	var err error
	if c.InitImage != "" {
		r.InitImage, err = o.keyframe(ctx, c.InitImage, "init_image")
		if err != nil {
			return p, err
		}
	}
	if c.EndImage != "" {
		r.EndImage, err = o.keyframe(ctx, c.EndImage, "end_image")
		if err != nil {
			return p, err
		}
	}
	p.conditioning, err = latentimage.BindFlowConditioning(o.files, r)
	if err != nil {
		return p, err
	}
	if len(p.conditioning.Pictures) > 0 {
		if !o.profile.Vision {
			return p, errors.New("FL2VA: missing vision tower")
		}
		p.keys, err = p.conditioning.Encode(ctx)
		if err != nil {
			return p, err
		}
	}
	if o.weights == nil {
		_, p.hidden, p.tags, err = FL2VAText(ctx, o.files.TextEncoder, o.files.Tokenizer, c.Prompt, p.conditioning.Pictures)
		return p, err
	}
	prompt, err := o.weights.tokenizer.Encode(o.files.Tokenizer, c.Prompt, p.conditioning.Pictures)
	if err != nil {
		return p, err
	}
	var load sync.WaitGroup
	var loadErr error
	if o.weights.transformer.session == nil {
		load.Go(func() { loadErr = o.placeFirstDraw(ctx, p.conditioning, c.Video, prompt.Tags) })
	}
	_, p.hidden, p.tags, err = encodeFL2VAText(ctx, o.files.TextEncoder, prompt, p.conditioning.Pictures, o.weights)
	load.Wait()
	if text := o.weights.text; text != nil && err == nil && loadErr == nil {
		denoiser := o.weights.transformer.session
		var fits bool
		if denoiser != nil {
			fits, err = fl2vaRoom(ctx, text, denoiser.StaticBytes())
		}
		if !fits {
			err = errors.Join(err, text.Close())
			o.weights.text = nil
		}
	}
	if err != nil || loadErr != nil {
		err = errors.Join(err, o.weights.DropTransformer())
	}
	return p, errors.Join(err, loadErr)
}

// The denoiser's immutable inputs depend on the checkpoint, not the
// encoded prompt. Give the first draw the same lease a warm draw gets.
func (o FL2VAOutput) placeFirstDraw(ctx context.Context, c latentimage.FlowConditioning, v SourceVideo, tags []int32) (err error) {
	s, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return err
	}
	defer func() {
		if o.weights.transformer.session == nil {
			err = errors.Join(err, s.Close())
		}
	}()
	file, err := gguf.Open(o.files.Transformer)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	// Leave a second checkpoint's worth of free space for the concurrent
	// encoder and adapter. A capped draw must use the streamed path.
	var fits bool
	err = s.Do(ctx, func(state *device.State) error {
		info, err := state.Driver.DeviceInfo(0)
		if err != nil || info.BudgetBytes != 0 {
			return err
		}
		free, _, err := state.Driver.MemInfo()
		fits = file.DataSize <= free/2
		return err
	})
	if err != nil || !fits {
		return err
	}
	freq, err := fl2vaTable(file, "rope.inv_freq", 16)
	if err != nil {
		return err
	}
	layout, err := fl2vaSequence(v.Width, v.Height, v.Frames, len(tags), tags, c.Keyframes, freq)
	if err != nil {
		return err
	}
	g, err := compileFL2VADiT(file, c, layout)
	if err != nil {
		return err
	}
	if err := g.bind(ctx, s, o.files.Transformer, file); err != nil {
		return err
	}
	o.weights.transformer = fl2vaResident{s, g.program}
	return nil
}

func (o FL2VAOutput) integrate(ctx context.Context, p fl2vaPrepared) (fl2vaTracks, error) {
	if p.clip.generate() {
		if err := o.sample(ctx, &p); err != nil {
			return fl2vaTracks{}, err
		}
	}
	tracks := fl2vaTracks{clip: p.clip}
	if o.profile.Audio && !p.clip.Silent {
		latent, frames := p.clip.AudioLatent, p.clip.Video.Frames
		tracks.audio = func(ctx context.Context) (media.DecodedAudio, error) {
			return o.decodeAudio(ctx, latent, frames, o.profile.FPS)
		}
	}
	return tracks, nil
}

func (o FL2VAOutput) sample(ctx context.Context, p *fl2vaPrepared) (err error) {
	clip := &p.clip
	v := clip.Video
	d, err := openFL2VADiT(ctx, o.weights, o.files.Transformer, p.conditioning, p.keys, p.hidden, p.tags, v.Width, v.Height, v.Frames)
	if err != nil {
		return err
	}

	// pipeline/video.cpp packs audio channels after the video, followed by
	// padding never read by either head. Philox assigns one sequence per value.
	n := d.layout.video * fl2vaDiTFeatures
	draw := latentimage.FlowDraw{Sigmas: latentimage.DiscreteSigmas(o.profile.Steps, 1000, o.profile.Shift, false), Latent: make([]float32, n+d.layout.audio*audioChannels)}
	sampling.FillPlanarNormalNoise(draw.Latent, uint64(clip.Seed))
	// The first prediction allocates the largest denoising workspace.
	// Only then place the decoder alongside the remaining identical steps.
	place := o.profile.TiledVAE && o.weights != nil && o.weights.decoder.graph == nil && d.stream == nil
	var upload sync.WaitGroup
	var decoder fl2vaDecoder
	var loadErr error
	defer func() {
		upload.Wait()
		err = errors.Join(err, loadErr)
		err = errors.Join(err, d.finish(ctx, o.weights, err == nil))
		if decoder.graph != nil {
			if err == nil && o.weights.transformer.session != nil {
				o.weights.decoder = decoder
			} else {
				err = errors.Join(err, decoder.session.Close())
			}
		}
	}()
	err = draw.Integrate(ctx, func(ctx context.Context, _, z []float32, sigma float32) ([]float32, error) {
		dv, da, err := d.predict(ctx, z[:n], z[n:], sigma)
		if err != nil {
			return nil, err
		}
		if place {
			place = false
			room, err := fl2vaRoom(ctx, d.session, 0)
			if err != nil {
				return nil, err
			}
			if room {
				upload.Go(func() { decoder, loadErr = o.openVideo(ctx, v, 0) })
			}
		}
		return append(dv, da...), nil
	})
	if err != nil {
		return err
	}
	clip.VideoLatent = draw.Latent[:n:n]
	if o.profile.Audio {
		// H3AVFlowDenoiser::process_latent_out restores the audio clock.
		clip.AudioLatent = draw.Latent[n:]
		for i := range clip.AudioLatent {
			clip.AudioLatent[i] *= fl2vaAudioShift / o.profile.Shift
		}
	}
	return nil
}
