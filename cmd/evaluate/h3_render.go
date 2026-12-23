package main

import (
	"context"
	"errors"
	"fmt"
	"image"
	"path/filepath"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/worklease"
)

func (o *evaluationTools) renderH3(ctx context.Context, w, h int, pictures []image.Image, refs []artifact.ID, binaryID artifact.ID, condition bool, audio int, sounds []media.DecodedAudio) error {
	root := o.modelPath
	files := latentimage.PackedFiles{
		Transformer: filepath.Join(root, "diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors"),
		TextEncoder: filepath.Join(root, "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
		VAE:         filepath.Join(root, "vae", "minimax_h3_image_vae_fp16.safetensors"),
		Tokenizer:   filepath.Join(root, "tokenizers", "qwen25_tokenizer"),
	}
	// The references a Ref2VA draw pins are encoded by the video model's two codecs, not the still's.
	video, audible := filepath.Join(root, "vae", "minimax_h3_video_vae_fp16.safetensors"), filepath.Join(root, "vae", "minimax_h3_audio_vae_fp32.safetensors")
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	inputs := map[string]artifact.ID{}
	err = discovery.Remembered(ctx, db, func(m *discovery.Memo) error {
		paths := []string{files.TextEncoder, filepath.Join(files.Tokenizer, "merges.txt"), filepath.Join(files.Tokenizer, "vocab.json"), filepath.Join(files.Tokenizer, "tokenizer_config.json")}
		if !condition {
			paths = append(paths, files.Transformer, files.VAE)
		}
		if condition && len(pictures) != 0 {
			paths = append(paths, video)
		}
		if len(sounds) != 0 {
			paths = append(paths, audible)
		}
		for _, p := range paths {
			id, _, err := m.Identify(ctx, p, artifact.KindFile)
			if err != nil {
				return err
			}
			inputs[filepath.Base(p)] = id
		}
		return nil
	})
	if err = errors.Join(err, db.Close()); err != nil {
		return err
	}
	req := latentimage.Request{Prompt: o.h3Image, Seed: int64(o.captionSeed), Width: w, Height: h, Steps: 20}
	if condition {
		req.Steps, req.Seed = 0, 0
		begin := time.Now()
		ids, hidden, tags, err := latentimage.H3Ref2VACondition(ctx, files, req, pictures, audio)
		if err != nil {
			return err
		}
		// The file is what -sample-ref2va reads: the states, each token's modality and the numbered reference latents.
		tensors := map[string][]float32{"conditioning": hidden, "tags": make([]float32, len(tags))}
		shapes := map[string][]int{"conditioning": {1, len(ids), len(hidden) / len(ids)}, "tags": {len(tags)}}
		for i, tag := range tags {
			tensors["tags"][i] = float32(tag)
		}
		latents, err := latentimage.H3Ref2VAPictures(ctx, video, req, pictures)
		if err != nil {
			return err
		}
		for i, latent := range latents {
			name := fmt.Sprintf("picture.%d", i+1)
			tensors[name], shapes[name] = latent.Latent, []int{len(latent.Latent) / (latent.Height * latent.Width), 1, latent.Height, latent.Width}
		}
		for i, sound := range sounds {
			name := fmt.Sprintf("audio.%d", i+1)
			if tensors[name], shapes[name], err = latentvideo.EncodeRef2VAAudio(ctx, audible, sound); err != nil {
				return err
			}
		}
		elapsed := time.Since(begin)
		out := filepath.Join(o.mediaOut, "condition.safetensors")
		if err := safetensors.Save(out, tensors, shapes, nil); err != nil {
			return err
		}
		id, err := artifact.IdentifyFile(artifact.KindFile, out)
		if err != nil {
			return err
		}
		return jsonfile.Write(filepath.Join(o.mediaOut, "condition.json"), map[string]any{
			"request": req, "inputs": inputs, "references": refs, "audio_labels": audio, "output": id,
			"binary": binaryID, "base": runrecord.RunningCommit(), "encode_ns": elapsed, "tokens": ids, "minimax_token_tags": tags,
		}, 0644)
	}
	staged, stages := processmeasure.WithStages(ctx)
	begin := time.Now()
	draw, err := latentimage.DrawH3(staged, files, req, pictures)
	if err != nil {
		return err
	}
	elapsed := time.Since(begin)
	parts, err := stages.Parts()
	if err != nil {
		return err
	}
	out := filepath.Join(o.mediaOut, "output.png")
	if err = atomicfile.Write(out, draw.PNG, 0644); err != nil {
		return err
	}
	receipt := map[string]any{"request": req, "inputs": inputs, "references": refs, "output": artifact.SHA256Hex(draw.PNG), "binary": binaryID, "base": runrecord.RunningCommit(), "render_ns": elapsed, "stages": parts, "sigmas": draw.Sigmas}
	if err = jsonfile.Write(filepath.Join(o.mediaOut, "render.json"), receipt, 0644); err != nil {
		return err
	}
	fmt.Printf("%s: H3 Euler/simple %s\n", out, elapsed)
	return nil
}

// checkH3 matches a saved draw to the prompt, original model files, reference
// order and output without reading the weight payloads or occupying the card.
func (o *evaluationTools) checkH3(w, h int, refs []artifact.ID) error {
	var saved struct {
		flowReceipt
		Inputs map[string]artifact.ID
		Output string
		Sigmas []float32
	}
	if err := jsonfile.Decode(filepath.Join(o.referenceRender, "render.json"), &saved); err != nil {
		return err
	}
	r := saved.Request
	if !worklease.ValidCommit(saved.Base) || saved.Base != o.referenceBase || saved.Binary.Kind() != artifact.KindFile || r.Width != w || r.Height != h || r.Steps != 20 || r.Seed != int64(o.captionSeed) || r.Prompt != o.h3Image || !slices.Equal(saved.References, refs) || len(saved.Sigmas) != 21 || saved.Sigmas[0] != 1 || saved.Sigmas[20] != 0 {
		return errors.New("H3: base, request, references or schedule differ")
	}
	for i := 1; i < len(saved.Sigmas); i++ {
		if !(saved.Sigmas[i] < saved.Sigmas[i-1]) {
			return errors.New("H3: invalid Euler interval")
		}
	}
	for name, digest := range map[string]string{
		"minimax_h3_image_pruned_int8_convrot.safetensors": "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622",
		"qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors":     "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
		"minimax_h3_image_vae_fp16.safetensors":            "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af",
		"vocab.json":                                       "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
		"merges.txt":                                       "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
		"tokenizer_config.json":                            "49292bd4a58a43382bf01311bc3ed7a151a7f16fe07d155e900ea1af281555db",
	} {
		if saved.Inputs[name].DigestHex() != digest {
			return fmt.Errorf("H3: changed %s", name)
		}
	}
	output, err := artifact.IdentifyFile(artifact.KindFile, filepath.Join(o.referenceRender, "output.png"))
	if err != nil {
		return err
	}
	if saved.Output != output.DigestHex() {
		return errors.New("H3: changed output")
	}
	return nil
}
