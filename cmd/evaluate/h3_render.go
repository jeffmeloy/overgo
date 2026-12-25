package main

import (
	"context"
	"errors"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/atomicfile"
	"overgo/internal/cuda/driver"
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
	platosKey := latentimage.H3PlatosKeyFileset(root)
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
		if o.textEncoder != "" {
			donor, err := os.ReadDir(platosKey.Donor)
			if err != nil {
				return err
			}
			paths[0] = platosKey.Key
			paths = append(paths, platosKey.Sink)
			for _, entry := range donor {
				paths = append(paths, filepath.Join(platosKey.Donor, entry.Name()))
			}
		}
		for _, p := range paths {
			id, _, err := m.Identify(ctx, p, artifact.KindFile)
			if err != nil {
				return err
			}
			name := filepath.Base(p)
			if filepath.Dir(p) == platosKey.Donor {
				name = filepath.Join(filepath.Base(platosKey.Donor), name)
			}
			inputs[name] = id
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
		// The file is what -sample-ref2va reads: the states, each token's modality and the numbered reference latents.
		out := filepath.Join(o.mediaOut, "condition.safetensors")
		var ids, tags []int32
		if o.textEncoder != "" {
			ids, tags, err = writePlatosKeyCondition(ctx, platosKey, video, req, pictures, audio, out)
		} else {
			ids, tags, err = latentvideo.WriteRef2VACondition(ctx, root, out, image.Pt(w, h), latentvideo.Ref2VAPrompt{Prompt: req.Prompt, Pictures: pictures, Labels: audio, Sounds: sounds})
		}
		if err != nil {
			return err
		}
		elapsed := time.Since(begin)
		id, err := artifact.IdentifyFile(artifact.KindFile, out)
		if err != nil {
			return err
		}
		return jsonfile.Write(filepath.Join(o.mediaOut, "condition.json"), map[string]any{
			"request": req, "text_encoder": o.textEncoder, "inputs": inputs, "references": refs, "audio_labels": audio, "output": id,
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

// renderRef2VA draws BookStudio's two-pass shot (latentvideo.Ref2VA) under -media-out: each pass's condition and clip
// latent in its own directory, the first pass resized to the second canvas between them, and clip.mp4, the refined
// video with the first pass's audio; a later hop continues from -continue-tail pulled toward -drift's numbers, and
// -save-tail keeps tail.h3latent and, for a first hop, its drift numbers in drift.json. Each part of the shot is
// timed, and the device memory it held read, on one ledger.
func (o *evaluationTools) renderRef2VA(ctx context.Context, canvases [2]image.Point, frames int, pictures []image.Image, refs []artifact.ID, binaryID artifact.ID, audio int, sounds []media.DecodedAudio) error {
	packed, upscaler := latentvideo.Ref2VAFiles(o.modelPath)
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
		tokenizer := []string{filepath.Join(packed.Tokenizer, "merges.txt"), filepath.Join(packed.Tokenizer, "vocab.json"), filepath.Join(packed.Tokenizer, "tokenizer_config.json")}
		for _, p := range append(tokenizer, packed.TextEncoder, packed.Transformer, packed.VAE, latentvideo.FL2VAAudioPath(o.modelPath), upscaler) {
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
	profile := latentvideo.Ref2VA()
	if inputs[filepath.Base(packed.Transformer)].DigestHex() != profile.Transformer {
		return errors.New("Ref2VA: expected the PRISM DMAD/PDMD int8 transformer")
	}
	seed, out := int64(o.captionSeed), filepath.Join(o.mediaOut, "clip.mp4")
	draw := latentvideo.Ref2VADraw{
		Ref2VAPrompt: latentvideo.Ref2VAPrompt{Prompt: o.h3Image, Pictures: pictures, Labels: audio, Sounds: sounds},
		Seed:         seed, Canvases: canvases, Frames: frames, Continuation: o.ref2vaTail, SaveTail: o.saveTail,
	}
	for _, p := range []string{o.ref2vaTail, o.ref2vaDrift} {
		if p == "" {
			continue
		}
		id, err := artifact.IdentifyFile(artifact.KindFile, p)
		if err != nil {
			return err
		}
		inputs[filepath.Base(p)] = id
	}
	if o.ref2vaDrift != "" {
		var stats [][]float64
		if err := jsonfile.Decode(o.ref2vaDrift, &stats); err != nil {
			return err
		}
		if draw.Drift, err = latentvideo.Ref2VADrift(stats); err != nil {
			return err
		}
	}
	staged, ledger := processmeasure.WithDeviceStages(ctx, driver.StagePeakBytes, driver.ResetStagePeakBytes)
	clips, err := latentvideo.SampleRef2VAShot(staged, o.modelPath, o.mediaOut, draw)
	if err != nil {
		return err
	}
	saved := []string{clips.First, clips.Upscaled, clips.Refined, out}
	if clips.Tail != "" {
		saved = append(saved, clips.Tail)
	}
	if clips.Reference != nil {
		reference := filepath.Join(o.mediaOut, "drift.json")
		if err := jsonfile.Write(reference, clips.Reference, 0644); err != nil {
			return err
		}
		saved = append(saved, reference)
	}
	clip, sound := clips.Saved()
	if err := latentvideo.DecodeRef2VA(staged, o.modelPath, clip, sound, out); err != nil {
		return err
	}
	stages, err := ledger.Parts()
	if err != nil {
		return err
	}
	resident, err := processmeasure.SelfPeakWorkingSet()
	if err != nil {
		return err
	}
	files := map[string]artifact.ID{}
	for _, p := range saved {
		id, err := artifact.IdentifyFile(artifact.KindFile, p)
		if err != nil {
			return err
		}
		name, err := filepath.Rel(o.mediaOut, p)
		if err != nil {
			return err
		}
		files[name] = id
	}
	receipt := map[string]any{"prompt": o.h3Image, "seed": seed, "canvases": canvases, "frames": frames, "steps": [2]int{len(profile.Sigmas) - 1, profile.RefineSteps}, "refine_denoise": profile.RefineDenoise, "refine_seed": seed + profile.RefineSeed, "inputs": inputs, "references": refs, "files": files, "binary": binaryID, "base": runrecord.RunningCommit(), "stages": stages, "peak_resident_bytes": resident}
	if err := jsonfile.Write(filepath.Join(o.mediaOut, "shot.json"), receipt, 0644); err != nil {
		return err
	}
	fmt.Printf("%s: %dx%d refined to %dx%d, %d frames\n", out, canvases[0].X, canvases[0].Y, canvases[1].X, canvases[1].Y, frames)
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

// writePlatosKeyCondition writes -condition-ref2va's file for a prompt, its pictures and audio labels through
// Qwen3.5-4B and the Plato's Key adapter in place of the 32B (latentimage.H3PlatosKey): the conditioning, each row's tag
// and each picture's latent from the video VAE at path video, what -sample-ref2va reads. It returns the rows' tokens and
// tags.
func writePlatosKeyCondition(ctx context.Context, files latentimage.H3PlatosKeyFiles, video string, req latentimage.Request, pictures []image.Image, audio int, out string) (_, _ []int32, err error) {
	key, err := latentimage.OpenH3PlatosKey(files)
	if err != nil {
		return nil, nil, err
	}
	text, err := key.Encode(ctx, req, pictures, audio)
	if err = errors.Join(err, key.Close()); err != nil {
		return nil, nil, err
	}
	rows := len(text.Rows)
	tensors := map[string][]float32{"conditioning": text.Hidden, "tags": make([]float32, rows)}
	shapes := map[string][]int{"conditioning": {1, rows, len(text.Hidden) / rows}, "tags": {rows}}
	for i, tag := range text.Tags {
		tensors["tags"][i] = float32(tag)
	}
	latents, err := latentimage.H3Ref2VAPictures(ctx, video, req, pictures)
	if err != nil {
		return nil, nil, err
	}
	for i, latent := range latents {
		name := fmt.Sprintf("picture.%d", i+1)
		tensors[name], shapes[name] = latent.Latent, []int{len(latent.Latent) / (latent.Height * latent.Width), 1, latent.Height, latent.Width}
	}
	return text.Rows, text.Tags, safetensors.Save(out, tensors, shapes, nil)
}
