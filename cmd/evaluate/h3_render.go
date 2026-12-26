package main

import (
	"bytes"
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
	"overgo/internal/worklease"
)

type referenceVideo struct{ path, audio string }

type videoReferenceID struct {
	Video artifact.ID `json:"video"`
	Audio artifact.ID `json:"audio,omitzero"`
}

type h3Request struct {
	latentvideo.Ref2VAPrompt
	references []artifact.ID
	videoIDs   []videoReferenceID
}

// Keep the original standalone sound and picture order. Each video has its
// own slot so a silent clip cannot shift the next clip's soundtrack.
func (r h3Request) bind(receipt map[string]any) {
	receipt["references"] = r.references
	if len(r.videoIDs) != 0 {
		receipt["video_references"] = r.videoIDs
	}
	receipt["audio_labels"] = r.Labels
}

func (o *evaluationTools) h3Request(ctx context.Context, pictures []image.Image, ids []artifact.ID, labels, frames int) (h3Request, error) {
	r := h3Request{Ref2VAPrompt: latentvideo.Ref2VAPrompt{
		Prompt: o.h3Image, Pictures: pictures, Labels: labels, PlatosKey: o.textEncoder != "",
	}}
	sound := func(path string) (media.DecodedAudio, artifact.ID, error) {
		raw, err := artifact.ReadContentFile(path)
		if err != nil {
			return media.DecodedAudio{}, artifact.ID{}, err
		}
		wave, err := latentvideo.DecodeRef2VASound(ctx, raw)
		if err != nil {
			return media.DecodedAudio{}, artifact.ID{}, err
		}
		id, err := artifact.IdentifyBytes(artifact.KindFile, raw)
		return wave, id, err
	}
	for _, path := range o.refAudio {
		wave, id, err := sound(path)
		if err != nil {
			return h3Request{}, err
		}
		r.Sounds = append(r.Sounds, wave)
		r.references = append(r.references, id)
	}
	r.references = append(r.references, ids...)
	if len(o.refVideos) == 0 {
		return r, nil
	}
	profile := latentvideo.Ref2VA()
	// Match the condition export's 15-second window and a shot's shorter target.
	limit := 15 * profile.FPS
	if frames != 0 {
		if frames < profile.FrameOffset || (frames-profile.FrameOffset)%profile.FrameStep != 0 {
			return h3Request{}, errors.New("Ref2VA: expected frames on the model's grid")
		}
		limit = min(limit, frames)
	}
	for _, video := range o.refVideos {
		raw, err := artifact.ReadContentFile(video.path)
		if err != nil {
			return h3Request{}, err
		}
		id, err := artifact.IdentifyBytes(artifact.KindFile, raw)
		if err != nil {
			return h3Request{}, err
		}
		// DecodeEncodedVideo samples GIFs by index, ignoring the 24 fps clock.
		if bytes.HasPrefix(raw, []byte("GIF8")) {
			return h3Request{}, errors.New("Ref2VA: GIF references cannot be sampled at 24 fps")
		}
		if w, h, ok := media.MP4Dimensions(raw); ok && max(w, h) > profile.MaxSide {
			return h3Request{}, fmt.Errorf("Ref2VA: %s exceeds %d pixels per side", video.path, profile.MaxSide)
		}
		decoded, err := media.DecodeEncodedVideo(ctx, raw, "", float64(profile.FPS), limit)
		if err != nil {
			return h3Request{}, fmt.Errorf("Ref2VA: decode %s: %w", video.path, err)
		}
		if len(decoded) < profile.FrameOffset {
			return h3Request{}, fmt.Errorf("Ref2VA: expected at least %d reference video frames", profile.FrameOffset)
		}
		size := decoded[0].Bounds().Size()
		if max(size.X, size.Y) > profile.MaxSide {
			return h3Request{}, fmt.Errorf("Ref2VA: %s exceeds %d pixels per side", video.path, profile.MaxSide)
		}
		clip := latentvideo.Ref2VAReferenceClip{Frames: decoded}
		binding := videoReferenceID{Video: id}
		if video.audio != "" {
			wave, audioID, err := sound(video.audio)
			if err != nil {
				return h3Request{}, err
			}
			clip.Sound, binding.Audio = &wave, audioID
		}
		r.Videos = append(r.Videos, clip)
		r.videoIDs = append(r.videoIDs, binding)
	}
	return r, nil
}

func (o *evaluationTools) renderH3(ctx context.Context, w, h int, r h3Request, binaryID artifact.ID, condition bool) error {
	root := o.modelPath
	files := latentimage.PackedFiles{
		Transformer: filepath.Join(root, "diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors"),
		TextEncoder: filepath.Join(root, "text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
		VAE:         filepath.Join(root, "vae", "minimax_h3_image_vae_fp16.safetensors"),
		Tokenizer:   filepath.Join(root, "tokenizers", "qwen25_tokenizer"),
	}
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
		paths, err := o.encoderInputs(files)
		if err != nil {
			return err
		}
		if !condition {
			paths = append(paths, files.Transformer, files.VAE)
		}
		if condition && (len(r.Pictures) != 0 || len(r.Videos) != 0) {
			paths = append(paths, latentvideo.FL2VAVideoPath(root))
		}
		if len(r.Sounds) != 0 || slices.ContainsFunc(r.Videos, func(v latentvideo.Ref2VAReferenceClip) bool { return v.Sound != nil }) {
			paths = append(paths, latentvideo.FL2VAAudioPath(root))
		}
		return identifyInputs(ctx, m, inputs, paths)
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
		ids, tags, err := latentvideo.WriteRef2VACondition(ctx, root, out, image.Pt(w, h), r.Ref2VAPrompt)
		if err != nil {
			return err
		}
		elapsed := time.Since(begin)
		id, err := artifact.IdentifyFile(artifact.KindFile, out)
		if err != nil {
			return err
		}
		receipt := map[string]any{
			"request": req, "text_encoder": o.textEncoder, "inputs": inputs, "output": id,
			"binary": binaryID, "base": runrecord.RunningCommit(), "encode_ns": elapsed, "tokens": ids, "minimax_token_tags": tags,
		}
		r.bind(receipt)
		return jsonfile.Write(filepath.Join(o.mediaOut, "condition.json"), receipt, 0644)
	}
	staged, stages := processmeasure.WithStages(ctx)
	begin := time.Now()
	draw, err := latentimage.DrawH3(staged, files, req, r.Pictures)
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
	receipt := map[string]any{"request": req, "inputs": inputs, "references": r.references, "output": artifact.SHA256Hex(draw.PNG), "binary": binaryID, "base": runrecord.RunningCommit(), "render_ns": elapsed, "stages": parts, "sigmas": draw.Sigmas}
	if err = jsonfile.Write(filepath.Join(o.mediaOut, "render.json"), receipt, 0644); err != nil {
		return err
	}
	fmt.Printf("%s: H3 Euler/simple %s\n", out, elapsed)
	return nil
}

// encoderInputs are the files the prompt's encoder reads: the 32B and its tokenizer, or with -text-encoder the Plato's
// Key adapter, its sink and every file of its donor's folder beside that tokenizer.
func (o *evaluationTools) encoderInputs(files latentimage.PackedFiles) ([]string, error) {
	paths := []string{files.TextEncoder, filepath.Join(files.Tokenizer, "merges.txt"), filepath.Join(files.Tokenizer, "vocab.json"), filepath.Join(files.Tokenizer, "tokenizer_config.json")}
	if o.textEncoder == "" {
		return paths, nil
	}
	key := latentimage.H3PlatosKeyFileset(o.modelPath)
	donor, err := os.ReadDir(key.Donor)
	paths[0] = key.Key
	paths = append(paths, key.Sink)
	for _, entry := range donor {
		paths = append(paths, filepath.Join(key.Donor, entry.Name()))
	}
	return paths, err
}

// identifyInputs records each file's identity in inputs under its name, a file of the Plato's Key donor's folder under
// the folder's name too, whose tokenizer files share their names with the 32B's.
func identifyInputs(ctx context.Context, m *discovery.Memo, inputs map[string]artifact.ID, paths []string) error {
	for _, p := range paths {
		id, _, err := m.Identify(ctx, p, artifact.KindFile)
		if err != nil {
			return err
		}
		name := filepath.Base(p)
		if _, held := inputs[name]; held {
			name = filepath.Join(filepath.Base(filepath.Dir(p)), name)
		}
		inputs[name] = id
	}
	return nil
}

// renderRef2VA draws BookStudio's two-pass shot (latentvideo.Ref2VA) under -media-out: each pass's condition and clip
// latent in its own directory, the first pass resized to the second canvas between them, and clip.mp4, the refined
// video with the first pass's audio; a later hop continues from -continue-tail pulled toward -drift's numbers, and
// -save-tail keeps tail.h3latent and, for a first hop, its drift numbers in drift.json. Each part of the shot is
// timed, and the device memory it held read, on one ledger.
func (o *evaluationTools) renderRef2VA(ctx context.Context, canvases [2]image.Point, frames int, r h3Request, binaryID artifact.ID) error {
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
		paths, err := o.encoderInputs(packed)
		if err != nil {
			return err
		}
		return identifyInputs(ctx, m, inputs, append(paths, packed.Transformer, packed.VAE, latentvideo.FL2VAAudioPath(o.modelPath), upscaler))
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
		Ref2VAPrompt: r.Ref2VAPrompt,
		Seed:         seed, Canvases: canvases, Frames: frames, Continuation: o.ref2vaTail, SaveTail: o.saveTail,
	}
	if o.drivingAudio != "" {
		raw, err := artifact.ReadContentFile(o.drivingAudio)
		if err != nil {
			return err
		}
		sound, _, err := media.DecodeAudio(ctx, raw, 4*uint64(len(raw)))
		if err != nil {
			return err
		}
		draw.DrivingAudio = &sound
		id, err := artifact.IdentifyBytes(artifact.KindFile, raw)
		if err != nil {
			return err
		}
		inputs["driving_audio"] = id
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
	up, down := driver.ProcessTransferBytes()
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
	if err := clips.DecodeRef2VA(staged, o.modelPath, out); err != nil {
		return err
	}
	sent, received := driver.ProcessTransferBytes()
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
	receipt := map[string]any{"prompt": o.h3Image, "text_encoder": o.textEncoder, "seed": seed, "canvases": canvases, "frames": frames, "steps": [2]int{len(profile.Sigmas) - 1, profile.RefineSteps}, "refine_denoise": profile.RefineDenoise, "refine_seed": seed + profile.RefineSeed, "inputs": inputs, "files": files, "binary": binaryID, "base": runrecord.RunningCommit(), "stages": stages, "peak_resident_bytes": resident}
	r.bind(receipt)
	receipt["device_upload_bytes"], receipt["device_download_bytes"] = sent-up, received-down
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
