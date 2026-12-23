package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/latentimage"
	"overgo/internal/safetensors"
	"overgo/internal/sampling"
	"overgo/internal/torchrng"
)

// ComfyUI 892d255e7's sampling of the MiniMax H3 audio-video model: comfy_extras/nodes_minimax_h3.py plays 24 frames a
// second, comfy/samplers.py's beta scheduler takes alpha and beta 0.6 over the model's 1000 noise levels, and
// comfy/supported_models.py's MiniMaxH3 shifts the video stream by 12 and the audio stream by 3, so the sampler carries
// the audio at their ratio.
const (
	refFPS    = 24
	refLevels = 1000
	refBeta   = 0.6
	refCarry  = float32(latentimage.H3VideoShift) / latentimage.H3AudioShift
)

// Ref2VASample is one sampling pass of the reference-to-video model.
type Ref2VASample struct {
	// Condition holds the Qwen3-VL states (conditioning [1,N,5120]), each token's modality (tags [N]) and the encoded
	// references in the prompt's order (picture.1 … [24,1,h,w] and audio.1 … [32,2,t]).
	Condition string
	// Start, where given, is the clip a refinement starts from in place of an empty one.
	Start string
	// Width, Height and Frames are the clip's pixels and frames.
	Width, Height, Frames int
	// Steps and Denoise are ComfyUI's BasicScheduler's: the last Steps of the int(Steps/Denoise) step schedule.
	Steps   int
	Denoise float64
	Seed    int64
}

// SampleRef2VA draws one Euler pass over the beta schedule from the int8 ConvRot transformer at path and writes the
// video [1,24,T,H,W] and audio [1,32,2,t] latents to output. No file it reads is modified.
func SampleRef2VA(ctx context.Context, path, output string, s Ref2VASample) (err error) {
	if _, err := os.Lstat(output); err == nil {
		return fmt.Errorf("%s: %w", output, os.ErrExist)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if !checked.PositiveInts(s.Width, s.Height, s.Frames, s.Steps) || s.Width%fl2vaStride != 0 || s.Height%fl2vaStride != 0 || s.Frames%fl2vaKeep != fl2vaOverlap || !(s.Denoise > 0 && s.Denoise <= 1) || s.Seed < 0 {
		return errors.New("Ref2VA: invalid canvas, frames, steps, denoise or seed")
	}
	r := latentimage.H3AVRequest{Width: s.Width / fl2vaStride, Height: s.Height / fl2vaStride, Frames: fl2vaLatentFrames(s.Frames), Ticks: audioTicks(s.Frames, refFPS), Seed: s.Seed}
	if err := readRef2VACondition(s.Condition, &r); err != nil {
		return err
	}
	table, err := sampling.ShiftedFlowTable(refLevels, latentimage.H3VideoShift)
	if err != nil {
		return err
	}
	sigmas, err := sampling.BetaSchedule(table, int(float64(s.Steps)/s.Denoise), refBeta, refBeta)
	if err != nil {
		return err
	}
	if len(sigmas) <= s.Steps {
		return errors.New("Ref2VA: the schedule holds fewer levels than the steps asked for")
	}
	draw := latentimage.FlowDraw{Sigmas: sigmas[len(sigmas)-1-s.Steps:]}
	video, audio := r.Frames*r.Height*r.Width*fl2vaChannels, r.Ticks*audioStreams*audioChannels
	// torch draws the video's noise and then the audio's from one generator.
	if draw.Latent, err = torchrng.CPUNormal(s.Seed, video+audio); err != nil {
		return err
	}
	start := make([]float32, video+audio)
	if s.Start != "" {
		if err := readRef2VAClip(s.Start, r, start); err != nil {
			return err
		}
	}
	// The sampler carries the audio stream scaled onto the video schedule, and starts from noise blended with the clip.
	for i, noise := range draw.Latent {
		draw.Latent[i] = draw.Sigmas[0]*noise + (1-draw.Sigmas[0])*start[i]
	}
	model, err := latentimage.OpenH3AV(ctx, path, r)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, model.Close(context.WithoutCancel(ctx))) }()
	err = draw.Integrate(ctx, func(ctx context.Context, _, latent []float32, sigma float32) ([]float32, error) {
		dv, da, err := model.Velocity(ctx, latent[:video], latent[video:], sigma)
		return append(dv, da...), err
	})
	if err != nil {
		return err
	}
	for i := video; i < len(draw.Latent); i++ {
		draw.Latent[i] /= refCarry
	}
	dir, err := os.MkdirTemp(filepath.Dir(output), ".sample-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	tmp := filepath.Join(dir, "clip.safetensors")
	shapes := map[string][]int{"video": {1, fl2vaChannels, r.Frames, r.Height, r.Width}, "audio": {1, audioChannels, audioStreams, r.Ticks}}
	if err := safetensors.Save(tmp, map[string][]float32{"video": draw.Latent[:video], "audio": draw.Latent[video:]}, shapes, nil); err != nil {
		return err
	}
	return os.Link(tmp, output)
}

func readRef2VACondition(path string, r *latentimage.H3AVRequest) (err error) {
	file, err := safetensors.OpenFile(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	read := func(name string, shape ...uint64) ([]float32, []uint64, error) {
		t, ok := file.Tensors[name]
		if !ok || t.DType != "F32" || len(t.Shape) != len(shape) {
			return nil, nil, fmt.Errorf("Ref2VA: condition holds no F32 %s of rank %d", name, len(shape))
		}
		for axis, size := range shape {
			if size != 0 && t.Shape[axis] != size {
				return nil, nil, fmt.Errorf("Ref2VA: condition %s has shape %v", name, t.Shape)
			}
		}
		values, err := safetensors.ReadF32(t)
		if err == nil && !checked.AllFinite32(values) {
			err = fmt.Errorf("Ref2VA: condition %s is not finite", name)
		}
		return values, t.Shape, err
	}
	tags, shape, err := read("tags", 0)
	if err != nil {
		return err
	}
	if r.Hidden, _, err = read("conditioning", 1, shape[0], 0); err != nil {
		return err
	}
	for _, tag := range tags {
		r.Tags = append(r.Tags, int32(tag))
	}
	for i := 1; ; i++ {
		name := fmt.Sprintf("picture.%d", i)
		if _, ok := file.Tensors[name]; !ok {
			break
		}
		latent, shape, err := read(name, fl2vaChannels, 1, 0, 0)
		if err != nil {
			return err
		}
		r.Pictures = append(r.Pictures, latentimage.H3AVReference{Latent: latent, Height: int(shape[2]), Width: int(shape[3])})
	}
	for i := 1; ; i++ {
		name := fmt.Sprintf("audio.%d", i)
		if _, ok := file.Tensors[name]; !ok {
			break
		}
		latent, _, err := read(name, audioChannels, audioStreams, 0)
		if err != nil {
			return err
		}
		r.Sounds = append(r.Sounds, latent)
	}
	if len(file.Tensors) != 2+len(r.Pictures)+len(r.Sounds) {
		return errors.New("Ref2VA: condition holds tensors other than conditioning, tags and numbered references")
	}
	return nil
}

// readRef2VAClip reads the clip a refinement starts from into the sampler's carrier, video then audio.
func readRef2VAClip(path string, r latentimage.H3AVRequest, carrier []float32) error {
	video, audio, grid, err := readRef2VALatents(path)
	if err != nil {
		return err
	}
	if grid != [4]int{r.Frames, r.Height, r.Width, r.Ticks} {
		return errors.New("Ref2VA: the starting clip is not this canvas's F32 video [1,24,T,H,W] and audio [1,32,2,t]")
	}
	copy(carrier, video)
	for i, x := range audio {
		carrier[len(video)+i] = x * refCarry
	}
	return nil
}

// readRef2VALatents reads a sampled clip, its video [1,24,T,H,W] and audio [1,32,2,t], and their grid T, H, W and t.
func readRef2VALatents(path string) (video, audio []float32, grid [4]int, err error) {
	clip, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, nil, grid, err
	}
	defer func() { err = errors.Join(err, clip.Close()) }()
	if _, ok := clip.Tensors["noise_mask"]; ok {
		return nil, nil, grid, errors.New("Ref2VA sampling would discard the motion noise_mask")
	}
	v, a := clip.Tensors["video"], clip.Tensors["audio"]
	if len(clip.Tensors) != 2 || v.DType != "F32" || a.DType != "F32" || len(v.Shape) != 5 || len(a.Shape) != 4 ||
		!slices.Equal(v.Shape[:2], []uint64{1, fl2vaChannels}) || !slices.Equal(a.Shape[:3], []uint64{1, audioChannels, audioStreams}) {
		return nil, nil, grid, errors.New("Ref2VA: the clip is not an F32 video [1,24,T,H,W] and audio [1,32,2,t]")
	}
	if video, err = safetensors.ReadF32(v); err != nil {
		return nil, nil, grid, err
	}
	if audio, err = safetensors.ReadF32(a); err != nil {
		return nil, nil, grid, err
	}
	if !checked.AllFinite32(video) || !checked.AllFinite32(audio) {
		return nil, nil, grid, errors.New("Ref2VA: nonfinite clip")
	}
	return video, audio, [4]int{int(v.Shape[2]), int(v.Shape[3]), int(v.Shape[4]), int(a.Shape[3])}, nil
}
