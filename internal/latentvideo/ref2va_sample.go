package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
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

// BookStudio's hop overlap and SGUN b4330fd's drift correction (drift_correction.py) and saved tail (_copy_context_tail):
// a hop shares 22 pixel frames, the 7 latents they make at each end of a clip are left out of the drifting body, a
// body shorter than 3 latents is left alone, and a body's channel is rescaled by at most 0.8 to 1.25 and shifted by at
// most half its deviation, lerped in by a weight that rises over 5 latents to 0.35; a channel whose deviation is at
// most 1e-6 is left alone. A saved tail is the clip's last 39 frames, which SGUN keeps for any context up to them.
const (
	ref2vaContext    = 22
	ref2vaEdge       = 2 + (ref2vaContext-fl2vaOverlap)/fl2vaKeep*fl2vaAdvance
	ref2vaBodyMin    = 3
	ref2vaGainLow    = 0.8
	ref2vaGainHigh   = 1.25
	ref2vaRamp       = 5
	ref2vaWeight     = 0.35
	ref2vaFlat       = 1e-6
	ref2vaTailFrames = 39
)

// ref2vaFinished names the refined clip's end in a saved tail, beside the first pass's video and audio.
const ref2vaFinished = "finished"

// Ref2VASample is one sampling pass of the reference-to-video model.
type Ref2VASample struct {
	// Condition holds the Qwen3-VL states (conditioning [1,N,5120]), each token's modality (tags [N]) and the encoded
	// references in the prompt's order (picture.1 … [24,1,h,w] video.1 … [24,t,h,w], paired video.1.audio and audio.1 … [32,2,ticks]).
	Condition string
	// Start, where given, is the clip a refinement starts from in place of an empty one.
	Start string
	// Source supplies decoded video and audio in place of Start's saved latents.
	Source *Ref2VASource
	// Width, Height and Frames are the clip's pixels and frames.
	Width, Height, Frames int
	// Steps and Denoise are ComfyUI's BasicScheduler's: the last Steps of the int(Steps/Denoise) step schedule.
	Steps   int
	Denoise float64
	Seed    int64
	// Sigmas, where given, are the levels the pass steps through in place of the beta schedule's, Steps of them and a
	// last (ComfyUI's ManualSigmas).
	Sigmas []float32
	// Drift, where given, is hop 1's channel means and deviations (ref2vaDriftReference) that this clip's body is
	// pulled toward before it is saved.
	Drift *[2][fl2vaChannels]float32
	// Continuation, where given, is a previous hop's saved tail (writeRef2VATail) whose last ref2vaContext frames the
	// clip continues from.
	Continuation string
	// Opening, where given, is the clip's first latent frames, planar [24,frames,height,width], which the pass keeps
	// as they are and draws the rest to follow (ref2vaOpenings).
	Opening      []float32
	openingAudio latentimage.H3AudioOpening
	guide        *latentimage.H3AVTail
	// DrivingAudio holds the encoded performance for both passes, never noised or stepped.
	DrivingAudio []float32
}

// refFirstOffset is how far along the model's schedule ComfyUI 892d255e7's er_sde moves a first level of 1, where a
// flow's signal vanishes and its ratio to the noise is unbounded (offset_first_sigma_for_snr's percent_offset).
const refFirstOffset = 1e-4

// SampleRef2VA draws one pass from the int8 ConvRot transformer at path, by ER-SDE over the beta schedule or the
// sample's own levels, and writes the video [1,24,T,H,W] and audio [1,32,2,t] latents to output. No file it reads
// is modified.
func SampleRef2VA(ctx context.Context, path, output string, s Ref2VASample) (err error) {
	if _, err := os.Lstat(output); err == nil {
		return fmt.Errorf("%s: %w", output, os.ErrExist)
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if !checked.PositiveInts(s.Width, s.Height, s.Frames, s.Steps) || s.Width%fl2vaStride != 0 || s.Height%fl2vaStride != 0 || s.Frames%fl2vaKeep != fl2vaOverlap || !(s.Denoise > 0 && s.Denoise <= 1) || s.Seed < 0 ||
		s.Sigmas != nil && len(s.Sigmas) != s.Steps+1 {
		return errors.New("Ref2VA: invalid canvas, frames, steps, denoise, seed or levels")
	}
	r := latentimage.H3AVRequest{DrivingAudio: s.DrivingAudio, Width: s.Width / fl2vaStride, Height: s.Height / fl2vaStride, Frames: fl2vaLatentFrames(s.Frames), Ticks: audioTicks(s.Frames, refFPS), Seed: s.Seed}
	if err := readRef2VACondition(s.Condition, &r); err != nil {
		return err
	}
	if r.Location != nil && (s.Start != "" || s.Source != nil || s.Continuation != "" || len(s.Opening) != 0 || s.guide != nil) {
		return errors.New("Ref2VA: a location reference only conditions the opening pass")
	}
	held := r.Height * r.Width * fl2vaChannels
	if r.Held = len(s.Opening) / held; len(s.Opening) != r.Held*held {
		return errors.New("Ref2VA: the frames to open with are not this canvas's")
	}
	if s.DrivingAudio == nil {
		r.OpeningAudio = s.openingAudio
	}
	r.Guide = s.guide
	if r.Guide == nil && s.Continuation != "" {
		if r.Guide, err = readRef2VATail(s.Continuation, r); err != nil {
			return err
		}
	}
	table, err := sampling.ShiftedFlowTable(refLevels, latentimage.H3VideoShift)
	if err != nil {
		return err
	}
	sigmas := s.Sigmas
	if sigmas == nil {
		if sigmas, err = sampling.BetaSchedule(table, int(float64(s.Steps)/s.Denoise), refBeta, refBeta); err != nil {
			return err
		}
		if len(sigmas) <= s.Steps {
			return errors.New("Ref2VA: the schedule holds fewer levels than the steps asked for")
		}
	} else if err := sampling.ValidateFlowSigmas(sigmas); err != nil {
		return err
	}
	levels := slices.Clone(sigmas[len(sigmas)-1-s.Steps:])
	video, audio := r.Frames*r.Height*r.Width*fl2vaChannels, r.Ticks*audioStreams*audioChannels
	// torch draws the video's noise and then the audio's from one generator.
	latent, err := torchrng.CPUNormal(s.Seed, video+audio)
	if err != nil {
		return err
	}
	start := make([]float32, video+audio)
	if err := s.startClip(ctx, r, start); err != nil {
		return err
	}
	pinned := slices.Clone(s.Opening)
	latentimage.PinH3(pinned, ref2vaFrames(latent[:video], r.Frames, 0, r.Held))
	// The sampler carries the audio stream scaled onto the video schedule, and starts from noise blended with the clip.
	for i, noise := range latent {
		latent[i] = levels[0]*noise + (1-levels[0])*start[i]
	}
	model, err := latentimage.OpenH3AV(ctx, path, r)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, model.Close()) }()
	// Keep the same seeded video draw. Only synthesized sound belongs to the solver.
	if s.DrivingAudio != nil {
		latent = latent[:video]
	}
	if latent, err = ref2vaERSDE(ctx, model, levels, latent, video, s.Seed, s.Opening, pinned); err != nil {
		return err
	}
	for i := video; i < len(latent); i++ {
		latent[i] /= refCarry
	}
	latent = append(latent, s.DrivingAudio...)
	if s.Drift != nil {
		ref2vaDrift(latent[:video], r.Frames, r.Height*r.Width, *s.Drift)
	}
	dir, err := os.MkdirTemp(filepath.Dir(output), ".sample-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	tmp := filepath.Join(dir, "clip.safetensors")
	shapes := map[string][]int{"video": {1, fl2vaChannels, r.Frames, r.Height, r.Width}, "audio": {1, audioChannels, audioStreams, r.Ticks}}
	if err := safetensors.Save(tmp, map[string][]float32{"video": latent[:video], "audio": latent[video:]}, shapes, nil); err != nil {
		return err
	}
	return os.Link(tmp, output)
}

// ref2vaERSDE steps the packed latent, its first video values the video stream's, down levels with ER-SDE as ComfyUI
// 892d255e7's sample_er_sde does: a first level of 1 moves refFirstOffset along the video stream's schedule, each
// step's data prediction is the latent less its level times the velocity, rounded as torch rounds them, and each step
// but the last draws fresh noise over the whole pack from torch's CUDA generator seeded with the pass's seed. The frames
// the clip opens with go into the model pinned and out of every prediction as they are, as KSamplerX0Inpaint keeps what
// a noise mask holds.
func ref2vaERSDE(ctx context.Context, model *latentimage.H3AV, levels, latent []float32, video int, seed int64, opening, pinned []float32) (_ []float32, err error) {
	if levels[0] >= 1 {
		levels[0] = float32(sampling.PercentToFlowSigma(latentimage.H3VideoShift, refFirstOffset))
	}
	solver, err := sampling.NewHostERSDE(levels, sampling.ERSDEStages)
	if err != nil {
		return nil, err
	}
	noise := torchrng.NewStream(seed)
	defer func() { err = errors.Join(err, model.Do(context.WithoutCancel(ctx), noise.Close)) }()
	for step := range solver.Steps() {
		ref2vaOpen(latent[:video], pinned)
		dv, da, err := model.Velocity(ctx, latent[:video], latent[video:], levels[step])
		if err != nil {
			return nil, err
		}
		predicted := append(dv, da...)
		if len(predicted) != len(latent) {
			return nil, errors.New("Ref2VA: velocity and latent lengths differ")
		}
		for i, x := range latent {
			predicted[i] = x - float32(levels[step]*predicted[i])
		}
		ref2vaOpen(predicted[:video], opening)
		model.HoldSound(predicted[video:])
		var fresh []float32
		if solver.Draws(step) {
			fresh = make([]float32, len(latent))
			if err := model.Do(ctx, func(state *device.State) error { return noise.FillHost(state, fresh) }); err != nil {
				return nil, err
			}
		}
		if latent, err = solver.Step(latent, predicted, fresh); err != nil {
			return nil, err
		}
	}
	return latent, nil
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
	paired := 0
	if _, ok := file.Tensors["location.video"]; ok {
		video, shape, err := read("location.video", fl2vaChannels, 0, 352/fl2vaStride, 640/fl2vaStride)
		if err != nil {
			return err
		}
		sound, _, err := read("location.audio", audioChannels, audioStreams, 0)
		if err != nil {
			return err
		}
		if (shape[1] != 1 && shape[1] != 2 && shape[1] != 7) || len(sound) == 0 || len(sound) > audioChannels*audioStreams*audioTicks(8*refFPS, refFPS) {
			return errors.New("Ref2VA: location must come from a cut of up to eight seconds")
		}
		r.Location = &latentimage.H3AVVideoReference{Latent: video, Frames: int(shape[1]), Height: int(shape[2]), Width: int(shape[3]), Audio: sound}
		paired += 2
	}
	for i := 1; ; i++ {
		name := fmt.Sprintf("video.%d", i)
		if _, ok := file.Tensors[name]; !ok {
			break
		}
		latent, shape, err := read(name, fl2vaChannels, 0, 0, 0)
		if err != nil {
			return err
		}
		v := latentimage.H3AVVideoReference{Latent: latent, Frames: int(shape[1]), Height: int(shape[2]), Width: int(shape[3])}
		if i > 3 || v.Frames < 2 || (v.Frames-2)%fl2vaAdvance != 0 || v.Height%2 != 0 || v.Width%2 != 0 {
			return fmt.Errorf("Ref2VA: video reference %d off the H3 grid", i)
		}
		if _, ok := file.Tensors[name+".audio"]; ok {
			if v.Audio, _, err = read(name+".audio", audioChannels, audioStreams, 0); err != nil {
				return err
			}
			paired++
		}
		r.Videos = append(r.Videos, v)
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
	if len(file.Tensors) != 2+len(r.Pictures)+len(r.Sounds)+len(r.Videos)+paired {
		return errors.New("Ref2VA: condition holds tensors other than conditioning, tags and references")
	}
	return nil
}

// startClip puts either kind of starting clip into the sampler's carrier, video then audio.
func (s Ref2VASample) startClip(ctx context.Context, r latentimage.H3AVRequest, carrier []float32) error {
	var video, audio []float32
	var grid [4]int
	var err error
	switch {
	case s.Source != nil && s.Start != "":
		return errors.New("Ref2VA: supply either decoded frames or a saved starting clip")
	case s.Source != nil:
		video, audio, grid, err = s.encodeSource(ctx)
	case s.Start != "":
		video, audio, grid, _, err = readRef2VALatents(s.Start)
	default:
		return nil
	}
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

// readRef2VATail reads a previous hop's saved tail as the guide of the clip r draws, with BookStudio's context, and
// refuses one off the clip's grid, as SGUN refuses a resolution change. A tail whose metadata gives no overhang has
// the one its own frames leave, as SGUN's guide takes it.
func readRef2VATail(path string, r latentimage.H3AVRequest) (*latentimage.H3AVTail, error) {
	video, audio, grid, metadata, err := readRef2VALatents(path)
	if err != nil {
		return nil, err
	}
	if grid[1] != r.Height || grid[2] != r.Width {
		return nil, fmt.Errorf("Ref2VA: the tail's grid is %dx%d, the clip's %dx%d", grid[2], grid[1], r.Width, r.Height)
	}
	overhang := ref2vaOverhang(grid)
	if saved, ok := metadata["h3_audio_overhang"]; ok {
		if overhang, err = strconv.ParseFloat(saved, 64); err != nil {
			return nil, err
		}
	}
	return &latentimage.H3AVTail{Video: video, Frames: grid[0], Audio: audio, Overhang: overhang, Context: ref2vaContext}, nil
}

type ref2vaOpening struct {
	guide *latentimage.H3AVTail
	video [2][]float32
	sound latentimage.H3AudioOpening
}

// ref2vaOpenings are the frames a shot that continues from a saved tail opens each of its passes with: the last
// ref2vaContext frames of the tail's first pass and of its refined clip, each on its own canvas. A tail that keeps no
// refined end, as SGUN writes one, only guides the first pass.
func ref2vaOpenings(path string, canvases [2]image.Point, frames int) (openings ref2vaOpening, err error) {
	tail, err := safetensors.OpenFile(path)
	if err != nil {
		return openings, err
	}
	defer func() { err = errors.Join(err, tail.Close()) }()
	if _, ok := tail.Tensors[ref2vaFinished]; !ok {
		return openings, nil
	}
	r := latentimage.H3AVRequest{Height: canvases[0].Y / fl2vaStride, Width: canvases[0].X / fl2vaStride, Frames: fl2vaLatentFrames(frames)}
	guide, err := readRef2VATail(path, r)
	if err != nil {
		return openings, err
	}
	openings.guide = guide
	var held int
	openings.video[0], openings.sound, held, err = guide.Opening(r)
	if err != nil {
		return openings, err
	}
	t, height, width := tail.Tensors[ref2vaFinished], canvases[1].Y/fl2vaStride, canvases[1].X/fl2vaStride
	if t.DType != "F32" || !slices.Equal(t.Shape, []uint64{1, fl2vaChannels, uint64(guide.Frames), uint64(height), uint64(width)}) {
		return openings, fmt.Errorf("Ref2VA: the refined tail %v is not of this shot's %dx%d", t.Shape, canvases[1].X, canvases[1].Y)
	}
	video, err := safetensors.ReadF32(t)
	if err != nil {
		return openings, err
	}
	if !checked.AllFinite32(video) {
		return openings, errors.New("Ref2VA: nonfinite tail")
	}
	openings.video[1] = ref2vaFrames(video, guide.Frames, guide.Frames-held, held)
	return openings, nil
}

// ref2vaFrames are count of the frames of a planar video [24,frames,cells], from the one at start.
func ref2vaFrames(video []float32, frames, start, count int) (part []float32) {
	cells := len(video) / (fl2vaChannels * frames)
	for c := range fl2vaChannels {
		part = append(part, video[(c*frames+start)*cells:(c*frames+start+count)*cells]...)
	}
	return part
}

// ref2vaOpen puts a planar opening in the place of a planar video's first frames.
func ref2vaOpen(video, opening []float32) {
	span, held := len(video)/fl2vaChannels, len(opening)/fl2vaChannels
	for c := range fl2vaChannels {
		copy(video[c*span:], opening[c*held:(c+1)*held])
	}
}

// readRef2VALatents reads a sampled clip or a saved tail, its video [1,24,T,H,W] and audio [1,32,2,t], their grid T, H,
// W and t, and the file's metadata.
func readRef2VALatents(path string) (video, audio []float32, grid [4]int, metadata map[string]string, err error) {
	clip, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, nil, grid, nil, err
	}
	defer func() { err = errors.Join(err, clip.Close()) }()
	if _, ok := clip.Tensors["noise_mask"]; ok {
		return nil, nil, grid, nil, errors.New("Ref2VA sampling would discard the motion noise_mask")
	}
	v, a, held := clip.Tensors["video"], clip.Tensors["audio"], 2
	if _, ok := clip.Tensors[ref2vaFinished]; ok {
		held++
	}
	if len(clip.Tensors) != held || v.DType != "F32" || a.DType != "F32" || len(v.Shape) != 5 || len(a.Shape) != 4 ||
		!slices.Equal(v.Shape[:2], []uint64{1, fl2vaChannels}) || !slices.Equal(a.Shape[:3], []uint64{1, audioChannels, audioStreams}) {
		return nil, nil, grid, nil, errors.New("Ref2VA: the clip is not an F32 video [1,24,T,H,W] and audio [1,32,2,t]")
	}
	if video, err = safetensors.ReadF32(v); err != nil {
		return nil, nil, grid, nil, err
	}
	if audio, err = safetensors.ReadF32(a); err != nil {
		return nil, nil, grid, nil, err
	}
	if !checked.AllFinite32(video) || !checked.AllFinite32(audio) {
		return nil, nil, grid, nil, errors.New("Ref2VA: nonfinite clip")
	}
	return video, audio, [4]int{int(v.Shape[2]), int(v.Shape[3]), int(v.Shape[4]), int(a.Shape[3])}, clip.Metadata[filepath.Base(path)], nil
}

// ref2vaChannelStats returns each channel's mean and population deviation over latent frames [start, end) of a planar
// video [24,frames,cells], accumulated in float64 and rounded to float32 as torch's var_mean returns them.
func ref2vaChannelStats(video []float32, frames, cells, start, end int) (stats [2][fl2vaChannels]float32) {
	for c := range fl2vaChannels {
		body := video[(c*frames+start)*cells : (c*frames+end)*cells]
		var sum, squares float64
		for _, x := range body {
			sum += float64(x)
		}
		mean := sum / float64(len(body))
		for _, x := range body {
			squares += (float64(x) - mean) * (float64(x) - mean)
		}
		stats[0][c], stats[1][c] = float32(mean), float32(math.Sqrt(float64(float32(squares/float64(len(body))))))
	}
	return stats
}

// ref2vaDriftReference is a first hop's drift reference, SGUN's drift_reference: each channel's statistics over the
// body between the edges, or over the whole clip where the edges leave none.
func ref2vaDriftReference(video []float32, frames, cells int) [2][fl2vaChannels]float32 {
	start, end := ref2vaEdge, frames-ref2vaEdge
	if end <= start {
		start, end = 0, frames
	}
	return ref2vaChannelStats(video, frames, cells, start, end)
}

// ref2vaDrift pulls a later hop's body toward the first hop's reference in place, as SGUN's correct_video_drift does
// in float32: each channel's gain to the reference deviation and shift to its mean, clamped, are lerped into each body
// frame by a weight that is zero at the body's ends and rises to ref2vaWeight; the edges are untouched.
func ref2vaDrift(video []float32, frames, cells int, reference [2][fl2vaChannels]float32) {
	start, length := ref2vaEdge, frames-2*ref2vaEdge
	if length < ref2vaBodyMin {
		return
	}
	stats := ref2vaChannelStats(video, frames, cells, start, start+length)
	ramp := float32(min(ref2vaRamp, (length-1)/2))
	for c := range fl2vaChannels {
		// SGUN floors the deviation it divides by and keeps a channel whose deviation the floor replaced.
		mean, deviation := stats[0][c], stats[1][c]
		gain, shift := float32(1), float32(0)
		if floor := max(deviation, ref2vaFlat); floor != ref2vaFlat {
			gain = min(max(reference[1][c]/floor, ref2vaGainLow), ref2vaGainHigh)
			shift = min(max(reference[0][c]-float32(mean*gain), -deviation/2), deviation/2)
		}
		for p := range length {
			weight := float32(min(float32(min(p, length-1-p))/ramp, 1) * ref2vaWeight)
			frame := video[(c*frames+start+p)*cells : (c*frames+start+p+1)*cells]
			for i, x := range frame {
				frame[i] = x + float32(weight*(float32(float32(x*gain)+shift)-x))
			}
		}
	}
}

// writeRef2VATail saves a clip's last ref2vaTailFrames frames, its video [1,24,12,H,W] and audio [1,32,2,65], to
// output as SGUN's latent_io.save_h3_latent writes a .h3latent: the overlap the hop was drawn with and the audio's
// overhang past the whole clip's frames, printed as Python prints a float, beside the joint format's name. The refined
// clip's end, where given on its own canvas of refined cells, lies beside them (ref2vaFinished).
func writeRef2VATail(output string, video, audio []float32, grid [4]int, overlap int, finished []float32, refined [2]int) error {
	overhang := strconv.FormatFloat(ref2vaOverhang(grid), 'g', -1, 64)
	if !strings.ContainsAny(overhang, ".e") {
		overhang += ".0"
	}
	keep, ticks := min(grid[0], fl2vaLatentFrames(ref2vaTailFrames)), min(grid[3], audioTicks(ref2vaTailFrames, refFPS))
	tail := map[string][]float32{"video": ref2vaFrames(video, grid[0], grid[0]-keep, keep)}
	for row := range audioChannels * audioStreams {
		tail["audio"] = append(tail["audio"], audio[(row+1)*grid[3]-ticks:(row+1)*grid[3]]...)
	}
	shapes := map[string][]int{"video": {1, fl2vaChannels, keep, grid[1], grid[2]}, "audio": {1, audioChannels, audioStreams, ticks}}
	if finished != nil {
		tail[ref2vaFinished] = ref2vaFrames(finished, grid[0], grid[0]-keep, keep)
		shapes[ref2vaFinished] = []int{1, fl2vaChannels, keep, refined[0], refined[1]}
	}
	return safetensors.Save(output, tail, shapes, map[string]string{
		"h3_latent_format":  "joint_av_v1",
		"segment_info":      fmt.Sprintf(`{"context_frames": %d, "overlap_frames": %d}`, ref2vaContext, overlap),
		"h3_audio_overhang": overhang,
	})
}

// ref2vaOverhang is how many ticks a clip's audio runs past its pixel frames.
func ref2vaOverhang(grid [4]int) float64 {
	frames := (grid[0]-2)/fl2vaAdvance*fl2vaKeep + fl2vaOverlap
	// Audio ticks per frame, rounded once to float64 before it multiplies, as ComfyUI's FRAME_RESCALE is.
	rescale := float64(audioRate/audioHop) / refFPS
	return float64(grid[3]) - float64(float64(frames)*rescale)
}
