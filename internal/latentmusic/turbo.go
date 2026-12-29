package latentmusic

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/graphruntime"
	"overgo/internal/pytorchzip"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/torchrng"
)

// The pinned silence_latent.pt spans ten minutes at 25 Hz.
const silenceLength = 15000

// The published Turbo recipe distills guidance into one evaluation per
// step. The shift-three grid includes t=1 and ends with a step to zero.
func turboSchedule() [9]float32 {
	var grid [9]float32
	last := len(grid) - 1
	for i := range grid {
		u := float32(last-i) / float32(last)
		grid[i] = dtype.RoundBF16(3 * u / (1 + 2*u))
	}
	return grid
}

func timeFeatures(t float32) []float32 {
	x := make([]float32, 256)
	scale := dtype.RoundBF16(t * 1000)
	for i := range 128 {
		angle := scale * float32(math.Exp(float64(-float32(math.Log(10000))*float32(i)/128)))
		x[i] = dtype.RoundBF16(float32(math.Cos(float64(angle))))
		x[128+i] = dtype.RoundBF16(float32(math.Sin(float64(angle))))
	}
	return x
}

// A single symmetric finite scalar quantizer, least significant digit first.
func codeLevels(codes []int) ([]float32, error) {
	if len(codes) == 0 {
		return nil, errors.New("empty semantic sequence")
	}
	levels := make([]float32, 0, len(codes)*6)
	for _, v := range codes {
		if v < 0 || v >= semanticCodes {
			return nil, errors.New("semantic code outside vocabulary")
		}
		for _, base := range [...]int{8, 8, 8, 5, 5, 5} {
			// ResidualFSQ stores the symmetric codebook at model precision.
			step := dtype.RoundBF16(2 / float32(base-1))
			x := dtype.RoundBF16(float32(v%base)*step) - 1
			levels = append(levels, dtype.RoundBF16(x))
			v /= base
		}
	}
	return levels, nil
}

func silenceFrames(dir string, n int) (frames []float32, err error) {
	file := filepath.Join(dir, "silence_latent.pt")
	catalog, err := pytorchzip.ReadCatalog(file)
	if err != nil {
		return nil, err
	}
	bindings, err := pytorchzip.CompileBindings(catalog.Tensors, []string{"tensor"})
	if err != nil {
		return nil, err
	}
	if n <= 0 || n > silenceLength || !slices.Equal(bindings[0].Meta.Shape, []int64{1, acousticWidth, silenceLength}) {
		return nil, errors.New("invalid silence layout or frame count")
	}
	r, err := pytorchzip.Open(file)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, r.Close()) }()
	v, err := r.ReadBinding(bindings[0])
	if err != nil {
		return nil, err
	}
	frames = make([]float32, n*acousticWidth)
	for i := range frames {
		frames[i] = dtype.RoundBF16(v[(i%acousticWidth)*silenceLength+i/acousticWidth])
	}
	return frames, nil
}

func turboNoise(ctx context.Context, s *graphruntime.ResidentSession, seed int64, n int) ([]float32, error) {
	x := make([]float32, n*acousticWidth)
	err := s.Do(ctx, func(state *device.State) error {
		rng := torchrng.NewStream(seed)
		return errors.Join(rng.FillHost(state, x), rng.Close(state))
	})
	if err != nil {
		return nil, err
	}
	for i, v := range x {
		x[i] = dtype.RoundBF16(v)
	}
	return x, nil
}

type turboInput struct {
	caption, lyrics []float32
	frames          int
	codes           []int
	useHints        bool
	seed            int64
}

type musicPlan struct {
	blueprint    Blueprint
	codes        []int
	seed         int64
	instrumental bool
}

func planTurbo(ctx context.Context, s *graphruntime.ResidentSession, root string, p Blueprint, seed int64, instrumental bool, mode Planner) (musicPlan, error) {
	if err := ctx.Err(); err != nil {
		return musicPlan{}, err
	}
	if err := p.validate(); err != nil {
		return musicPlan{}, err
	}
	if p.Duration > silenceLength/(framesPerCode*codesPerSecond) {
		return musicPlan{}, errors.New("duration exceeds Turbo silence reference")
	}
	planner, err := openText(filepath.Join(root, "acestep-5Hz-lm-1.7B"))
	if err != nil {
		return musicPlan{}, err
	}
	codes, err := planner.generate(ctx, s, p, mode, seed)
	if err = errors.Join(err, planner.source.Close()); err != nil {
		return musicPlan{}, err
	}
	return musicPlan{p, codes, seed, instrumental}, nil
}

func (plan musicPlan) encode(ctx context.Context, s *graphruntime.ResidentSession, root string) (turboInput, error) {
	text, err := openText(filepath.Join(root, "Qwen3-Embedding-0.6B"))
	if err != nil {
		return turboInput{}, err
	}
	caption, lyrics, err := text.encode(ctx, s, plan.blueprint)
	if err = errors.Join(err, text.source.Close()); err != nil {
		return turboInput{}, err
	}
	return turboInput{caption: caption, lyrics: lyrics, frames: plan.blueprint.Duration * framesPerCode * codesPerSecond, codes: plan.codes, useHints: !plan.instrumental, seed: plan.seed}, nil
}

func turboStereo(ctx context.Context, s *graphruntime.ResidentSession, root string, latent []float32) ([]float32, error) {
	// The chunked decoder was compared with the full 30-second decode
	// in two 15-second blocks. Keep that working set for longer inputs.
	const chunk = 15 * codesPerSecond * framesPerCode
	return decodeStereo(ctx, s, filepath.Join(root, "vae"), latent, chunk)
}

type observeStage func(string, []float32)

func (observe observeStage) record(name string, x []float32) {
	if observe != nil {
		observe(name, x)
	}
}

func (in turboInput) encode(ctx context.Context, s *graphruntime.ResidentSession, src *safetensors.Source, dir string, observe observeStage) (cond, source []float32, err error) {
	// timbre_fix_frame is independent of the requested output duration.
	const timbreFrames = 750
	silence, err := silenceFrames(dir, max(in.frames, timbreFrames))
	if err != nil {
		return nil, nil, err
	}
	g := newTurboGraph()
	condition := g.condition(in.caption, in.lyrics, silence[:timbreFrames*acousticWidth])
	outputs := []*tensor.Tensor{condition}
	var hints *tensor.Tensor
	if len(in.codes) > 0 {
		levels, err := codeLevels(in.codes)
		if err != nil {
			return nil, nil, err
		}
		hints = g.hints(levels)
		outputs = append(outputs, hints)
	}
	p, err := g.compile(ctx, s, src, dir, outputs...)
	if err != nil {
		return nil, nil, err
	}
	defer func() { err = errors.Join(err, s.Release(p)) }()
	out, err := s.Execute(ctx, p, g.feeds)
	if err != nil {
		return nil, nil, err
	}
	cond = out[condition].Data
	observe.record("condition", cond)
	if hints != nil {
		observe.record("hints", out[hints].Data)
	}
	source = silence[:in.frames*acousticWidth]
	if in.useHints {
		source = out[hints].Data
	}
	return cond, source, nil
}

func (in turboInput) denoise(ctx context.Context, s *graphruntime.ResidentSession, dir string, observe observeStage) (x []float32, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	if in.frames <= 0 || in.frames > silenceLength || (in.useHints || len(in.codes) > 0) && len(in.codes)*framesPerCode != in.frames || len(in.caption) == 0 || len(in.lyrics) == 0 || len(in.lyrics)%1024 != 0 || len(in.caption)%1024 != 0 {
		return nil, errors.New("invalid Turbo conditioning layout")
	}
	src, err := safetensors.OpenSource(dir)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	cond, source, err := in.encode(ctx, s, src, dir, observe)
	if err != nil {
		return nil, err
	}
	frames := in.frames
	n := (frames + patchFrames - 1) / patchFrames
	keys := len(cond) / turboWidth
	x, err = turboNoise(ctx, s, in.seed, frames)
	if err != nil {
		return nil, err
	}
	g := newTurboGraph()
	data := make([]float32, n*patchFrames*3*acousticWidth)
	for j, v := range source {
		at := j/acousticWidth*3*acousticWidth + j%acousticWidth
		data[at] = v
		data[at+acousticWidth] = 1
	}
	patches := g.input("patches", data, patchFrames*3*acousticWidth, uint64(n))
	conditioning := g.input("condition", cond, turboWidth, uint64(keys))
	clock := make([]float32, 256)
	velocity := g.velocity(patches, conditioning, g.input("time", clock, 256, 1), uint64(n), uint64(keys))
	p, err := g.compile(ctx, s, src, dir, velocity)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, s.Release(p)) }()
	biasTensor := src.Tensors["decoder.proj_out.1.bias"]
	if biasTensor.DType != "BF16" || !slices.Equal(biasTensor.Shape, []uint64{acousticWidth}) {
		return nil, errors.New("invalid output bias")
	}
	bias, err := safetensors.ReadF32(biasTensor)
	if err != nil {
		return nil, err
	}
	grid := turboSchedule()
	for i, next := range grid[1:] {
		if err = ctx.Err(); err != nil {
			return nil, err
		}
		observe.record(fmt.Sprintf("x%d", i), x)
		for j, v := range x {
			data[(j/acousticWidth*3+2)*acousticWidth+j%acousticWidth] = v
		}
		t := grid[i]
		copy(clock, timeFeatures(t))
		out, e := s.Execute(ctx, p, g.feeds)
		if e != nil {
			return nil, e
		}
		v := out[velocity].Data[:len(x)]
		dt := dtype.RoundBF16(t - next)
		for j := range v {
			v[j] = dtype.RoundBF16(v[j] + bias[j%acousticWidth])
			x[j] = dtype.RoundBF16(x[j] - dtype.RoundBF16(v[j]*dt))
		}
		if !checked.AllFinite32(x) {
			return nil, fmt.Errorf("non-finite Turbo result at step %d", i)
		}
		observe.record(fmt.Sprintf("v%d", i), v)
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	observe.record("final", x)
	return x, ctx.Err()
}
