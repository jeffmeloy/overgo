package latentimage

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"
	"sync/atomic"
	"testing"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// syntheticForwardInputs builds a deterministic latent + encoder-hidden pair at
// synthetic scale for the given geometry.
func syntheticForwardInputs(t TransformerSpec, textSeq, imgSeq int) (latent, enc []float64) {
	latent = make([]float64, imgSeq*t.InChannels)
	for i := range latent {
		latent[i] = math.Sin(float64(i) * 0.37)
	}
	enc = make([]float64, textSeq*t.TextLayers*t.TextHidden)
	for i := range enc {
		enc[i] = math.Cos(float64(i) * 0.11)
	}
	return latent, enc
}

func TestIndexedMediaProgramBindings(t *testing.T) {
	spec := syntheticSpec()
	program := testcheck.Must(CompileDenoiserProgram(spec, syntheticEpsilon, []bool{true}, nil, tensor.SingletonExtent, tensor.SingletonExtent, dtype.F32, false))(t)
	first := program.weightInputs[0]
	if program.weightInputs.Node(first.Name) != first {
		t.Fatal("indexed binding does not resolve its compiled node")
	}
}

func attendedTextMask(rows int) []bool {
	mask := make([]bool, rows)
	for index := range mask {
		mask[index] = true
	}
	return mask
}

func TestDenoiserProgramMasksTextPadding(t *testing.T) {
	program := testcheck.Must(CompileDenoiserProgram(
		syntheticSpec(), 1e-5, []bool{true, false, true}, nil, 1, 2, dtype.F32, false,
	))(t)
	if program.keyBias == nil || len(program.keyData) != 5 ||
		program.keyData[0] != 0 || program.keyData[1] != padKeyBias || program.keyData[2] != 0 ||
		program.keyData[3] != 0 || program.keyData[4] != 0 {
		t.Fatalf("key bias = %v", program.keyData)
	}
}

// The graph-based device forward must reproduce the host reference
// Denoiser.Forward on the reference backend: same img_in, [text,image] concat,
// 28 (here 2) gated-GQA co-attention blocks, SwiGLU, and final modulated
// projection. This is the parity spine of the device port -- one graph
// definition, host golden vs graph, model-free at synthetic scale. Host math is
// f64, the graph f32, so parity holds to an f32 band.
func TestDenoiserProgramMatchesHostReference(t *testing.T) {
	const gh, gw, textSeq = 2, 2, 3
	imgSeq := gh * gw
	spec := syntheticSpec()
	store := syntheticStore(spec)
	d, err := NewDenoiser(spec, 1e-5, fixtureTimestepProgram(spec), store)
	if err != nil {
		t.Fatalf("NewDenoiser: %v", err)
	}
	latent, enc := syntheticForwardInputs(spec, textSeq, imgSeq)
	const sigma = 0.9

	goldenPatches := mustPack(t, latent, spec.InChannels, gh, gw)
	golden, err := d.Forward(goldenPatches, enc, sigma, textSeq, gh, gw)
	if err != nil {
		t.Fatalf("host Forward: %v", err)
	}

	prog, err := CompileDenoiserProgram(spec, 1e-5, attendedTextMask(textSeq), nil, gh, gw, dtype.F32, false)
	if err != nil {
		t.Fatalf("CompileDenoiserProgram: %v", err)
	}
	if len(prog.BlockOutputs) != spec.Layers {
		t.Fatalf("block taps=%d want %d", len(prog.BlockOutputs), spec.Layers)
	}
	res, err := prog.Forward(reference.Execute, d, goldenPatches, enc, sigma)
	if err != nil {
		t.Fatalf("program Forward: %v", err)
	}
	if len(res.Velocity) != imgSeq*spec.InChannels {
		t.Fatalf("velocity len=%d want %d", len(res.Velocity), imgSeq*spec.InChannels)
	}
	maxAbs, maxRel := 0.0, 0.0
	for i := range golden {
		g, got := golden[i], float64(res.Velocity[i])
		if math.IsNaN(got) || math.IsInf(got, 0) {
			t.Fatalf("velocity[%d] non-finite: %v", i, got)
		}
		abs := math.Abs(g - got)
		maxAbs = max(maxAbs, abs)
		if rel := abs / (math.Abs(g) + 1e-6); rel > maxRel {
			maxRel = rel
		}
	}
	t.Logf("graph vs host: max_abs=%.3e max_rel=%.3e (%d image velocities, %d block taps)", maxAbs, maxRel, len(golden), len(res.BlockHidden))
	if maxAbs > 1e-3 {
		t.Fatalf("graph/host velocity divergence max_abs=%.3e exceeds 1e-3", maxAbs)
	}

	const fixtureDelta = -0.125
	feeds := testcheck.Must(prog.hostFeeds(d, goldenPatches, enc, sigma))(t)
	feeds[prog.InDelta] = reference.Value{
		Shape: prog.InDelta.Shape, Data: []float32{fixtureDelta},
	}
	advanced := testcheck.Must(reference.Execute([]*tensor.Tensor{prog.NextLatent}, feeds))(t)
	for index, value := range advanced[prog.NextLatent].Data {
		want := float32(goldenPatches[index]) + fixtureDelta*res.Velocity[index]
		if value != want {
			t.Fatalf("next latent[%d] = %g, want %g", index, value, want)
		}
	}

	// determinism: identical replay.
	res2, err := prog.Forward(reference.Execute, d, goldenPatches, enc, sigma)
	if err != nil {
		t.Fatalf("program Forward(2): %v", err)
	}
	for i := range res.Velocity {
		if res.Velocity[i] != res2.Velocity[i] {
			t.Fatalf("nondeterministic graph at %d: %g vs %g", i, res.Velocity[i], res2.Velocity[i])
		}
	}
	for l, hidden := range res.BlockHidden {
		if len(hidden) != prog.Seq*spec.Hidden {
			t.Fatalf("block %d hidden len=%d want %d", l, len(hidden), prog.Seq*spec.Hidden)
		}
	}
}

func mustPack(t *testing.T, latentRaw []float64, inChannels, gh, gw int) []float64 {
	t.Helper()
	// latentRaw is already the packed [imgSeq*InChannels] sequence for the
	// synthetic case (the host TestDenoiser* tests feed packed patches
	// directly), so pass it through.
	if len(latentRaw) != gh*gw*inChannels {
		t.Fatalf("packed latent len=%d want %d", len(latentRaw), gh*gw*inChannels)
	}
	return latentRaw
}

// NewDenoiser binds a weight store to the spec, validating that every tensor in
// the derived manifest is present with the exact element count (capability
// retention) and that no extra image-path tensor is silently ignored.
func NewDenoiser(t TransformerSpec, eps float64, timestep media.SinusoidalProgram, store map[string][]float32) (*Denoiser, error) {
	if !checked.PositiveFinite64(eps) {
		return nil, fmt.Errorf("denoiser: eps must be positive, got %g", eps)
	}
	if err := timestep.Validate(); err != nil {
		return nil, fmt.Errorf("denoiser: invalid timestep program: %w", err)
	}
	if !checked.Equal(timestep.Dimensions, t.TimestepEmbed) {
		return nil, fmt.Errorf("denoiser: timestep dimensions=%d want=%d", timestep.Dimensions, t.TimestepEmbed)
	}
	t.ModFields = t.ModFieldsOr6()
	shapes := DenoiserTensorShapes(t)
	var bytes int64
	for name, shape := range shapes {
		v, ok := store[name]
		if !ok {
			return nil, fmt.Errorf("denoiser: missing tensor %s (want %v)", name, shape)
		}
		if want := prod(shape); len(v) != want {
			return nil, fmt.Errorf("denoiser: tensor %s len=%d want %d (shape %v)", name, len(v), want, shape)
		}
		bytes += int64(len(v)) * 4
	}
	return &Denoiser{T: t, Eps: eps, Timestep: timestep, store: store, WeightBytes: bytes}, nil
}

func meanStd(v []float32) (mean, std float64) {
	if len(v) == 0 {
		return 0, 0
	}
	var sum, sumSq float64
	for _, x := range v {
		sum += float64(x)
		sumSq += float64(x) * float64(x)
	}
	n := float64(len(v))
	mean = sum / n
	variance := sumSq/n - mean*mean
	if variance < 0 {
		variance = 0
	}
	return mean, math.Sqrt(variance)
}

// loadFusionStoreF32 streams only the text-fusion + txt_in tensors from the real
// transformer checkpoint as F32 (a ~1.6 GB subset, NOT the 12.82B-param net), so a
// host f64 textConditioning reference is tractable CPU-only.
func loadFusionStoreF32(t *testing.T, dir string, spec TransformerSpec) map[string][]float32 {
	t.Helper()
	src, err := safetensors.OpenSource(filepath.Join(dir, "transformer"))
	if err != nil {
		t.Fatalf("open transformer: %v", err)
	}
	defer src.Close()
	shapes := FusionTensorShapes(spec)
	store := make(map[string][]float32, len(shapes))
	for name := range shapes {
		tt, ok := src.Tensors[name]
		if !ok {
			t.Fatalf("checkpoint missing fusion tensor %s", name)
		}
		reader, rerr := safetensors.F32Reader(tt)
		if rerr != nil {
			t.Fatalf("F32Reader %s: %v", name, rerr)
		}
		elements := 1
		for _, d := range tt.Shape {
			elements *= int(d)
		}
		raw := make([]byte, elements*4)
		if _, err := io.ReadFull(reader, raw); err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		vals := make([]float32, elements)
		for i := range vals {
			vals[i] = math.Float32frombits(uint32(raw[4*i]) | uint32(raw[4*i+1])<<8 | uint32(raw[4*i+2])<<16 | uint32(raw[4*i+3])<<24)
		}
		store[name] = vals
	}
	return store
}

// cudaVAERunner binds a fresh worker+executor and returns a graph runner plus a
// peak-device-bytes reader. The worker is caller-owned so MemoryStats reports
// the decode's high-water mark.
func cudaVAERunner(t *testing.T) (graphruntime.Runner, func() uint64, func()) {
	t.Helper()
	worker, err := device.New(0)
	if err != nil {
		t.Fatalf("device.New: %v", err)
	}
	exec, err := executor.NewWithWorker(worker)
	if err != nil {
		worker.Close()
		t.Fatalf("executor.NewWithWorker: %v", err)
	}
	_ = worker.Do(t.Context(), func(s *device.State) error { s.Driver.ResetPeakBytes(); return nil })
	run := func(outputs []*tensor.Tensor, feeds map[*tensor.Tensor]reference.Value) (map[*tensor.Tensor]reference.Value, error) {
		return executeCUDA(context.WithoutCancel(t.Context()), exec, outputs, feeds)
	}
	peak := func() uint64 {
		stats, _ := worker.MemoryStats(t.Context())
		return stats.PeakBytes
	}
	return run, peak, func() { exec.Close(); worker.Close() }
}

func executeCUDA(
	ctx context.Context,
	exec *executor.Executor,
	outputs []*tensor.Tensor,
	feeds map[*tensor.Tensor]reference.Value,
) (map[*tensor.Tensor]reference.Value, error) {
	program, err := tensor.CompileProgram(outputs...)
	if err != nil {
		return nil, err
	}
	compiled, err := executor.CompileProgram(program)
	if err != nil {
		return nil, err
	}
	return exec.ExecuteCompiled(ctx, compiled, feeds, nil)
}

// encoderTolerance bounds the device's F32 encoder against the CPU's: two
// orderings of the same convolutions and attention, relative to the largest value.
const encoderTolerance = 1e-3

// interleaved turns [channels, height, width] planes into [height*width, channels] rows.
func interleaved(planar []float32, channels int) []float32 {
	out := make([]float32, len(planar))
	plane := len(planar) / channels
	for position := range plane {
		for channel := range channels {
			out[position*channels+channel] = planar[channel*plane+position]
		}
	}
	return out
}

func encoderGoldenCheck(t *testing.T, root, fixture, digest string, height, width, latent int) {
	t.Helper()
	mossFixtureBytes(t, fixture, digest)
	source := testcheck.Must(safetensors.OpenFile(filepath.Join("..", "..", "fixtures", "moss", fixture)))(t)
	defer source.Close()
	read := func(name string) []float32 {
		t.Helper()
		values := testcheck.Must(safetensors.ReadF32(source.Tensors[name]))(t)
		return values
	}
	encoder := testcheck.Must(NewPictureEncoder(t.Context(), root, height, width))(t)
	defer func() {
		if err := encoder.Close(t.Context()); err != nil {
			t.Error(err)
		}
	}()
	pixels := interleaved(read("image"), 3)
	compare := func(name string, got, want []float32) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s holds %d values, want %d", name, len(got), len(want))
		}
		var largest, worst float64
		for index, value := range want {
			largest = max(largest, math.Abs(float64(value)))
			difference := math.Abs(float64(got[index]) - float64(value))
			if !(difference >= 0) {
				t.Fatalf("%s[%d] is %v", name, index, got[index])
			}
			worst = max(worst, difference)
		}
		t.Logf("%s worst %g of largest %g", name, worst, largest)
		if worst > encoderTolerance*largest {
			t.Fatalf("%s differs by %g of largest %g", name, worst, largest)
		}
	}
	mean := testcheck.Must(encoder.mean(t.Context(), pixels))(t)
	compare("moments mean", mean, interleaved(read("moments_mean"), latent))
	rows, gridHeight, gridWidth, err := encoder.Encode(t.Context(), pixels)
	testcheck.NoError(t, err)
	if gridHeight != height/16 || gridWidth != width/16 {
		t.Fatalf("grid %dx%d of a %dx%d picture", gridWidth, gridHeight, width, height)
	}
	compare("normalized latent", rows, interleaved(read("normalized"), latent*4))
}

type lifetimeContext struct {
	context.Context
	onCheck func()
}

func (ctx lifetimeContext) Err() error {
	ctx.onCheck()
	return ctx.Context.Err()
}

func assertCanceledDecodeStorage(t *testing.T, pipeline *ResidentImagePipeline) {
	t.Helper()
	want, height, width, err := pipeline.DecodeHWC(t.Context())
	testcheck.NoError(t, err)
	t.Logf("decoder output SHA256=%x extent=%dx%d", sha256.Sum256(driver.Bytes(want)), width, height)
	// Learn the bridge's context-check count on its warm execution path. The
	// next check belongs to decoder submission, after the bridge owns a lease.
	var bridgeChecks atomic.Int64
	control := lifetimeContext{Context: t.Context(), onCheck: func() { bridgeChecks.Add(1) }}
	probe := testcheck.Must(pipeline.runtime.Retain(control, pipeline.vaeBridge, nil, []driver.DevicePtr{pipeline.latent.value.Pointer}))(t)
	testcheck.NoError(t, probe.Release(t.Context()))
	if bridgeChecks.Load() == 0 {
		t.Fatal("bridge did not exercise cancellation checks")
	}
	before := testcheck.Must(pipeline.runtime.Stats(t.Context()))(t)
	for range 3 {
		ctx, cancel := context.WithCancelCause(t.Context())
		var checks atomic.Int64
		interrupted := lifetimeContext{Context: ctx, onCheck: func() {
			if checks.Add(1) > bridgeChecks.Load() {
				cancel(context.Canceled)
			}
		}}
		_, _, _, err := pipeline.DecodeHWC(interrupted)
		cancel(nil)
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("decode interruption: %v", err)
		}
	}
	got, gotHeight, gotWidth, err := pipeline.DecodeHWC(t.Context())
	testcheck.NoError(t, err)
	if height != gotHeight || width != gotWidth || !slices.Equal(got, want) {
		t.Fatal("canceled decode changed subsequent output")
	}
	after := testcheck.Must(pipeline.runtime.Stats(t.Context()))(t)
	t.Logf("decode cancellation: bridge_checks=%d owned_bytes=%d->%d allocations=%d->%d owned_peak=%d->%d",
		bridgeChecks.Load(), before.Device.CurrentBytes, after.Device.CurrentBytes,
		before.Device.Allocations, after.Device.Allocations, before.Device.PeakBytes, after.Device.PeakBytes)
	if after.Device.CurrentBytes != before.Device.CurrentBytes || after.Device.Allocations != before.Device.Allocations {
		t.Fatal("canceled decode lost reusable storage")
	}
}
