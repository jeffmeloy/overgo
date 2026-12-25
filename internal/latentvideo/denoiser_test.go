package latentvideo

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

type layoutFixtureBackend struct{}

// ProjectBranchContexts supplies the fixture's two scalar branch coefficients.
func (layoutFixtureBackend) ProjectBranchContexts(_ context.Context, conditional, unconditional []float32) (any, any, error) {
	return conditional[0], unconditional[0], nil
}

// ForwardHead consumes borrowed inputs synchronously and returns owned output.
func (layoutFixtureBackend) ForwardHead(_ context.Context, patch, block, head []float32, branch any) ([]float32, error) {
	out := make([]float32, len(patch))
	for i, value := range patch {
		out[i] = value*branch.(float32) + head[0]
	}
	return out, nil
}

func layoutFixture(frames, height, width int) (*DenoiserProgram, DenoiseRequest) {
	// Two channels and a nonsquare grid exercise both layout permutations.
	dim := tensor.PairedExtent
	config := DenoiserConfig{Dim: dim, FreqDim: dim, InDim: dim, OutDim: dim, PatchSize: [3]int{1, 1, 2}, Policy: DenoiserPolicy{NumTrainTimesteps: 8, SinusoidalPeriod: 8, VAEStride: [3]int{1, 1, 1}}}
	geometry := LatentGeometry{Channels: dim, LatentFrames: frames, LatentHeight: height, LatentWidth: width, Grid: [3]int{frames, height, width / config.PatchSize[2]}, Seq: frames * height * width / config.PatchSize[2]}
	modulation := media.PairedShiftScaleGateWidth(dim)
	weights := TimestepConditioningWeights{Dim: dim, FreqDim: dim, Period: config.Policy.SinusoidalPeriod, Embed0W: make([]float32, dim*dim), Embed0B: make([]float32, dim), Embed2W: make([]float32, dim*dim), Embed2B: make([]float32, dim), ProjectW: make([]float32, modulation*dim), ProjectB: make([]float32, modulation)}
	sample := make([]float32, geometry.Elements())
	for i := range sample {
		sample[i] = float32(i) / float32(len(sample))
	}
	return &DenoiserProgram{Config: config, Geometry: geometry, timestepWeights: weights}, DenoiseRequest{Steps: 4, Shift: 1, GuideScale: 1.5, CondContext: []float32{0.1}, UncondContext: []float32{0.2}, InitialSample: sample}
}

func TestWanLayoutBufferOwnership(t *testing.T) {
	for _, shape := range [][3]int{{1, 2, 4}, {2, 2, 4}, {3, 4, 2}} {
		p, request := layoutFixture(shape[0], shape[1], shape[2])
		input := slices.Clone(request.InitialSample)
		first := testcheck.Must(p.PatchifyLatent(input))(t)
		second := testcheck.Must(p.PatchifyLatent(input))(t)
		first[0]++
		if second[0] == first[0] || !slices.Equal(input, request.InitialSample) {
			t.Fatal("public patch output aliases another output or its input")
		}
		decoded := testcheck.Must(p.UnpatchifyLatent(second))(t)
		another := testcheck.Must(p.UnpatchifyLatent(second))(t)
		decoded[0]++
		if decoded[0] == another[0] {
			t.Fatal("public unpatch output aliases another output")
		}
		if _, err := p.PatchifyLatent(input[:len(input)-1]); err == nil {
			t.Fatal("accepted short latent")
		}
		if _, err := p.UnpatchifyLatent(second[:len(second)-1]); err == nil {
			t.Fatal("accepted short head")
		}
		plain := testcheck.Must(p.DenoiseWithBackend(t.Context(), layoutFixtureBackend{}, request))(t)
		request.TraceSteps = true
		traced := testcheck.Must(p.DenoiseWithBackend(t.Context(), layoutFixtureBackend{}, request))(t)
		if !slices.Equal(plain.Latent, traced.Latent) || len(traced.Steps) != request.Steps {
			t.Fatal("tracing changed the trajectory")
		}
		saved := make([][]float32, len(traced.Steps))
		for i, step := range traced.Steps {
			saved[i] = slices.Clone(step.CondOutput)
		}
		for i := range traced.Steps {
			traced.Steps[i].CondOutput[0]++
			for j := i + 1; j < len(traced.Steps); j++ {
				if !slices.Equal(traced.Steps[j].CondOutput, saved[j]) {
					t.Fatal("later trace aliases an earlier branch output")
				}
			}
		}
		if !slices.Equal(input, request.InitialSample) {
			t.Fatal("denoising overwrote borrowed initial sample")
		}
	}
}

func TestConditionedInputWidthAndImageBranch(t *testing.T) {
	cfg := DenoiserConfig{
		Dim: 12, FFNDim: 16, FreqDim: 4,
		InDim: 6, OutDim: 2, NumHeads: 2, NumLayers: 1,
		TextLen: 4, HasImageBranch: true, ImageContextLen: 3,
		Eps: 1e-6, PatchSize: [3]int{1, 1, 2},
		Policy: DenoiserPolicy{NumTrainTimesteps: 8, SinusoidalPeriod: 8, RotaryFrequencyBase: 10000, VAEStride: [3]int{1, 1, 1}},
	}
	geom := testcheck.Must(cfg.CompileLatentGeometry(1, 4, 2))(t)
	if geom.Channels != 2 || geom.InputChannels != 6 || geom.Elements() != 16 || geom.InputElements() != 48 {
		t.Fatalf("unexpected conditioned geometry: %+v", geom)
	}
	weights := &DenoiserWeights{values: map[string][]float32{}}
	for name, n := range denoiserTensorLengths(cfg) {
		buf := make([]float32, n)
		for i := range buf {
			buf[i] = float32((i%7)-3) * 0.02
		}
		weights.values[name] = buf
	}
	prog := testcheck.Must(compileDenoiserProgram(cfg, weights, geom, DenoiserPrecision{MatmulWeights: dtype.F32}, denoiserHistory{}, sampling.NormalizedAttention{}))(t)
	if len(prog.contextKeys) != 2 || len(prog.stepCrossKeys) != 2 {
		t.Fatalf("got %d context keys / %d step cross keys; want 2 each (text + image)", len(prog.contextKeys), len(prog.stepCrossKeys))
	}
	branchCtx := make([]float32, (cfg.ImageContextLen+cfg.TextLen)*cfg.Dim)
	for i := range branchCtx {
		branchCtx[i] = float32((i%5)-2) * 0.1
	}
	sample := make([]float32, geom.Elements())
	condLatent := make([]float32, geom.InputElements()-geom.Elements())
	for i := range condLatent {
		condLatent[i] = float32(i%4) * 0.1
	}
	// Missing ConditioningLatent must be refused before stepping.
	if _, err := prog.Denoise(reference.Execute, DenoiseRequest{
		Steps: 1, Shift: 1, GuideScale: 1,
		CondContext: branchCtx, UncondContext: branchCtx, InitialSample: sample,
	}); err == nil {
		t.Fatal("expected refusal when ConditioningLatent is absent for InDim > OutDim")
	}
	res := testcheck.Must(prog.Denoise(reference.Execute, DenoiseRequest{
		Steps: 1, Shift: 1, GuideScale: 1,
		CondContext: branchCtx, UncondContext: branchCtx,
		ConditioningLatent: condLatent, InitialSample: sample,
	}))(t)
	if len(res.Latent) != geom.Elements() {
		t.Fatalf("denoised latent len=%d; want %d", len(res.Latent), geom.Elements())
	}
}

// referenceDenoiserPolicy: published diffusion-pipeline facts the checkpoint
// cannot carry (training timesteps, sinusoidal period, rotary base, VAE
// strides), mirrored by the g0 config capture.
var referenceDenoiserPolicy = DenoiserPolicy{
	NumTrainTimesteps:   1000,
	SinusoidalPeriod:    10000,
	RotaryFrequencyBase: 10000,
	VAEStride:           [3]int{4, 8, 8},
}

type g1Tensor struct {
	File     string  `json:"file"`
	Shape    []int   `json:"shape"`
	Elements int     `json:"elements"`
	SHA256   string  `json:"sha256"`
	Min      float64 `json:"min"`
	Max      float64 `json:"max"`
}

func loadG1Tensor(t *testing.T, dir string, spec g1Tensor) []float32 {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(spec.File)))
	if err != nil {
		t.Fatalf("missing required golden tensor: %v", err)
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); got != spec.SHA256 {
		t.Fatalf("golden tensor %s sha256=%s want %s", spec.File, got, spec.SHA256)
	}
	if len(raw) != spec.Elements*4 {
		t.Fatalf("golden tensor %s bytes=%d want %d", spec.File, len(raw), spec.Elements*4)
	}
	out := make([]float32, spec.Elements)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

type goldenNoisePlan struct {
	Seed          int64  `json:"seed"`
	Block         int    `json:"block"`
	Unroll        int    `json:"unroll"`
	Grid          int    `json:"grid"`
	CounterOffset uint64 `json:"counter_offset"`
	Elements      int    `json:"elements"`
}

type goldenDenoiseRequest struct {
	Steps         int     `json:"steps"`
	Shift         float64 `json:"shift"`
	GuideScale    float64 `json:"guide_scale"`
	Frames        int     `json:"frames"`
	Width         int     `json:"width"`
	Height        int     `json:"height"`
	Seed          int64   `json:"seed"`
	CondContext   string  `json:"cond_context"`
	UncondContext string  `json:"uncond_context"`
}

type goldenLatentShape struct {
	Channels     int `json:"channels"`
	LatentFrames int `json:"latent_frames"`
	LatentHeight int `json:"latent_height"`
	LatentWidth  int `json:"latent_width"`
	SeqLen       int `json:"seq_len"`
}

type goldenDenoiseManifest struct {
	FinalLatent g1Tensor             `json:"final_latent"`
	LatentShape goldenLatentShape    `json:"latent_shape"`
	NoisePlan   goldenNoisePlan      `json:"noise_plan"`
	Request     goldenDenoiseRequest `json:"request"`
	Sigmas      []float64            `json:"sigmas"`
	Timesteps   []int64              `json:"timesteps"`
	Traces      map[string]g1Tensor  `json:"traces"`
}

func loadDenoiseManifest(t *testing.T, name string) (goldenDenoiseManifest, string) {
	t.Helper()
	dir := testcheck.FixturePath(t, "fixtures/wan")
	raw, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatalf("missing required golden manifest: %v", err)
	}
	var manifest goldenDenoiseManifest
	testcheck.NoError(t, json.Unmarshal(raw, &manifest))
	return manifest, dir
}

func (m goldenDenoiseManifest) trace(t *testing.T, dir, name string) []float32 {
	t.Helper()
	spec, ok := m.Traces[name]
	if !ok {
		t.Fatalf("golden manifest has no trace %q", name)
	}
	return loadG1Tensor(t, dir, spec)
}

type parityStat struct {
	Max, Mean float64
	MaxIndex  int
}

func parityStats(got, want []float32) parityStat {
	stat := parityStat{}
	var sum float64
	for i := range want {
		diff := math.Abs(float64(got[i]) - float64(want[i]))
		sum += diff
		if diff > stat.Max {
			stat.Max, stat.MaxIndex = diff, i
		}
	}
	stat.Mean = sum / float64(len(want))
	return stat
}

func requireParity(t *testing.T, name string, got, want []float32, tolerance float64) parityStat {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length %d want %d", name, len(got), len(want))
	}
	stat := parityStats(got, want)
	t.Logf("%s max_abs_diff=%.6g mean_abs_diff=%.6g at=%d", name, stat.Max, stat.Mean, stat.MaxIndex)
	if stat.Max > tolerance {
		t.Fatalf("%s max abs diff %.6g > %.6g", name, stat.Max, tolerance)
	}
	return stat
}

// TestUniPCScheduleGoldenG3: shifted flow schedule vs the captured g3
// schedule (fixture-only; no model artifacts).
func TestUniPCScheduleGoldenG3(t *testing.T) {
	manifest, _ := loadDenoiseManifest(t, "g3_denoise.json")
	timesteps, sigmas, err := sampling.UniPCSchedule(referenceDenoiserPolicy.NumTrainTimesteps, manifest.Request.Steps, manifest.Request.Shift)
	testcheck.NoError(t, err)
	if len(timesteps) != len(manifest.Timesteps) || len(sigmas) != len(manifest.Sigmas) {
		t.Fatalf("schedule extent %d/%d want %d/%d", len(timesteps), len(sigmas), len(manifest.Timesteps), len(manifest.Sigmas))
	}
	for i := range timesteps {
		if timesteps[i] != manifest.Timesteps[i] {
			t.Fatalf("timestep[%d]=%d want %d", i, timesteps[i], manifest.Timesteps[i])
		}
	}
	for i := range sigmas {
		if sigmas[i] != float32(manifest.Sigmas[i]) {
			t.Fatalf("sigma[%d]=%.9g want %.9g", i, sigmas[i], manifest.Sigmas[i])
		}
	}
	t.Logf("schedule timesteps=%v sigmas=%v", timesteps, sigmas)
}

// TestNormalNoiseGoldenG3: Philox counter-based normal source vs the
// captured initial sample (fixture-only; no model artifacts).
func TestNormalNoiseGoldenG3(t *testing.T) {
	manifest, dir := loadDenoiseManifest(t, "g3_denoise.json")
	want := manifest.trace(t, dir, "step_00_sample_in")
	got := make([]float32, len(want))
	testcheck.NoError(t, sampling.FillCounterNormalNoise(got, sampling.CounterNoisePlan{
		Seed:   uint64(manifest.NoisePlan.Seed),
		Grid:   manifest.NoisePlan.Grid,
		Block:  manifest.NoisePlan.Block,
		Unroll: manifest.NoisePlan.Unroll,
	}))
	exact := 0
	var maxULP uint32
	for i := range want {
		gotBits, wantBits := math.Float32bits(got[i]), math.Float32bits(want[i])
		if gotBits == wantBits {
			exact++
			continue
		}
		ulp := gotBits - wantBits
		if wantBits > gotBits {
			ulp = wantBits - gotBits
		}
		maxULP = max(maxULP, ulp)
	}
	t.Logf("noise exact_bits=%d/%d max_ulp=%d", exact, len(want), maxULP)
	// Near-zero sines need an absolute bound. The host Box-Muller replay
	// differs from the pinned device capture by at most four float32 steps
	// at the capture's peak (9.536743e-7). Keep twice that spread, using
	// only the reference to set the scale.
	peak := max(slices.Max(want), -slices.Min(want))
	spacing := float64(math.Nextafter32(peak, math.MaxFloat32) - peak)
	requireParity(t, "noise vs step_00_sample_in", got, want, 2*4*spacing)
}
