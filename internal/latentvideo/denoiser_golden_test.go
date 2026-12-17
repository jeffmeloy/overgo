//go:build integration

package latentvideo

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	"overgo/internal/model"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// Golden parity tolerances vs the CUDA capture engine (absolute, max
// element). Derivation: the goldens are f32 CUDA captures while the
// reference backend accumulates in f64, so residual disagreement is purely
// engine accumulation order (the reference repo's own real block-0
// host-vs-CUDA gate is 0.08 max-abs). Measured 2026-08-09 on this port
// (values logged verbatim by the tests): timestep conditioning bit-exact
// (0); block-0 seams worst 4.20e-5 (self_attn, both branches); 30-block
// outputs worst 1.43e-4 (block 8); step-0 branch outputs worst 3.8e-6;
// trajectory branch outputs worst 2.40e-5; guided model outputs worst
// 1.59e-4 (g4 step 1); sampler samples worst 1.33e-4; final latents 2.52e-5
// (g3) / 1.33e-4 (g4). Gates: measured worst x ~2.5.
const (
	goldenSeamTolerance        = 1e-4
	goldenBlockOutputTolerance = 4e-4
	goldenBranchTolerance      = 1e-5
	goldenGuidedTolerance      = 4e-4
	goldenSampleTolerance      = 4e-4
	goldenFinalTolerance       = 4e-4
)

func loadRawContext(t testing.TB, dir, file string, elements int) []float32 {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, filepath.FromSlash(file)))
	if err != nil {
		t.Fatalf("missing required golden context: %v", err)
	}
	if len(raw) != elements*4 {
		t.Fatalf("golden context %s bytes=%d want %d", file, len(raw), elements*4)
	}
	out := make([]float32, elements)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
	}
	return out
}

type denoiserFixtureState struct {
	once    sync.Once
	config  DenoiserConfig
	weights *DenoiserWeights
	err     error
}

var denoiserFixtureShared denoiserFixtureState

// denoiserFixture: the 5.7GB F32 weight set loads once for the whole test
// binary (no duplication; both graphs reference the same slices).
func denoiserFixture(t testing.TB) (DenoiserConfig, *DenoiserWeights) {
	t.Helper()
	dir := wanModelDir(t)
	denoiserFixtureShared.once.Do(func() {
		config, err := LoadDenoiserConfig(dir, referenceDenoiserPolicy)
		if err != nil {
			denoiserFixtureShared.err = err
			return
		}
		weights, err := LoadDenoiserWeights(dir, config)
		if err != nil {
			denoiserFixtureShared.err = err
			return
		}
		denoiserFixtureShared.config, denoiserFixtureShared.weights = config, weights
	})
	if denoiserFixtureShared.err != nil {
		t.Fatalf("denoiser fixture: %v", denoiserFixtureShared.err)
	}
	return denoiserFixtureShared.config, denoiserFixtureShared.weights
}

// TestTimestepConditioningGoldenG2: sinusoidal + embedding + projection over
// the real weights vs the g2 host capture (same engine class; tolerance 0).
func TestTimestepConditioningGoldenG2(t *testing.T) {
	dir := testcheck.FixturePath(t, "fixtures/wan")
	raw, err := os.ReadFile(filepath.Join(dir, "g2_timestep_conditioning.json"))
	if err != nil {
		t.Fatalf("missing required golden manifest: %v", err)
	}
	var manifest struct {
		HeadE    g1Tensor `json:"head_e"`
		BlockE   g1Tensor `json:"block_e"`
		Schedule struct {
			Timesteps []int64 `json:"timesteps"`
		} `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &manifest))
	config, weights := denoiserFixture(t)
	values := make([]float64, len(manifest.Schedule.Timesteps))
	for i, timestep := range manifest.Schedule.Timesteps {
		values[i] = float64(timestep)
	}
	headE, blockE, err := CompileTimestepConditioning(values, weights.TimestepWeights(config))
	testcheck.NoError(t, err)
	requireParity(t, "g2 head_e", headE, loadG1Tensor(t, dir, manifest.HeadE), 0)
	requireParity(t, "g2 block_e", blockE, loadG1Tensor(t, dir, manifest.BlockE), 0)
}

type blockSeam struct {
	name string
	node *tensor.Tensor
}

func blockSeams(result model.ConditionedDiffusionBlockResult) []blockSeam {
	return []blockSeam{
		{"self_q_projected", result.SelfQueryProjected},
		{"self_k_projected", result.SelfKeyProjected},
		{"self_v_projected", result.SelfValueProjected},
		{"self_q_norm", result.SelfQueryNormed},
		{"self_k_norm", result.SelfKeyNormed},
		{"self_q_rope", result.SelfQueryRotated},
		{"self_k_rope", result.SelfKeyRotated},
		{"self_sdpa", result.SelfAttention},
		{"self_attn", result.SelfProjected},
		{"self_residual", result.SelfResidual},
		{"cross_attn", result.CrossProjected},
		{"cross_residual", result.CrossResidual},
		{"ffn", result.FeedForward},
		{"ffn_residual", result.Output},
	}
}

func newGoldenDenoiserProgram(t *testing.T, manifest goldenDenoiseManifest) *DenoiserProgram {
	t.Helper()
	config, weights := denoiserFixture(t)
	geometry := testcheck.Must(config.CompileLatentGeometry(manifest.Request.Frames, manifest.Request.Width, manifest.Request.Height))(t)
	shape := manifest.LatentShape
	if geometry.Channels != shape.Channels || geometry.LatentFrames != shape.LatentFrames ||
		geometry.LatentHeight != shape.LatentHeight || geometry.LatentWidth != shape.LatentWidth ||
		geometry.Seq != shape.SeqLen {
		t.Fatalf("latent geometry %+v differs from golden %+v", geometry, shape)
	}
	program := testcheck.Must(CompileDenoiserProgram(config, weights, geometry))(t)
	return program
}

func logHeapPeak(t *testing.T, scope string) {
	t.Helper()
	var stats runtime.MemStats
	runtime.ReadMemStats(&stats)
	t.Logf("%s heap_alloc_bytes=%d total_alloc_bytes=%d", scope, stats.HeapAlloc, stats.TotalAlloc)
}

// TestDenoiserGoldenDenoiseG3: the full graph-routed denoiser vs the exact
// CUDA capture — block-0 intra-block seams, all 30 per-block outputs on
// both branches, per-step branch/guided/sampler tensors, and the final
// latent. Reference backend executes both graphs.
func TestDenoiserGoldenDenoiseG3(t *testing.T) {
	manifest, dir := loadDenoiseManifest(t, "g3_denoise.json")
	program := newGoldenDenoiserProgram(t, manifest)
	run := reference.Execute
	config := program.Config
	contextElements := config.TextLen * config.Dim
	condContext := loadRawContext(t, dir, manifest.Request.CondContext, contextElements)
	uncondContext := loadRawContext(t, dir, manifest.Request.UncondContext, contextElements)
	sampleIn := manifest.trace(t, dir, "step_00_sample_in")

	timesteps, _, err := sampling.UniPCSchedule(config.Policy.NumTrainTimesteps, manifest.Request.Steps, manifest.Request.Shift)
	testcheck.NoError(t, err)
	headE, blockE, err := CompileTimestepConditioning([]float64{float64(timesteps[0])}, program.weights.TimestepWeights(config))
	testcheck.NoError(t, err)
	patchTokens := testcheck.Must(program.PatchifyLatent(sampleIn))(t)

	// Step-0 per-branch probes: block-0 seams, all block outputs, head.
	seams := blockSeams(program.Blocks[0])
	outputs := []*tensor.Tensor{program.Head}
	for _, seam := range seams {
		outputs = append(outputs, seam.node)
	}
	for _, block := range program.Blocks {
		outputs = append(outputs, block.Output)
	}
	branches := []struct {
		name    string
		context []float32
	}{
		{"cond", condContext},
		{"uncond", uncondContext},
	}
	var worstSeam, worstBlock parityStat
	worstBlockIndex := -1
	blockMax := make([]float64, len(program.Blocks))
	for _, branch := range branches {
		projection := testcheck.Must(program.ProjectContext(run, branch.context))(t)
		values := testcheck.Must(program.Forward(run, patchTokens, blockE, headE, projection, outputs))(t)
		for _, seam := range seams {
			name := fmt.Sprintf("step_00_block_00_%s_%s", branch.name, seam.name)
			stat := requireParity(t, name, values[seam.node].Data, manifest.trace(t, dir, name), goldenSeamTolerance)
			if stat.Max > worstSeam.Max {
				worstSeam = stat
			}
		}
		for index, block := range program.Blocks {
			name := fmt.Sprintf("step_00_block_%02d_%s", index, branch.name)
			want := manifest.trace(t, dir, name)
			got := values[block.Output].Data
			if len(got) != len(want) {
				t.Fatalf("%s: length %d want %d", name, len(got), len(want))
			}
			stat := parityStats(got, want)
			blockMax[index] = max(blockMax[index], stat.Max)
			if stat.Max > worstBlock.Max {
				worstBlock, worstBlockIndex = stat, index
			}
			if stat.Max > goldenBlockOutputTolerance {
				t.Fatalf("%s max abs diff %.6g > %.6g", name, stat.Max, goldenBlockOutputTolerance)
			}
		}
		branchOut := testcheck.Must(program.UnpatchifyLatent(values[program.Head].Data))(t)
		name := "step_00_branch_output_" + branch.name
		requireParity(t, name, branchOut, manifest.trace(t, dir, name), goldenBranchTolerance)
	}
	t.Logf("step-0 worst seam max_abs_diff=%.6g; worst block=%d max_abs_diff=%.6g", worstSeam.Max, worstBlockIndex, worstBlock.Max)
	for index, value := range blockMax {
		t.Logf("block_%02d worst-branch max_abs_diff=%.6g", index, value)
	}

	// Full guided trajectory from the captured initial sample.
	result := testcheck.Must(program.Denoise(run, DenoiseRequest{
		Steps: manifest.Request.Steps, Shift: manifest.Request.Shift,
		GuideScale:    manifest.Request.GuideScale,
		CondContext:   condContext,
		UncondContext: uncondContext,
		InitialSample: sampleIn,
		TraceSteps:    true,
	}))(t)
	for i, step := range result.Steps {
		prefix := fmt.Sprintf("step_%02d_", i)
		requireParity(t, prefix+"sample_in", step.SampleIn, manifest.trace(t, dir, prefix+"sample_in"), goldenSampleTolerance)
		requireParity(t, prefix+"branch_output_cond", step.CondOutput, manifest.trace(t, dir, prefix+"branch_output_cond"), goldenGuidedTolerance)
		requireParity(t, prefix+"branch_output_uncond", step.UncondOutput, manifest.trace(t, dir, prefix+"branch_output_uncond"), goldenGuidedTolerance)
		requireParity(t, prefix+"model_output", step.ModelOutput, manifest.trace(t, dir, prefix+"model_output"), goldenGuidedTolerance)
		requireParity(t, prefix+"sample_out", step.SampleOut, manifest.trace(t, dir, prefix+"sample_out"), goldenSampleTolerance)
	}
	requireParity(t, "final_latent", result.Latent, loadG1Tensor(t, dir, manifest.FinalLatent), goldenFinalTolerance)
	logHeapPeak(t, "g3 denoise")
}

// TestDenoiserGoldenDenoiseG4: the temporal 5-frame clip — multi-frame
// rotary coordinates and a 2-step trajectory vs the g4 capture.
func TestDenoiserGoldenDenoiseG4(t *testing.T) {
	manifest, dir := loadDenoiseManifest(t, "g4_denoise.json")
	program := newGoldenDenoiserProgram(t, manifest)
	run := reference.Execute
	config := program.Config
	contextElements := config.TextLen * config.Dim
	condContext := loadRawContext(t, dir, manifest.Request.CondContext, contextElements)
	uncondContext := loadRawContext(t, dir, manifest.Request.UncondContext, contextElements)
	sampleIn := manifest.trace(t, dir, "step_00_sample_in")

	result := testcheck.Must(program.Denoise(run, DenoiseRequest{
		Steps: manifest.Request.Steps, Shift: manifest.Request.Shift,
		GuideScale:    manifest.Request.GuideScale,
		CondContext:   condContext,
		UncondContext: uncondContext,
		InitialSample: sampleIn,
		TraceSteps:    true,
	}))(t)
	if len(result.Timesteps) != len(manifest.Timesteps) {
		t.Fatalf("timesteps %d want %d", len(result.Timesteps), len(manifest.Timesteps))
	}
	for i := range result.Timesteps {
		if result.Timesteps[i] != manifest.Timesteps[i] {
			t.Fatalf("timestep[%d]=%d want %d", i, result.Timesteps[i], manifest.Timesteps[i])
		}
	}
	for i, step := range result.Steps {
		prefix := fmt.Sprintf("step_%02d_", i)
		requireParity(t, prefix+"sample_in", step.SampleIn, manifest.trace(t, dir, prefix+"sample_in"), goldenSampleTolerance)
		requireParity(t, prefix+"branch_output_cond", step.CondOutput, manifest.trace(t, dir, prefix+"branch_output_cond"), goldenGuidedTolerance)
		requireParity(t, prefix+"branch_output_uncond", step.UncondOutput, manifest.trace(t, dir, prefix+"branch_output_uncond"), goldenGuidedTolerance)
		requireParity(t, prefix+"model_output", step.ModelOutput, manifest.trace(t, dir, prefix+"model_output"), goldenGuidedTolerance)
		requireParity(t, prefix+"sample_out", step.SampleOut, manifest.trace(t, dir, prefix+"sample_out"), goldenSampleTolerance)
	}
	requireParity(t, "final_latent", result.Latent, loadG1Tensor(t, dir, manifest.FinalLatent), goldenFinalTolerance)
	logHeapPeak(t, "g4 denoise")
}
