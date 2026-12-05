package latentvideo

import (
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"

	"math/rand"
	"strings"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/trainingprogram"
)

// ditTestConfig: tiny synthetic diffusion transformer exercising every graph
// piece — 3-axis rope over a multi-frame grid, full-width QK norms, adaptive
// modulation, cross-attention with pad-broadcast context, tanh-GELU FFN,
// source-extended input channels (InDim > OutDim, the reference-edit case),
// and the shared time/text conditioning paths.
func ditTestConfig() (DenoiserConfig, LatentGeometry, int) {
	cfg := DenoiserConfig{
		Dim: 24, FFNDim: 16, FreqDim: 8,
		InDim: 4, OutDim: 2,
		NumHeads: 2, NumLayers: 2,
		TextLen: 5, Eps: 1e-6,
		PatchSize: [3]int{1, 2, 2},
		Policy: DenoiserPolicy{
			NumTrainTimesteps: 1000, SinusoidalPeriod: 10000,
			RotaryFrequencyBase: 10000, VAEStride: [3]int{4, 8, 8},
		},
	}
	geometry := LatentGeometry{
		Channels: cfg.OutDim, InputChannels: cfg.InDim,
		LatentFrames: 2, LatentHeight: 2, LatentWidth: 4,
		Grid: [3]int{2, 1, 2}, Seq: 4,
	}
	return cfg, geometry, 6
}

func TestIndexedMediaProgramBindings(t *testing.T) {
	config, geometry, _ := ditTestConfig()
	if compiled := testcheck.Must(config.CompileLatentGeometry(5, 32, 16))(t); compiled != geometry {
		t.Fatalf("ditTestConfig geometry %+v differs from CompileLatentGeometry %+v", geometry, compiled)
	}
	program := testcheck.Must(CompileDenoiserProgram(config, &DenoiserWeights{}, geometry))(t)
	for _, bindings := range []tensor.WeightBindings{program.contextWeightInputs, program.stepWeightInputs} {
		first := bindings[0]
		if bindings.Node(first.Name) != first {
			t.Fatal("indexed binding does not resolve its compiled node")
		}
	}
}

func ditTestTrainer(t *testing.T) (*ditTrainer, DiTTrainBatch) {
	t.Helper()
	cfg, geometry, textDim := ditTestConfig()
	rng := rand.New(rand.NewSource(52))
	tensors := make(map[string][]float32)
	for _, spec := range ditTensorSpecs(cfg, textDim) {
		values := make([]float32, spec.rows*spec.cols)
		norm := strings.HasSuffix(spec.name, "norm_q.weight") ||
			strings.HasSuffix(spec.name, "norm_k.weight") ||
			strings.HasSuffix(spec.name, "norm3.weight")
		for i := range values {
			if norm {
				values[i] = 1 + float32(rng.NormFloat64())*0.1
			} else {
				values[i] = float32(rng.NormFloat64()) * 0.2
			}
		}
		tensors[spec.name] = values
	}
	trainer := testcheck.Must(NewDiTTrainer(cfg, textDim, geometry, tensors, trainingprogram.BuiltinOptimizerPolicy()))(t)
	t.Cleanup(func() { trainer.Close() })
	if len(tensors) != 0 {
		t.Fatalf("trainer left %d tensors unconsumed", len(tensors))
	}
	latent := make([]float32, geometry.InputElements())
	for i := range latent {
		latent[i] = float32(rng.NormFloat64()) * 0.5
	}
	tokens := 3
	rawText := make([]float32, tokens*textDim)
	for i := range rawText {
		rawText[i] = float32(rng.NormFloat64()) * 0.5
	}
	target := make([]float32, cfg.OutDim*geometry.LatentFrames*geometry.LatentHeight*geometry.LatentWidth)
	for i := range target {
		target[i] = float32(rng.NormFloat64()) * 0.5
	}
	return trainer, DiTTrainBatch{
		Latent: latent, RawText: rawText, TextTokens: tokens,
		Timestep: 500, Target: target,
	}
}

// CompileDenoiserProgram: builds the context and step graphs for one latent
// geometry with exact F32 storage everywhere.
func CompileDenoiserProgram(c DenoiserConfig, weights *DenoiserWeights, geometry LatentGeometry) (*DenoiserProgram, error) {
	return compileDenoiserProgram(c, weights, geometry, DenoiserPrecision{MatmulWeights: dtype.F32}, denoiserHistory{}, sampling.NormalizedAttention{})
}
