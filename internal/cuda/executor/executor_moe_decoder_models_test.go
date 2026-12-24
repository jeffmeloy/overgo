//go:build cudatest

package executor

import (
	"overgo/internal/model"

	"overgo/internal/tensor"

	"overgo/internal/tensor/dtype"

	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"

	"testing"
)

func TestExecutorGPTJBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	feeds := make(map[*tensor.Tensor]reference.Value)
	seed := 3
	input := func(name string, shape tensor.Shape, scale, offset float32) *tensor.Tensor {
		item := builder.Input(name, dtype.F32, shape)
		feeds[item] = patternedValue(shape, seed, scale, offset)
		seed += 2
		return item
	}
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "gptj", EmbeddingLength: 8,
		FeedForwardLength: 12, LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{
		HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 2, RopeFrequencyBase: 10000}}
	weights := model.LayerGraphWeights{
		AttentionNorm:       input("attn_norm", tensor.MustShape(8), 0.03, 0.9),
		AttentionNormBias:   input("attn_norm_bias", tensor.MustShape(8), 0.02, -0.03),
		AttentionQ:          input("q", tensor.MustShape(8, 8), 0.03, -0.1),
		AttentionK:          input("k", tensor.MustShape(8, 8), 0.03, -0.1),
		AttentionV:          input("v", tensor.MustShape(8, 8), 0.03, -0.1),
		AttentionOutput:     input("attn_out", tensor.MustShape(8, 8), 0.03, -0.1),
		FeedForwardUp:       input("ffn_up", tensor.MustShape(8, 12), 0.03, -0.1),
		FeedForwardUpBias:   input("ffn_up_bias", tensor.MustShape(12), 0.02, -0.03),
		FeedForwardDown:     input("ffn_down", tensor.MustShape(12, 8), 0.03, -0.1),
		FeedForwardDownBias: input("ffn_down_bias", tensor.MustShape(8), 0.02, -0.03),
	}
	current := input("current", tensor.MustShape(8, 3), 0.08, -0.1)
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, current, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 2e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorRND1NonCausalMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "rnd1", EmbeddingLength: 8, FeedForwardLength: 24,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 1_000_000, NonCausalAttention: true}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 12, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 12, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 12, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 31, 0.03, 1)
	feeds[weights.AttentionQNorm] = patternedValue(weights.AttentionQNorm.Shape, 37, 0.03, 1)
	feeds[weights.AttentionKNorm] = patternedValue(weights.AttentionKNorm.Shape, 41, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 43, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorLLaDAMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "llada-moe", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000, NonCausalAttention: true}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 31, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorLagunaYaRNMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "laguna", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 4},
		LayerKVHeadCounts: []uint32{1, 1}, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 500000, RopeDimensionCount: 4, RopeScalingType: "yarn",
		RopeScalingFactor: 4, OriginalContextLength: 2048, YaRNExtFactor: 1,
		YaRNAttentionFactor: 1, YaRNBetaFast: 32, YaRNBetaSlow: 1}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1,
		ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12,
		SharedExpertFF: 10, ExpertWeightsScale: 1.25, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 16),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 16, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		AttentionOutputGate:    floatInput(builder, "attn_gate", 8, 16),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 12, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 12, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 12, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "correction", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 10),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 10),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 10, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	allWeights := []*tensor.Tensor{
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.AttentionOutputGate, weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts, weights.FeedForwardExpertBias,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	}
	feedPatterns(feeds, 11, 0.05, 0, allWeights...)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorAFMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "afmoe", BlockCount: 1, EmbeddingLength: 8,
		FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000, RopeDimensionCount: 4, NoRopeLayerStep: 4,
		SlidingWindow: 64, SlidingPattern: 4, RopeFrequencySWA: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, SharedExpertCount: 2, SharedExpertFF: 12,
		ExpertWeightsScale: 2.826, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionPostNorm:      floatInput(builder, "attn_post_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		AttentionOutputGate:    floatInput(builder, "attn_gate", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardPostNorm:    floatInput(builder, "ffn_post_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "correction", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.AttentionOutputGate, weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts, weights.FeedForwardExpertBias,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	feedPatterns(feeds, 37, 0.03, 1,
		weights.AttentionNorm, weights.AttentionPostNorm, weights.AttentionQNorm,
		weights.AttentionKNorm, weights.FeedForwardNorm, weights.FeedForwardPostNorm,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorOLMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "olmoe", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 8),
		AttentionV:             floatInput(builder, "v", 8, 8),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 8),
		AttentionKNorm:         floatInput(builder, "k_norm", 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 12, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 12, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 12, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorMixtralBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "llama", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 12, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 12, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 12, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorPhiMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "phimoe", BlockCount: 1, ContextLength: 128,
		EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{OriginalContextLength: 32,

		HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000,
		RopeScalingType: "longrope", RopeAttentionFactor: 1.1}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionNormBias:      floatInput(builder, "attn_norm_bias", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 8),
		AttentionV:             floatInput(builder, "v", 8, 8),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionOutputBias:    floatInput(builder, "attn_out_bias", 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardNormBias:    floatInput(builder, "ffn_norm_bias", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 12, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 12, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 12, 8, 4),
		RopeFactors:            floatInput(builder, "rope_long", 2),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	feedPatterns(feeds, 43, 0.01, 0, weights.AttentionNormBias, weights.AttentionOutputBias, weights.FeedForwardNormBias)
	ropeValue, valueErr := reference.NewValue(weights.RopeFactors.Shape, []float32{1, 1.25})
	if valueErr != nil {
		t.Fatal(valueErr)
	}
	feeds[weights.RopeFactors] = ropeValue
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorEXAOneMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "exaone-moe", BlockCount: 4, EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeFrequencySWA: 500000,
		SlidingWindow: 128, SlidingPattern: 4}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1.5,
		SharedExpertFF: 12, ExpertGatingFunc: 2, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardSharedGate,
		weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	feeds[weights.FeedForwardExpertBias] = patternedValue(weights.FeedForwardExpertBias.Shape, 47, 0.02, 0)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorBailingMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "bailingmoe", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1.25,
		SharedExpertCount: 2, SharedExpertFF: 12, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardSharedGate,
		weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorDeepSeekMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "deepseek", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1.3,
		SharedExpertCount: 2, SharedExpertFF: 12},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardSharedGate,
		weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorGraniteMoEUngatedBlockMatchesReference(t *testing.T) {
	for _, architecture := range []string{"granitemoe", "granite"} {
		t.Run(architecture, func(t *testing.T) {
			builder := tensor.NewBuilder()
			spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: architecture, BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 6,

				ResidualScale: 0.5,

				RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1,
				ExpertWeightsNorm: true, SharedExpertFF: 5},
			}
			input := floatInput(builder, "input", 8, 3)
			weights := model.LayerGraphWeights{
				AttentionNorm:          floatInput(builder, "attn_norm", 8),
				AttentionQ:             floatInput(builder, "q", 8, 8),
				AttentionK:             floatInput(builder, "k", 8, 4),
				AttentionV:             floatInput(builder, "v", 8, 4),
				AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
				FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
				FeedForwardRouter:      floatInput(builder, "router", 8, 4),
				FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
				FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
				FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 5),
				FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 5),
				FeedForwardSharedDown:  floatInput(builder, "shared_down", 5, 8),
			}
			layerInput := input
			var deepstack *tensor.Tensor
			if architecture == "granite" {
				deepstack = builder.Input("deepstack_input", dtype.F32, input.Shape)
				layerInput = builder.Add(layerInput, deepstack)
			}
			result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, layerInput, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
			feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
			if deepstack != nil {
				feeds[deepstack] = patternedValue(deepstack.Shape, 7, 0.04, 0)
			}
			feedPatterns(feeds, 11, 0.05, 0,
				weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
				weights.FeedForwardRouter, weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
				weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
			)
			feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
			checkCUDAGraph(t, feeds,
				graphOutputCheck{output: result.Output, tolerance: 1e-3},
				graphOutputCheck{output: result.Key, tolerance: 7e-5},
				graphOutputCheck{output: result.Value, tolerance: 5e-5},
			)
		})
	}
}

func TestExecutorSmallThinkerBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "smallthinker", BlockCount: 4, EmbeddingLength: 8, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeFrequencySWA: 20000,
		SlidingWindow: 128, SlidingPattern: 4, NoRopeLayerStep: 4}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true, ExpertGatingFunc: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "qkv", 8, 16),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateExperts, weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorDOTS1BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "dots1", BlockCount: 2,
		EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1,
		ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, SharedExpertCount: 2, SharedExpertFF: 12,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true, ExpertGatingFunc: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "qkv", 8, 24),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardExpertBias,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp,
		weights.FeedForwardSharedDown,
	)
	feedPatterns(feeds, 37, 0.03, 1,
		weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm,
		weights.FeedForwardNorm,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorMiniMaxM2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "minimax-m2", BlockCount: 1, EmbeddingLength: 8,
		FeedForwardLength: 6,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 2, RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, ExpertWeightsScale: 1.25, ExpertGatingFunc: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "qkv", 8, 16),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 8),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardExpertBias,
	)
	feedPatterns(feeds, 37, 0.03, 1,
		weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm,
		weights.FeedForwardNorm,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorGrokBlockMatchesReference(t *testing.T) {
	for _, test := range []struct {
		name  string
		gated bool
		dense bool
	}{
		{name: "ungated"},
		{name: "gated-dense", gated: true, dense: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "grok", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 12,

				RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeScalingType: "yarn",
				RopeScalingFactor: 4, OriginalContextLength: 2048, YaRNExtFactor: 1,
				YaRNAttentionFactor: 1.25, YaRNBetaFast: 8, YaRNBetaSlow: 1,
				AttentionScale: 0.25, AttentionSoftcap: 30}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				ExpertWeightsScale: 1.25, ExpertWeightsNorm: true},
			}
			input := floatInput(builder, "input", 8, 3)
			weights := model.LayerGraphWeights{
				AttentionNorm:          floatInput(builder, "attn_norm", 8),
				AttentionQKV:           floatInput(builder, "qkv", 8, 16),
				AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
				AttentionPostNorm:      floatInput(builder, "attn_post_norm", 8),
				FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
				FeedForwardRouter:      floatInput(builder, "router", 8, 4),
				FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
				FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
				FeedForwardPostNorm:    floatInput(builder, "ffn_post_norm", 8),
			}
			if test.gated {
				weights.FeedForwardGateExperts = floatInput(builder, "gate_exps", 8, 6, 4)
			}
			if test.dense {
				weights.FeedForwardGate = floatInput(builder, "dense_gate", 8, 12)
				weights.FeedForwardUp = floatInput(builder, "dense_up", 8, 12)
				weights.FeedForwardDown = floatInput(builder, "dense_down", 12, 8)
			}
			result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
				builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
			))(t)
			feeds := map[*tensor.Tensor]reference.Value{
				input: patternedValue(input.Shape, 3, 0.2, 0),
			}
			matrices := []*tensor.Tensor{
				weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
				weights.FeedForwardGateExperts, weights.FeedForwardUpExperts,
				weights.FeedForwardDownExperts, weights.FeedForwardGate,
				weights.FeedForwardUp, weights.FeedForwardDown,
			}
			for index, node := range matrices {
				if node != nil {
					feeds[node] = patternedValue(node.Shape, index+11, 0.05, 0)
				}
			}
			feedPatterns(feeds, 37, 0.03, 1,
				weights.AttentionNorm, weights.AttentionPostNorm, weights.FeedForwardNorm,
				weights.FeedForwardPostNorm,
			)
			checkCUDAGraph(t, feeds,
				graphOutputCheck{output: result.Output, tolerance: 2e-3},
				graphOutputCheck{output: result.Key, tolerance: 7e-5},
				graphOutputCheck{output: result.Value, tolerance: 5e-5},
			)
		})
	}
}

func TestExecutorMellumBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mellum", BlockCount: 4, EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeScalingType: "yarn",
		RopeScalingFactor: 4, OriginalContextLength: 2048, YaRNExtFactor: 1,
		YaRNAttentionFactor: 1.25, YaRNBetaFast: 32, YaRNBetaSlow: 1,
		SlidingWindow: 128, SlidingPattern: 4}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 3,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorQwenBlockMatchesReference(t *testing.T) {
	b := tensor.NewBuilder()
	s := model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000}}
	in := floatInput(b, "input", 8, 3)
	w := model.LayerGraphWeights{
		AttentionNorm: floatInput(b, "an", 8), AttentionQKV: floatInput(b, "qkv", 8, 24), AttentionQKVBias: floatInput(b, "qkvb", 24), AttentionOutput: floatInput(b, "o", 8, 8), FeedForwardNorm: floatInput(b, "fn", 8), FeedForwardGate: floatInput(b, "fg", 8, 12), FeedForwardUp: floatInput(b, "fu", 8, 12), FeedForwardDown: floatInput(b, "fd", 12, 8),
	}
	r := testcheck.Must(buildFixtureDenseBlockCachedForLayer(b, in, s, w, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{in: patternedValue(in.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0, w.AttentionQKV, w.AttentionQKVBias, w.AttentionOutput, w.FeedForwardGate, w.FeedForwardUp, w.FeedForwardDown)
	feedPatterns(feeds, 31, 0.03, 1, w.AttentionNorm, w.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: r.Output, tolerance: 1e-3},
		graphOutputCheck{output: r.Key, tolerance: 7e-5},
		graphOutputCheck{output: r.Value, tolerance: 5e-5},
	)
}

func TestExecutorChatGLMBlockMatchesReference(t *testing.T) {
	b := tensor.NewBuilder()
	s := model.Spec{CommonSpec: model.CommonSpec{Architecture: "chatglm", EmbeddingLength: 8, FeedForwardLength: 12, RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4, RopeFrequencyBase: 10000}}
	in := floatInput(b, "input", 8, 3)
	w := model.LayerGraphWeights{AttentionNorm: floatInput(b, "an", 8), AttentionQKV: floatInput(b, "qkv", 8, 16), AttentionOutput: floatInput(b, "o", 8, 8), FeedForwardNorm: floatInput(b, "fn", 8), FeedForwardUp: floatInput(b, "fu", 8, 24), FeedForwardDown: floatInput(b, "fd", 12, 8)}
	r := testcheck.Must(buildFixtureDenseBlockCachedForLayer(b, in, s, w, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{in: patternedValue(in.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0, w.AttentionQKV, w.AttentionOutput, w.FeedForwardUp, w.FeedForwardDown)
	feedPatterns(feeds, 31, 0.03, 1, w.AttentionNorm, w.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: r.Output, tolerance: 1e-3},
		graphOutputCheck{output: r.Key, tolerance: 7e-5},
		graphOutputCheck{output: r.Value, tolerance: 5e-5},
	)
}

func TestExecutorHunyuanDenseBlockMatchesReference(t *testing.T) {
	testExecutorHunyuanBlockMatchesReference(t, "hunyuan-dense", [4]int32{1, 1, 0, 0})
}

func TestExecutorHunyuanVLBlockMatchesReference(t *testing.T) {
	testExecutorHunyuanBlockMatchesReference(t, "hunyuan_vl", [4]int32{1, 1, 0, 0})
}

func testExecutorHunyuanBlockMatchesReference(t *testing.T, architecture string, sections [4]int32) {
	b := tensor.NewBuilder()
	s := model.Spec{CommonSpec: model.CommonSpec{Architecture: architecture, EmbeddingLength: 8, FeedForwardLength: 12, RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4, RopeSections: sections, RopeFrequencyBase: 40000}}
	in := floatInput(b, "input", 8, 3)
	w := model.LayerGraphWeights{AttentionNorm: floatInput(b, "an", 8), AttentionQKV: floatInput(b, "qkv", 8, 16), AttentionOutput: floatInput(b, "o", 8, 8), AttentionQNorm: floatInput(b, "qn", 4), AttentionKNorm: floatInput(b, "kn", 4), FeedForwardNorm: floatInput(b, "fn", 8), FeedForwardGate: floatInput(b, "fg", 8, 12), FeedForwardUp: floatInput(b, "fu", 8, 12), FeedForwardDown: floatInput(b, "fd", 12, 8)}
	r := testcheck.Must(buildFixtureDenseBlockCachedForLayer(b, in, s, w, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{in: patternedValue(in.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0, w.AttentionQKV, w.AttentionOutput, w.FeedForwardGate, w.FeedForwardUp, w.FeedForwardDown)
	feedPatterns(feeds, 31, 0.03, 1, w.AttentionNorm, w.AttentionQNorm, w.AttentionKNorm, w.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: r.Output, tolerance: 1e-3},
		graphOutputCheck{output: r.Key, tolerance: 7e-5},
		graphOutputCheck{output: r.Value, tolerance: 5e-5},
	)
}

func TestExecutorCogVLMTokenBlockMatchesReference(t *testing.T) {
	b := tensor.NewBuilder()
	s := model.Spec{CommonSpec: model.CommonSpec{Architecture: "cogvlm", EmbeddingLength: 8, FeedForwardLength: 12, RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4, RopeFrequencyBase: 10000}}
	in := floatInput(b, "input", 8, 3)
	w := model.LayerGraphWeights{AttentionNorm: floatInput(b, "an", 8), AttentionQKV: floatInput(b, "qkv", 8, 24), AttentionOutput: floatInput(b, "o", 8, 8), FeedForwardNorm: floatInput(b, "fn", 8), FeedForwardGate: floatInput(b, "fg", 8, 12), FeedForwardUp: floatInput(b, "fu", 8, 12), FeedForwardDown: floatInput(b, "fd", 12, 8)}
	r := testcheck.Must(buildFixtureDenseBlockCachedForLayer(b, in, s, w, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{in: patternedValue(in.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0, w.AttentionQKV, w.AttentionOutput, w.FeedForwardGate, w.FeedForwardUp, w.FeedForwardDown)
	feedPatterns(feeds, 31, 0.03, 1, w.AttentionNorm, w.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: r.Output, tolerance: 1e-3},
		graphOutputCheck{output: r.Key, tolerance: 7e-5},
		graphOutputCheck{output: r.Value, tolerance: 5e-5},
	)
}

func TestExecutorDBRXBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "dbrx", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 6,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		AttentionClamp: 0.35, RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "qkv", 8, 16),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:        floatInput(builder, "attn_out_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateExperts, weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorArcticBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "arctic", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:        floatInput(builder, "dense_gate", 8, 8),
		FeedForwardUp:          floatInput(builder, "dense_up", 8, 8),
		FeedForwardDown:        floatInput(builder, "dense_down", 8, 8),
		FeedForwardExpertNorm:  floatInput(builder, "expert_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 12, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 12, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 12, 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feedPatterns(feeds, 37, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm, weights.FeedForwardExpertNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}
