//go:build cudatest

package executor

import (
	"fmt"

	"overgo/internal/model"

	"overgo/internal/tensor"

	"overgo/internal/tensor/dtype"

	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"

	"testing"
)

func TestExecutorJaisBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "jais", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDisabled: true, AttentionScale: 0.25, MaxALiBiBias: 8},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionNormBias:   floatInput(builder, "attn_norm_bias", 8),
		AttentionQKV:        floatInput(builder, "qkv", 8, 24),
		AttentionQKVBias:    floatInput(builder, "qkv_bias", 24),
		AttentionOutput:     floatInput(builder, "attn_out", 8, 8),
		AttentionOutputBias: floatInput(builder, "attn_out_bias", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardNormBias: floatInput(builder, "ffn_norm_bias", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardGateBias: floatInput(builder, "ffn_gate_bias", 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardUpBias:   floatInput(builder, "ffn_up_bias", 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardDownBias: floatInput(builder, "ffn_down_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feedPatterns(feeds, 31, 0.03, 1, weights.AttentionNorm, weights.FeedForwardNorm)
	feedPatterns(feeds, 41, 0.02, 0,
		weights.AttentionNormBias, weights.AttentionQKVBias, weights.AttentionOutputBias,
		weights.FeedForwardNormBias, weights.FeedForwardGateBias,
		weights.FeedForwardUpBias, weights.FeedForwardDownBias,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorOpenELMBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "openelm", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 4},
		LayerKVHeadCounts: []uint32{1, 2}, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{LayerFeedForward: []uint32{12, 16}},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQKV:    floatInput(builder, "qkv", 8, 32),
		AttentionQNorm:  floatInput(builder, "q_norm", 4),
		AttentionKNorm:  floatInput(builder, "k_norm", 4),
		AttentionOutput: floatInput(builder, "attn_out", 16, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 16),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 16),
		FeedForwardDown: floatInput(builder, "ffn_down", 16, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feedPatterns(feeds, 31, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm, weights.FeedForwardNorm)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorDeciMixedLayersMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "deci", BlockCount: 4, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 2, 0, 0},
		LayerKVHeadCounts: []uint32{1, 0, 0, 0}, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{LayerFeedForward: []uint32{12, 12, 12, 0}},
	}
	input := floatInput(builder, "input", 8, 3)
	current := input
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	keys := make([]*tensor.Tensor, 4)
	values := make([]*tensor.Tensor, 4)
	for layer := range uint32(4) {
		weights := model.LayerGraphWeights{}
		weighted := make([]*tensor.Tensor, 0, 7)
		if layer == 0 {
			weights.AttentionNorm = floatInput(builder, "full_attn_norm", 8)
			weights.AttentionQKV = floatInput(builder, "full_qkv", 8, 16)
			weights.AttentionOutput = floatInput(builder, "full_attn_out", 8, 8)
			weighted = append(weighted, weights.AttentionNorm)
			feeds[weights.AttentionQKV] = patternedValue(weights.AttentionQKV.Shape, 11, 0.05, 0)
			feeds[weights.AttentionOutput] = patternedValue(weights.AttentionOutput.Shape, 13, 0.05, 0)
		}
		if layer == 1 {
			weights.AttentionNorm = floatInput(builder, "linear_attn_norm", 8)
			weights.AttentionOutput = floatInput(builder, "linear_attn_out", 8, 8)
			weights.AttentionOutputBias = floatInput(builder, "linear_attn_bias", 8)
			weighted = append(weighted, weights.AttentionNorm)
			feeds[weights.AttentionOutput] = patternedValue(weights.AttentionOutput.Shape, 17, 0.05, 0)
			feeds[weights.AttentionOutputBias] = patternedValue(weights.AttentionOutputBias.Shape, 19, 0.02, 0)
		}
		if layer < 3 {
			weights.FeedForwardNorm = floatInput(builder, fmt.Sprintf("ffn_norm_%d", layer), 8)
			weights.FeedForwardGate = floatInput(builder, fmt.Sprintf("ffn_gate_%d", layer), 8, 12)
			weights.FeedForwardUp = floatInput(builder, fmt.Sprintf("ffn_up_%d", layer), 8, 12)
			weights.FeedForwardDown = floatInput(builder, fmt.Sprintf("ffn_down_%d", layer), 12, 8)
			weights.FeedForwardGateBias = floatInput(builder, fmt.Sprintf("ffn_gate_bias_%d", layer), 12)
			weights.FeedForwardUpBias = floatInput(builder, fmt.Sprintf("ffn_up_bias_%d", layer), 12)
			weights.FeedForwardDownBias = floatInput(builder, fmt.Sprintf("ffn_down_bias_%d", layer), 8)
			weighted = append(weighted, weights.FeedForwardNorm)
			for index, node := range []*tensor.Tensor{
				weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
				weights.FeedForwardGateBias, weights.FeedForwardUpBias, weights.FeedForwardDownBias,
			} {
				feeds[node] = patternedValue(node.Shape, int(layer)*20+index+23, 0.04, 0)
			}
		}
		for index, node := range weighted {
			feeds[node] = patternedValue(node.Shape, int(layer)*10+index+41, 0.03, 1)
		}
		result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
			builder, current, spec, weights, []uint32{0, 1, 2}, nil, nil, layer,
		))(t)
		current, keys[layer], values[layer] = result.Output, result.Key, result.Value
	}
	checks := []graphOutputCheck{{output: current, tolerance: 1e-3}}
	for layer := range keys {
		checks = append(checks,
			graphOutputCheck{output: keys[layer], tolerance: 7e-5},
			graphOutputCheck{output: values[layer], tolerance: 7e-5},
		)
	}
	checkCUDAGraph(t, feeds, checks...)
}

func TestExecutorBailingMoE2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "bailingmoe2", BlockCount: 2,
		EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1,

		ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		SharedExpertCount: 2, SharedExpertFF: 10, ExpertWeightsScale: 1.25,
		ExpertWeightsNorm: true, ExpertGatingFunc: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "qkv", 8, 16),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 10),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 10),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 10, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQKV, weights.AttentionOutput,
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

func TestExecutorChameleonSandwichBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "chameleon", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5,
		SandwichNorm:   true}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000, QKNormEpsilon: 1e-5},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:      floatInput(builder, "attn_norm", 8),
		AttentionQ:         floatInput(builder, "q", 8, 8),
		AttentionK:         floatInput(builder, "k", 8, 4),
		AttentionV:         floatInput(builder, "v", 8, 4),
		AttentionOutput:    floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:     floatInput(builder, "q_norm", 4, 2),
		AttentionKNorm:     floatInput(builder, "k_norm", 4, 1),
		AttentionQNormBias: floatInput(builder, "q_norm_bias", 4, 2),
		AttentionKNormBias: floatInput(builder, "k_norm_bias", 4, 1),
		FeedForwardNorm:    floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:    floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:      floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:    floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.AttentionQNormBias, weights.AttentionKNormBias,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 31, 0.03, 1)
	feeds[weights.AttentionQNorm] = patternedValue(weights.AttentionQNorm.Shape, 37, 0.03, 1)
	feeds[weights.AttentionKNorm] = patternedValue(weights.AttentionKNorm.Shape, 41, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 43, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorDeepSeek2AbsorbedMLABlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "deepseek2", BlockCount: 27, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 6, ValueLength: 4,
		KVLoRARank: 3, RopeDimensionCount: 2, RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1}}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:             floatInput(builder, "attn_norm", 8),
		AttentionQ:                floatInput(builder, "q", 8, 12),
		AttentionKVAMQA:           floatInput(builder, "kv_a", 8, 5),
		AttentionKVANorm:          floatInput(builder, "kv_norm", 3),
		AttentionKB:               floatInput(builder, "k_b", 4, 3, 2),
		AttentionVB:               floatInput(builder, "v_b", 3, 4, 2),
		AttentionOutput:           floatInput(builder, "attn_out", 8, 8),
		AttentionTemperatureScale: floatInput(builder, "temperature", 1, 1, 2),
		FeedForwardNorm:           floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:           floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:             floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:           floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureCachedBlock(builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0, false))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.05, -0.1)}
	feedPatterns(feeds, 5, 0.025, 0.1,
		weights.AttentionNorm, weights.AttentionQ,
		weights.AttentionKVAMQA, weights.AttentionKVANorm, weights.AttentionKB, weights.AttentionVB,
		weights.AttentionOutput, weights.FeedForwardNorm, weights.FeedForwardGate,
		weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feeds[weights.AttentionTemperatureScale] = reference.Value{Shape: weights.AttentionTemperatureScale.Shape, Data: []float32{1, 1.1}}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorPLMMLABlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "plm", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 6, ValueLength: 4,
		KVLoRARank: 3, RopeDimensionCount: 2, RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:    floatInput(builder, "attn_norm", 8),
		AttentionQ:       floatInput(builder, "q", 8, 12),
		AttentionKVAMQA:  floatInput(builder, "kv_a", 8, 5),
		AttentionKVANorm: floatInput(builder, "kv_a_norm", 3),
		AttentionKVB:     floatInput(builder, "kv_b", 3, 16),
		AttentionOutput:  floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm:  floatInput(builder, "ffn_norm", 8),
		FeedForwardUp:    floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:  floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureCachedBlock(builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0, false))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 3, 0.2, 0),
	}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.AttentionQ, weights.AttentionKVAMQA, weights.AttentionKVB,
		weights.AttentionOutput, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 23, 0.03, 1)
	feeds[weights.AttentionKVANorm] = patternedValue(weights.AttentionKVANorm.Shape, 29, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 31, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorMiniCPM3MLABlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "minicpm3", EmbeddingLength: 8, FeedForwardLength: 12,

		ResidualScale: 0.7, RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 6, ValueLength: 4,
		QLoRARank: 3, KVLoRARank: 3, RopeDimensionCount: 2, RopeFrequencyBase: 10000,
		RopeAttentionFactor: 1}}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:    floatInput(builder, "attn_norm", 8),
		AttentionQ:       floatInput(builder, "q_a", 8, 3),
		AttentionQNorm:   floatInput(builder, "q_a_norm", 3),
		AttentionQB:      floatInput(builder, "q_b", 3, 12),
		AttentionKVAMQA:  floatInput(builder, "kv_a", 8, 5),
		AttentionKVANorm: floatInput(builder, "kv_a_norm", 3),
		AttentionKVB:     floatInput(builder, "kv_b", 3, 16),
		AttentionOutput:  floatInput(builder, "attn_out", 8, 8),
		RopeFactors:      floatInput(builder, "rope", 1),
		FeedForwardNorm:  floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:  floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:    floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:  floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureCachedBlock(builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0, false))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.AttentionQ, weights.AttentionQB, weights.AttentionKVAMQA, weights.AttentionKVB,
		weights.AttentionOutput, weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feedPatterns(feeds, 31, 0.03, 1, weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKVANorm, weights.FeedForwardNorm)
	feeds[weights.RopeFactors] = patternedValue(weights.RopeFactors.Shape, 47, 0.05, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorCohere2MoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "cohere2moe", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000, RopeFrequencySWA: 20000,
		SlidingWindow: 128,
		SlidingLayers: []bool{false, true}}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1,
		ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertGatingFunc: 2, ExpertWeightsNorm: true, ExpertWeightsScale: 1.25,
		SharedExpertCount: 1, SharedExpertFF: 6},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:            floatInput(builder, "attn_norm", 8),
		AttentionQKV:             floatInput(builder, "attn_qkv", 8, 16),
		AttentionOutput:          floatInput(builder, "attn_output", 8, 8),
		FeedForwardRouter:        floatInput(builder, "router", 8, 4),
		FeedForwardGateUpExperts: floatInput(builder, "gate_up_exps", 8, 12, 4),
		FeedForwardDownExperts:   floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardSharedGate:    floatInput(builder, "shared_gate", 8, 6),
		FeedForwardSharedUp:      floatInput(builder, "shared_up", 8, 6),
		FeedForwardSharedDown:    floatInput(builder, "shared_down", 6, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                 patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm: patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
	}
	feedPatterns(feeds, 11, 0.07, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorHYV3MoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "hy_v3", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertGatingFunc: 1, ExpertWeightsNorm: true, ExpertWeightsScale: 1.25,
		SharedExpertFF: 6},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:            floatInput(builder, "attn_norm", 8),
		AttentionQKV:             floatInput(builder, "attn_qkv", 8, 16),
		AttentionQNorm:           floatInput(builder, "attn_q_norm", 4),
		AttentionKNorm:           floatInput(builder, "attn_k_norm", 4),
		AttentionOutput:          floatInput(builder, "attn_output", 8, 8),
		FeedForwardNorm:          floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:        floatInput(builder, "router", 8, 4),
		FeedForwardGateUpExperts: floatInput(builder, "gate_up_exps", 8, 12, 4),
		FeedForwardDownExperts:   floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:    floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:    floatInput(builder, "shared_gate", 8, 6),
		FeedForwardSharedUp:      floatInput(builder, "shared_up", 8, 6),
		FeedForwardSharedDown:    floatInput(builder, "shared_down", 6, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                         patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm:         patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.AttentionQNorm:        patternedValue(weights.AttentionQNorm.Shape, 7, 0.02, 1),
		weights.AttentionKNorm:        patternedValue(weights.AttentionKNorm.Shape, 9, 0.02, 1),
		weights.FeedForwardNorm:       patternedValue(weights.FeedForwardNorm.Shape, 11, 0.03, 1),
		weights.FeedForwardExpertBias: {Shape: weights.FeedForwardExpertBias.Shape, Data: []float32{0.1, -0.2, 0.3, -0.1}},
	}
	feedPatterns(feeds, 13, 0.07, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorDeepSeek2OCRMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "deepseek2-ocr", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertGatingFunc: 1, ExpertWeightsScale: 1, SharedExpertFF: 12},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:            floatInput(builder, "attn_norm", 8),
		AttentionQ:               floatInput(builder, "attn_q", 8, 8),
		AttentionK:               floatInput(builder, "attn_k", 8, 8),
		AttentionV:               floatInput(builder, "attn_v", 8, 8),
		AttentionOutput:          floatInput(builder, "attn_output", 8, 8),
		FeedForwardNorm:          floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:        floatInput(builder, "router", 8, 4),
		FeedForwardGateUpExperts: floatInput(builder, "gate_up_exps", 8, 12, 4),
		FeedForwardDownExperts:   floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:    floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:    floatInput(builder, "shared_gate", 8, 12),
		FeedForwardSharedUp:      floatInput(builder, "shared_up", 8, 12),
		FeedForwardSharedDown:    floatInput(builder, "shared_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                         patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm:         patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.FeedForwardNorm:       patternedValue(weights.FeedForwardNorm.Shape, 7, 0.03, 1),
		weights.FeedForwardExpertBias: {Shape: weights.FeedForwardExpertBias.Shape, Data: []float32{0.1, -0.2, 0.3, -0.1}},
	}
	feedPatterns(feeds, 11, 0.07, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorErnie45MoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "ernie4_5-moe", BlockCount: 4, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true,
		LeadingDenseBlocks: 1, MoELayerStep: 2, SharedExpertFF: 5},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "attn_qkv", 8, 16),
		AttentionOutput:        floatInput(builder, "attn_output", 8, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 5),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 5),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 5, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                 patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm: patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.FeedForwardNorm: patternedValue(
			weights.FeedForwardNorm.Shape, 7, 0.03, 1,
		),
		weights.FeedForwardExpertBias: patternedValue(
			weights.FeedForwardExpertBias.Shape, 2, 0.1, 0,
		),
	}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorPLaMo3BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "plamo3", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		KeyLength: 2, ValueLength: 2, RopeDimensionCount: 2,
		RopeFrequencyBase: 10000, RopeFrequencySWA: 20000,
		SlidingWindow: 128, SlidingPattern: 2,
		LayerHeadCounts: []uint32{2, 4}, LayerKVHeadCounts: []uint32{1, 2}}, MoESpec: model.MoESpec{LayerFeedForward: []uint32{12, 16}},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQKV:        floatInput(builder, "attn_qkv", 8, 8),
		AttentionQNorm:      floatInput(builder, "attn_q_norm", 2),
		AttentionKNorm:      floatInput(builder, "attn_k_norm", 2),
		AttentionOutput:     floatInput(builder, "attn_output", 4, 8),
		AttentionPostNorm:   floatInput(builder, "attn_post_norm", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 24),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardPostNorm: floatInput(builder, "ffn_post_norm", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 3, 0.2, 0),
	}
	for index, node := range []*tensor.Tensor{
		weights.AttentionNorm, weights.AttentionQKV, weights.AttentionQNorm,
		weights.AttentionKNorm, weights.AttentionOutput, weights.AttentionPostNorm,
		weights.FeedForwardNorm, weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardPostNorm,
	} {
		offset := float32(0)
		if node.Shape.Rank == 1 {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+5, 0.05, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 6e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorPaddleOCRBlockMatchesReference(t *testing.T) {
	testExecutorMRoPETextDecoderBlockMatchesReference(t, "paddleocr")
}

func TestExecutorQwen2VLBlockMatchesReference(t *testing.T) {
	testExecutorMRoPETextDecoderBlockMatchesReference(t, "qwen2vl")
}

func TestExecutorQwen3VLBlockMatchesReference(t *testing.T) {
	testExecutorMRoPETextDecoderBlockMatchesReference(t, "qwen3vl")
}

func TestExecutorQwen3VLMoEBlockMatchesReference(t *testing.T) {
	testExecutorMRoPETextDecoderBlockMatchesReference(t, "qwen3vlmoe")
}

func testExecutorMRoPETextDecoderBlockMatchesReference(t *testing.T, architecture string) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: architecture, EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeSections: [4]int32{1, 1, 0, 0},
		RopeFrequencyBase: 10000, RopeScalingType: "linear", RopeScalingFactor: 4},
	}
	if architecture == "qwen3vlmoe" {
		spec.FeedForwardLength = 24
		spec.ExpertCount = 4
		spec.ExpertUsedCount = 2
		spec.ExpertFeedForward = 12
		spec.ExpertWeightsScale = 1.25
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQKV:        floatInput(builder, "attn_qkv", 8, 16),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		AttentionOutputBias: floatInput(builder, "attn_output_bias", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
	}
	if architecture == "qwen3vl" || architecture == "qwen3vlmoe" {
		weights.AttentionQNorm = floatInput(builder, "attn_q_norm", 4)
		weights.AttentionKNorm = floatInput(builder, "attn_k_norm", 4)
	}
	if architecture == "qwen3vlmoe" {
		weights.AttentionOutputBias = nil
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown = nil, nil, nil
		weights.FeedForwardRouter = floatInput(builder, "ffn_router", 8, 4)
		weights.FeedForwardGateExperts = floatInput(builder, "ffn_gate_exps", 8, 12, 4)
		weights.FeedForwardUpExperts = floatInput(builder, "ffn_up_exps", 8, 12, 4)
		weights.FeedForwardDownExperts = floatInput(builder, "ffn_down_exps", 12, 8, 4)
	}
	positions := [4][]uint32{{10, 11}, {20, 21}, {30, 31}, {40, 41}}
	result := testcheck.Must(buildFixtureDenseBlockCachedWithMultiPositions(
		builder, input, spec, weights, positions, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedNodes := []*tensor.Tensor{
		weights.AttentionNorm, weights.AttentionQKV, weights.AttentionOutput,
		weights.AttentionOutputBias, weights.FeedForwardNorm, weights.FeedForwardGate,
		weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	}
	for index, node := range feedNodes {
		if node == nil {
			continue
		}
		offset := float32(0)
		if node.Shape.Rank == 1 && node != weights.AttentionOutputBias {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+5, 0.05, offset)
	}
	if weights.AttentionQNorm != nil {
		feeds[weights.AttentionQNorm] = patternedValue(weights.AttentionQNorm.Shape, 31, 0.03, 1)
		feeds[weights.AttentionKNorm] = patternedValue(weights.AttentionKNorm.Shape, 37, 0.03, 1)
	}
	output := result.Output
	if architecture == "qwen3vl" || architecture == "qwen3vlmoe" {
		deepstack := builder.Input("deepstack_output", dtype.F32, result.Output.Shape)
		feeds[deepstack] = patternedValue(deepstack.Shape, 43, 0.04, 0)
		output = builder.Add(output, deepstack)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: output, tolerance: 6e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorLFM2ShortConvolutionBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "lfm2", EmbeddingLength: 4, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 1, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}, RecurrentSpec: model.RecurrentSpec{ShortConvCacheLength: 3},
	}
	input := floatInput(builder, "input", 4, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "operator_norm", 4),
		ShortConvInput:  floatInput(builder, "conv_in", 4, 12),
		ShortConvKernel: floatInput(builder, "conv_kernel", 3, 4),
		ShortConvOutput: floatInput(builder, "conv_out", 4, 4),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 4),
		FeedForwardGate: floatInput(builder, "ffn_gate", 4, 6),
		FeedForwardUp:   floatInput(builder, "ffn_up", 4, 6),
		FeedForwardDown: floatInput(builder, "ffn_down", 6, 4),
	}
	state := floatInput(builder, "conv_state", 2, 4)
	reserved := floatInput(builder, "reserved", 1)
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, []uint32{0, 1}, state, reserved, 0, true,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:    patternedValue(input.Shape, 3, 0.2, 0),
		state:    patternedValue(state.Shape, 5, 0.1, 0),
		reserved: patternedValue(reserved.Shape, 7, 0.1, 0),
	}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.ShortConvInput, weights.ShortConvKernel, weights.ShortConvOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 21, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 23, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 1e-6},
		graphOutputCheck{output: result.Value, tolerance: 0},
	)
}

func TestExecutorLFM2CenteredShortConvolutionBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "lfm2", EmbeddingLength: 4, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 1, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		NonCausalAttention: true}, RecurrentSpec: model.RecurrentSpec{ShortConvCacheLength: 3},
	}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "operator_norm", 4),
		ShortConvInput:  floatInput(builder, "conv_in", 4, 12),
		ShortConvKernel: floatInput(builder, "conv_kernel", 3, 4),
		ShortConvOutput: floatInput(builder, "conv_out", 4, 4),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 4),
		FeedForwardGate: floatInput(builder, "ffn_gate", 4, 6),
		FeedForwardUp:   floatInput(builder, "ffn_up", 4, 6),
		FeedForwardDown: floatInput(builder, "ffn_down", 6, 4),
	}
	state := floatInput(builder, "conv_state", 2, 4)
	reserved := floatInput(builder, "reserved", 1)
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, []uint32{0, 1, 2}, state, reserved, 0, true,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:    patternedValue(input.Shape, 3, 0.2, 0),
		state:    patternedValue(state.Shape, 5, 0.1, 0),
		reserved: patternedValue(reserved.Shape, 7, 0.1, 0),
	}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.ShortConvInput, weights.ShortConvKernel, weights.ShortConvOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 21, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 23, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 1e-6},
		graphOutputCheck{output: result.Value, tolerance: 0},
	)
}

func TestExecutorLFM2MoEShortConvolutionBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "lfm2moe", BlockCount: 3,
		EmbeddingLength: 4, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 1, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1,

		ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1.25, ExpertGatingFunc: 2}, RecurrentSpec: model.RecurrentSpec{ShortConvCacheLength: 3},
	}
	input := floatInput(builder, "input", 4, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "operator_norm", 4),
		ShortConvInput:         floatInput(builder, "conv_in", 4, 12),
		ShortConvKernel:        floatInput(builder, "conv_kernel", 3, 4),
		ShortConvOutput:        floatInput(builder, "conv_out", 4, 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 4),
		FeedForwardRouter:      floatInput(builder, "router", 4, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 4, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 4, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 4, 4),
		FeedForwardExpertBias:  floatInput(builder, "correction", 4),
	}
	state := floatInput(builder, "conv_state", 2, 4)
	reserved := floatInput(builder, "reserved", 1)
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, []uint32{0, 1}, state, reserved, 2, true,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:    patternedValue(input.Shape, 3, 0.2, 0),
		state:    patternedValue(state.Shape, 5, 0.1, 0),
		reserved: patternedValue(reserved.Shape, 7, 0.1, 0),
	}
	feedPatterns(feeds, 11, 0.08, 0,
		weights.ShortConvInput, weights.ShortConvKernel, weights.ShortConvOutput,
		weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 21, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 23, 0.03, 1)
	feeds[weights.FeedForwardExpertBias] = patternedValue(weights.FeedForwardExpertBias.Shape, 29, 0.02, 0)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 1e-6},
		graphOutputCheck{output: result.Value, tolerance: 0},
	)
}

func TestExecutorSoftcappedWindowAttentionMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 4, 2, 2)
	key := floatInput(builder, "key", 4, 1, 5)
	value := floatInput(builder, "value", 4, 1, 5)
	output := builder.AttentionWithOptions(
		query, key, value, tensor.AttentionOptions{Scale: 0.5, Softcap: 1.75, Causal: true, QueryStart: 3, Window: 3})

	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(query.Shape, 13, 0.8, 0),
		key:   patternedValue(key.Shape, 17, 0.7, 0),
		value: patternedValue(value.Shape, 19, 0.2, 0),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
}

func TestExecutorSymmetricWindowAttentionMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 4, 2, 7)
	key := floatInput(builder, "key", 4, 1, 7)
	value := floatInput(builder, "value", 3, 1, 7)
	sinks := floatInput(builder, "sinks", 2)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.5, SymmetricWindow: true, Window: 4})
	withSinks := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Sinks: sinks, Scale: 0.5, SymmetricWindow: true, Window: 4})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(query.Shape, 13, 0.8, 0),
		key:   patternedValue(key.Shape, 17, 0.7, 0),
		value: patternedValue(value.Shape, 19, 0.2, 0),
		sinks: {Shape: sinks.Shape, Data: []float32{-0.3, 0.4}},
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: output, tolerance: 3e-5},
		graphOutputCheck{output: withSinks, tolerance: 3e-5},
	)
}

func TestExecutorChunkedWindowAttentionMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 4, 2, 4)
	key := floatInput(builder, "key", 4, 1, 10)
	value := floatInput(builder, "value", 3, 1, 10)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.5, Causal: true, ChunkedWindow: true, QueryStart: 6, Window: 4})
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(query.Shape, 13, 0.8, 0),
		key:   patternedValue(key.Shape, 17, 0.7, 0),
		value: patternedValue(value.Shape, 19, 0.2, 0),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
}

func TestExecutorT5RelativeBiasAttentionMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 3, 2, 4)
	key := floatInput(builder, "key", 3, 2, 4)
	value := floatInput(builder, "value", 3, 2, 4)
	bias := floatInput(builder, "bias", 2, 32)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Bias: bias, Scale: 1, RelativeBidirectional: true})
	causal := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Bias: bias, Scale: 1, Causal: true, QueryStart: 0})
	relu := builder.ReLU(value)
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(query.Shape, 3, 0.08, 0),
		key:   patternedValue(key.Shape, 5, 0.07, 0),
		value: patternedValue(value.Shape, 7, 0.1, 0),
		bias:  patternedValue(bias.Shape, 11, 0.04, -0.2),
	}
	outputs := []*tensor.Tensor{output, causal, relu}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 3e-5)...)
}

func TestExecutorT5DecoderBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "t5", EmbeddingLength: 4, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 2, ValueLength: 2}, EncoderSpec: model.EncoderSpec{RelativeBuckets: 4},
	}
	input := floatInput(builder, "input", 4, 2)
	encoder := floatInput(builder, "encoder", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:         floatInput(builder, "attn_norm", 4),
		AttentionQ:            floatInput(builder, "attn_q", 4, 4),
		AttentionK:            floatInput(builder, "attn_k", 4, 4),
		AttentionV:            floatInput(builder, "attn_v", 4, 4),
		AttentionOutput:       floatInput(builder, "attn_o", 4, 4),
		AttentionRelativeBias: floatInput(builder, "attn_rel_b", 2, 4),
		CrossAttentionNorm:    floatInput(builder, "cross_norm", 4),
		CrossAttentionQ:       floatInput(builder, "cross_q", 4, 4),
		CrossAttentionK:       floatInput(builder, "cross_k", 4, 4),
		CrossAttentionV:       floatInput(builder, "cross_v", 4, 4),
		CrossAttentionOutput:  floatInput(builder, "cross_o", 4, 4),
		FeedForwardNorm:       floatInput(builder, "ffn_norm", 4),
		FeedForwardUp:         floatInput(builder, "ffn_up", 4, 6),
		FeedForwardDown:       floatInput(builder, "ffn_down", 6, 4),
	}
	spec.BlockCount, spec.EncoderSpec.DecoderBlockCount = 1, 1
	plan := testcheck.Must(compileFixtureModelPlan(spec, model.Weights{}))(t)
	program := testcheck.Must(plan.DecoderProgram(0))(t)
	result := testcheck.Must(program.Build(model.CachedBlockContext{
		Builder: builder, Input: input, Encoder: encoder,
	}, weights))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                         patternedValue(input.Shape, 3, 0.1, -0.2),
		encoder:                       patternedValue(encoder.Shape, 5, 0.08, -0.1),
		weights.AttentionNorm:         patternedValue(weights.AttentionNorm.Shape, 7, 0.03, 0.9),
		weights.AttentionQ:            patternedValue(weights.AttentionQ.Shape, 11, 0.04, -0.2),
		weights.AttentionK:            patternedValue(weights.AttentionK.Shape, 13, 0.04, -0.2),
		weights.AttentionV:            patternedValue(weights.AttentionV.Shape, 17, 0.04, -0.2),
		weights.AttentionOutput:       patternedValue(weights.AttentionOutput.Shape, 19, 0.04, -0.2),
		weights.AttentionRelativeBias: patternedValue(weights.AttentionRelativeBias.Shape, 23, 0.03, -0.1),
		weights.CrossAttentionNorm:    patternedValue(weights.CrossAttentionNorm.Shape, 29, 0.03, 0.9),
		weights.CrossAttentionQ:       patternedValue(weights.CrossAttentionQ.Shape, 31, 0.04, -0.2),
		weights.CrossAttentionK:       patternedValue(weights.CrossAttentionK.Shape, 37, 0.04, -0.2),
		weights.CrossAttentionV:       patternedValue(weights.CrossAttentionV.Shape, 41, 0.04, -0.2),
		weights.CrossAttentionOutput:  patternedValue(weights.CrossAttentionOutput.Shape, 43, 0.04, -0.2),
		weights.FeedForwardNorm:       patternedValue(weights.FeedForwardNorm.Shape, 47, 0.03, 0.9),
		weights.FeedForwardUp:         patternedValue(weights.FeedForwardUp.Shape, 53, 0.04, -0.2),
		weights.FeedForwardDown:       patternedValue(weights.FeedForwardDown.Shape, 59, 0.04, -0.2),
	}
	outputs := []*tensor.Tensor{
		result.Output, result.Key, result.Value,
		result.States[model.CacheStateCrossKey].Value,
		result.States[model.CacheStateCrossValue].Value,
	}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 8e-4)...)
}

func TestExecutorAudioConvolutionPrimitivesMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 4, 5)
	denseWeight := floatInput(builder, "dense_weight", 3, 4, 6)
	denseBias := floatInput(builder, "dense_bias", 1, 6)
	dense := builder.Conv1DSame(input, denseWeight, denseBias, false)
	depthWeight := floatInput(builder, "depth_weight", 3, 1, 4)
	depthBias := floatInput(builder, "depth_bias", 1, 4)
	depthwise := builder.Conv1DSame(input, depthWeight, depthBias, true)
	normWeight := floatInput(builder, "norm_weight", 1, 4)
	normBias := floatInput(builder, "norm_bias", 1, 4)
	normalized := builder.GroupNorm(input, normWeight, normBias, 2, 1e-5)
	feeds := map[*tensor.Tensor]reference.Value{
		input:       patternedValue(input.Shape, 3, 0.1, -0.4),
		denseWeight: patternedValue(denseWeight.Shape, 5, 0.04, -0.2),
		denseBias:   patternedValue(denseBias.Shape, 7, 0.03, -0.1),
		depthWeight: patternedValue(depthWeight.Shape, 11, 0.04, -0.2),
		depthBias:   patternedValue(depthBias.Shape, 13, 0.03, -0.1),
		normWeight:  patternedValue(normWeight.Shape, 17, 0.03, 0.9),
		normBias:    patternedValue(normBias.Shape, 19, 0.02, -0.05),
	}
	outputs := []*tensor.Tensor{dense, depthwise, normalized}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 3e-5)...)
}

func TestExecutorConv2DMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 3, 5, 4)
	denseWeight := floatInput(builder, "dense_weight", 3, 3, 3, 4)
	denseBias := floatInput(builder, "dense_bias", 4, 1, 1)
	dense := builder.Conv2D(input, denseWeight, denseBias, 2, 2, 1, 1, 0, 1, false)
	depthWeight := floatInput(builder, "depth_weight", 3, 3, 1, 3)
	depthwise := builder.Conv2D(input, depthWeight, nil, 1, 1, 1, 1, 1, 1, true)
	feeds := map[*tensor.Tensor]reference.Value{
		input:       patternedValue(input.Shape, 3, 0.1, -0.4),
		denseWeight: patternedValue(denseWeight.Shape, 5, 0.04, -0.2),
		denseBias:   patternedValue(denseBias.Shape, 7, 0.03, -0.1),
		depthWeight: patternedValue(depthWeight.Shape, 11, 0.04, -0.2),
	}
	outputs := []*tensor.Tensor{dense, depthwise}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 3e-5)...)
}

func TestExecutorSAMVisionOpsMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spatial := floatInput(builder, "spatial", 2, 3, 2)
	partitioned := builder.WindowPartition2D(spatial, 2)
	unpartitioned := builder.WindowUnpartition2D(partitioned, 3, 2)
	query := floatInput(builder, "query", 2, 2, 4, 2)
	key := floatInput(builder, "key", 2, 2, 4, 2)
	value := floatInput(builder, "value", 2, 2, 4, 2)
	relativeW := floatInput(builder, "relative_w", 2, 5)
	relativeH := floatInput(builder, "relative_h", 2, 5)
	attention := builder.SAMAttention(query, key, value, relativeW, relativeH, 0.7, 1, 2)
	feeds := map[*tensor.Tensor]reference.Value{
		spatial:   patternedValue(spatial.Shape, 7, 0.1, -0.3),
		query:     patternedValue(query.Shape, 11, 0.04, -0.2),
		key:       patternedValue(key.Shape, 13, 0.03, -0.15),
		value:     patternedValue(value.Shape, 9, 0.05, -0.2),
		relativeW: patternedValue(relativeW.Shape, 7, 0.02, -0.06),
		relativeH: patternedValue(relativeH.Shape, 5, 0.03, -0.06),
	}
	outputs := []*tensor.Tensor{partitioned, unpartitioned, attention}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 3e-5)...)
}
