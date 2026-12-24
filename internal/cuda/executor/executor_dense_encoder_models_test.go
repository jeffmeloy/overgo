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

func TestExecutorDenseSmolLM3NoRoPEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "smollm3",
		BlockCount:        4,
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000,

		AttentionScale:  0.25,
		NoRopeLayerStep: 4},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "attn_q", 8, 8),
		AttentionK:      floatInput(builder, "attn_k", 8, 4),
		AttentionV:      floatInput(builder, "attn_v", 8, 4),
		AttentionOutput: floatInput(builder, "attn_output", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		3,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.FeedForwardNorm,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 3e-4})
}

func TestExecutorDenseMiniCPMBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "minicpm",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6,
		ResidualScale:  0.25}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQ:          floatInput(builder, "attn_q", 8, 8),
		AttentionK:          floatInput(builder, "attn_k", 8, 4),
		AttentionV:          floatInput(builder, "attn_v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		AttentionOutputBias: floatInput(builder, "attn_output_bias", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardGateBias: floatInput(builder, "ffn_gate_bias", 12),
		FeedForwardUpBias:   floatInput(builder, "ffn_up_bias", 12),
		FeedForwardDownBias: floatInput(builder, "ffn_down_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.FeedForwardNorm,
	)
	feedPatterns(feeds, 20, 0.02, -0.01,
		weights.AttentionOutputBias,
		weights.FeedForwardGateBias,
		weights.FeedForwardUpBias,
		weights.FeedForwardDownBias,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 3e-4})
}

func TestExecutorDenseGraniteNoRoPEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "granite",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6,

		ResidualScale: 0.5}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000,

		AttentionScale: 0.25,

		RopeDisabled: true},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "attn_q", 8, 8),
		AttentionK:      floatInput(builder, "attn_k", 8, 4),
		AttentionV:      floatInput(builder, "attn_v", 8, 4),
		AttentionOutput: floatInput(builder, "attn_output", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.FeedForwardNorm,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 3e-4})
}

func TestExecutorDenseMaincoderBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "maincoder",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "attn_q", 8, 8),
		AttentionK:      floatInput(builder, "attn_k", 8, 4),
		AttentionV:      floatInput(builder, "attn_v", 8, 4),
		AttentionOutput: floatInput(builder, "attn_output", 8, 8),
		AttentionQNorm:  floatInput(builder, "attn_q_norm", 4),
		AttentionKNorm:  floatInput(builder, "attn_k_norm", 4),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.AttentionQNorm,
		weights.AttentionKNorm,
		weights.FeedForwardNorm,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 3e-4})
}

func TestExecutorDenseMistral3BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mistral3",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQ:          floatInput(builder, "attn_q", 8, 8),
		AttentionK:          floatInput(builder, "attn_k", 8, 4),
		AttentionV:          floatInput(builder, "attn_v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		AttentionOutputBias: floatInput(builder, "attn_output_bias", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardGateBias: floatInput(builder, "ffn_gate_bias", 12),
		FeedForwardUpBias:   floatInput(builder, "ffn_up_bias", 12),
		FeedForwardDownBias: floatInput(builder, "ffn_down_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.FeedForwardNorm,
	)
	feedPatterns(feeds, 20, 0.02, -0.01,
		weights.AttentionOutputBias,
		weights.FeedForwardGateBias,
		weights.FeedForwardUpBias,
		weights.FeedForwardDownBias,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 3e-4})
}

func TestExecutorDenseOrionBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "orion",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionNormBias:   floatInput(builder, "attn_norm_bias", 8),
		AttentionQ:          floatInput(builder, "attn_q", 8, 8),
		AttentionK:          floatInput(builder, "attn_k", 8, 4),
		AttentionV:          floatInput(builder, "attn_v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardNormBias: floatInput(builder, "ffn_norm_bias", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.FeedForwardNorm,
	)
	feedPatterns(feeds, 20, 0.02, -0.01,
		weights.AttentionNormBias,
		weights.FeedForwardNormBias,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 5e-4})
}

func TestExecutorDenseStarCoder2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "starcoder2",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionNormBias:   floatInput(builder, "attn_norm_bias", 8),
		AttentionQ:          floatInput(builder, "attn_q", 8, 8),
		AttentionK:          floatInput(builder, "attn_k", 8, 4),
		AttentionV:          floatInput(builder, "attn_v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		AttentionOutputBias: floatInput(builder, "attn_output_bias", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardNormBias: floatInput(builder, "ffn_norm_bias", 8),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardUpBias:   floatInput(builder, "ffn_up_bias", 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardDownBias: floatInput(builder, "ffn_down_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionNorm,
		weights.FeedForwardNorm,
	)
	feedPatterns(feeds, 20, 0.02, -0.01,
		weights.AttentionNormBias,
		weights.AttentionOutputBias,
		weights.FeedForwardNormBias,
		weights.FeedForwardUpBias,
		weights.FeedForwardDownBias,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 5e-4})
}

func TestExecutorCachedAttentionMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 4, 2, 1)
	pastKey := floatInput(builder, "past_key", 4, 1, 3)
	newKey := floatInput(builder, "new_key", 4, 1, 1)
	pastValue := floatInput(builder, "past_value", 4, 1, 3)
	newValue := floatInput(builder, "new_value", 4, 1, 1)
	key := builder.Concat(pastKey, newKey, 2)
	value := builder.Concat(pastValue, newValue, 2)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.5, Causal: true, QueryStart: 3})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query:     patternedValue(query.Shape, 1, 0.2, 0),
		pastKey:   patternedValue(pastKey.Shape, 2, 0.15, 0),
		newKey:    patternedValue(newKey.Shape, 3, 0.15, 0),
		pastValue: patternedValue(pastValue.Shape, 4, 0.2, 0),
		newValue:  patternedValue(newValue.Shape, 5, 0.2, 0),
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: key, tolerance: 0},
		graphOutputCheck{output: value, tolerance: 0},
		graphOutputCheck{output: output, tolerance: 3e-5},
	)
}

func TestExecutorBatchedCachedAttentionMatchesReference(t *testing.T) {
	const (
		width      = 4
		queryHeads = 2
		keyHeads   = 1
		pastTokens = 3
		newTokens  = 1
		sequences  = 2
	)
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", width, queryHeads, newTokens, sequences)
	pastKey := floatInput(builder, "past_key", width, keyHeads, pastTokens, sequences)
	newKey := floatInput(builder, "new_key", width, keyHeads, newTokens, sequences)
	pastValue := floatInput(builder, "past_value", width, keyHeads, pastTokens, sequences)
	newValue := floatInput(builder, "new_value", width, keyHeads, newTokens, sequences)
	key := builder.Concat(pastKey, newKey, 2)
	value := builder.Concat(pastValue, newValue, 2)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.5, Causal: true, QueryStart: pastTokens})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query:     patternedValue(query.Shape, 1, 0.2, 0),
		pastKey:   patternedValue(pastKey.Shape, 2, 0.15, 0),
		newKey:    patternedValue(newKey.Shape, 3, 0.15, 0),
		pastValue: patternedValue(pastValue.Shape, 4, 0.2, 0),
		newValue:  patternedValue(newValue.Shape, 5, 0.2, 0),
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: key, tolerance: 0},
		graphOutputCheck{output: value, tolerance: 0},
		graphOutputCheck{output: output, tolerance: 3e-5},
	)
}

// TestExecutorWindowedDecodeAttentionMatchesReference drives the
// single-query causal step of a sliding-window layer over a fixed-capacity
// cache: the token count is device-resident, so the decode kernel derives
// the window's first key from it, and a softcap rides the same launch.
func TestExecutorWindowedDecodeAttentionMatchesReference(t *testing.T) {
	const (
		width      = 4
		queryHeads = 2
		keyHeads   = 1
		capacity   = 8
		active     = 5
		window     = 3
	)
	for _, softcap := range []float32{0, 1.5} {
		builder := tensor.NewBuilder()
		builder.SetCacheAppendPlan(tensor.CacheAppendPlan{CapacityTokens: capacity, ActiveTokens: active})
		query := floatInput(builder, "query", width, queryHeads, 1)
		pastKey := floatInput(builder, "past_key", width, keyHeads, capacity)
		newKey := floatInput(builder, "new_key", width, keyHeads, 1)
		pastValue := floatInput(builder, "past_value", width, keyHeads, capacity)
		newValue := floatInput(builder, "new_value", width, keyHeads, 1)
		key := builder.AppendCache(pastKey, newKey, 2)
		value := builder.AppendCache(pastValue, newValue, 2)
		output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{
			Scale: 0.5, Softcap: softcap, Causal: true, QueryStart: active, Window: window,
		})
		testcheck.NoError(t, builder.Err())
		feeds := map[*tensor.Tensor]reference.Value{
			query:     patternedValue(query.Shape, 1, 0.2, 0),
			pastKey:   patternedValue(pastKey.Shape, 2, 0.15, 0),
			newKey:    patternedValue(newKey.Shape, 3, 0.15, 0),
			pastValue: patternedValue(pastValue.Shape, 4, 0.2, 0),
			newValue:  patternedValue(newValue.Shape, 5, 0.2, 0),
		}
		checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
	}
}

// TestExecutorDecodeAttentionPastTheTileMatchesReference: a decode
// step over a cache past the kernel's tile, with and without a window
// and a softcap, holds parity through the tiled online softmax; the
// capacity-sized shared buffer it replaces put every step past 12k
// keys on the batched GEMM path, which read the whole capacity.
func TestExecutorDecodeAttentionPastTheTileMatchesReference(t *testing.T) {
	const (
		width      = 4
		queryHeads = 2
		keyHeads   = 1
		capacity   = 20000
		active     = 16500
	)
	for _, window := range []uint32{0, 3, 10000} {
		for _, softcap := range []float32{0, 1.5} {
			builder := tensor.NewBuilder()
			builder.SetCacheAppendPlan(tensor.CacheAppendPlan{CapacityTokens: capacity, ActiveTokens: active})
			query := floatInput(builder, "query", width, queryHeads, 1)
			pastKey := floatInput(builder, "past_key", width, keyHeads, capacity)
			newKey := floatInput(builder, "new_key", width, keyHeads, 1)
			pastValue := floatInput(builder, "past_value", width, keyHeads, capacity)
			newValue := floatInput(builder, "new_value", width, keyHeads, 1)
			key := builder.AppendCache(pastKey, newKey, 2)
			value := builder.AppendCache(pastValue, newValue, 2)
			output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{
				Scale: 0.5, Softcap: softcap, Causal: true, QueryStart: active, Window: window,
			})
			testcheck.NoError(t, builder.Err())
			feeds := map[*tensor.Tensor]reference.Value{
				query:     patternedValue(query.Shape, 1, 0.2, 0),
				pastKey:   patternedValue(pastKey.Shape, 2, 0.15, 0),
				newKey:    patternedValue(newKey.Shape, 3, 0.15, 0),
				pastValue: patternedValue(pastValue.Shape, 4, 0.2, 0),
				newValue:  patternedValue(newValue.Shape, 5, 0.2, 0),
			}
			checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
		}
	}
}

func TestExecutorNonCausalAttentionMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 4, 2, 3)
	key := floatInput(builder, "key", 4, 1, 3)
	value := floatInput(builder, "value", 4, 1, 3)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Scale: 0.5, Causal: false})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(query.Shape, 31, 0.4, 0),
		key:   patternedValue(key.Shape, 37, 0.3, 0),
		value: patternedValue(value.Shape, 41, 0.2, 0),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
}

func TestExecutorWindowAttentionBlockMaskMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4, 2, 5)
	query := builder.Input("query", dtype.F32, shape)
	key := floatInput(builder, "key", 4, 1, 5)
	value := floatInput(builder, "value", 4, 1, 5)
	blocks := floatInput(builder, "blocks", 5)
	output := builder.AttentionWithOptions(
		query, key, value, tensor.AttentionOptions{BlockIDs: blocks, Scale: 0.5, Causal: true, QueryStart: 0, Window: 3})

	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query:  patternedValue(query.Shape, 131, 0.4, 0),
		key:    patternedValue(key.Shape, 137, 0.3, 0),
		value:  patternedValue(value.Shape, 139, 0.2, 0),
		blocks: {Shape: blocks.Shape, Data: []float32{-1, 0, 0, -1, -1}},
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
}

func TestExecutorAttentionSinksMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	query := floatInput(builder, "query", 4, 2, 2)
	key := floatInput(builder, "key", 4, 1, 3)
	value := floatInput(builder, "value", 4, 1, 3)
	sinks := floatInput(builder, "sinks", 2)
	output := builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{Sinks: sinks, Scale: 0.5, Causal: true, QueryStart: 1, Window: 2})
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		query: patternedValue(query.Shape, 53, 0.4, 0),
		key:   patternedValue(key.Shape, 59, 0.3, 0),
		value: patternedValue(value.Shape, 61, 0.2, 0),
		sinks: {Shape: sinks.Shape, Data: []float32{0.5, -0.75}},
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
}

func TestExecutorMiMo2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mimo2", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		LayerKVHeadCounts: []uint32{1, 1}, KeyLength: 4, ValueLength: 3,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeFrequencySWA: 20000,
		SlidingWindow: 128, SlidingLayers: []bool{false, true},
		AttentionValueScale: 0.5}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, ExpertWeightsScale: 1.25, ExpertWeightsNorm: true,
		ExpertGatingFunc: 2},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQKV:           floatInput(builder, "qkv", 8, 15),
		AttentionOutput:        floatInput(builder, "attn_out", 6, 8),
		AttentionSinks:         floatInput(builder, "sinks", 2),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                         patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm:         patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.AttentionSinks:        {Shape: weights.AttentionSinks.Shape, Data: []float32{0.5, -0.75}},
		weights.FeedForwardNorm:       patternedValue(weights.FeedForwardNorm.Shape, 7, 0.03, 1),
		weights.FeedForwardExpertBias: {Shape: weights.FeedForwardExpertBias.Shape, Data: []float32{0.1, -0.2, 0.3, -0.1}},
	}
	feedPatterns(feeds, 11, 0.07, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardRouter,
		weights.FeedForwardGateExperts, weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorStep35BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "step35", BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 4},
		LayerKVHeadCounts: []uint32{1, 2}, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeFrequencySWA: 20000,
		SlidingWindow: 128, SlidingLayers: []bool{false, true}}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, SharedExpertFF: 8, ExpertWeightsScale: 1.25,
		ExpertWeightsNorm: true, ExpertGatingFunc: 2,

		LayerSwiGLUClamp: []float32{0.05, 0}, LayerSharedSwiGLUClamp: []float32{0.05, 0}},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionK:             floatInput(builder, "k", 8, 4),
		AttentionV:             floatInput(builder, "v", 8, 4),
		AttentionOutput:        floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:         floatInput(builder, "q_norm", 4),
		AttentionKNorm:         floatInput(builder, "k_norm", 4),
		AttentionOutputGate:    floatInput(builder, "attn_gate", 8, 2),
		RopeFactors:            floatInput(builder, "rope_factors", 2),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "expert_bias", 4),
		FeedForwardSharedGate:  floatInput(builder, "shared_gate", 8, 8),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 8),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 8, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                         patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm:         patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.AttentionQNorm:        patternedValue(weights.AttentionQNorm.Shape, 7, 0.03, 1),
		weights.AttentionKNorm:        patternedValue(weights.AttentionKNorm.Shape, 11, 0.03, 1),
		weights.RopeFactors:           {Shape: weights.RopeFactors.Shape, Data: []float32{1.2, 1}},
		weights.FeedForwardNorm:       patternedValue(weights.FeedForwardNorm.Shape, 13, 0.03, 1),
		weights.FeedForwardExpertBias: {Shape: weights.FeedForwardExpertBias.Shape, Data: []float32{0.1, -0.2, 0.3, -0.1}},
	}
	feedPatterns(feeds, 17, 0.07, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.AttentionOutputGate, weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorEuroBERTBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "eurobert", EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000, NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQKV:    floatInput(builder, "qkv", 8, 16),
		AttentionOutput: floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 16),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 16),
		FeedForwardDown: floatInput(builder, "ffn_down", 16, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                   patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm:   patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.FeedForwardNorm: patternedValue(weights.FeedForwardNorm.Shape, 7, 0.03, 1),
	}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardGate,
		weights.FeedForwardUp, weights.FeedForwardDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorBERTBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "bert", EmbeddingLength: 8, FeedForwardLength: 16,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		NonCausalAttention: true, RopeDisabled: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionQKV:            floatInput(builder, "qkv", 8, 24),
		AttentionQKVBias:        floatInput(builder, "qkv_bias", 24),
		AttentionOutput:         floatInput(builder, "attn_out", 8, 8),
		AttentionOutputBias:     floatInput(builder, "attn_out_bias", 8),
		AttentionPostNorm:       floatInput(builder, "attn_post_norm", 8),
		AttentionPostNormBias:   floatInput(builder, "attn_post_norm_bias", 8),
		FeedForwardUp:           floatInput(builder, "ffn_up", 8, 16),
		FeedForwardUpBias:       floatInput(builder, "ffn_up_bias", 16),
		FeedForwardDown:         floatInput(builder, "ffn_down", 16, 8),
		FeedForwardDownBias:     floatInput(builder, "ffn_down_bias", 8),
		FeedForwardPostNorm:     floatInput(builder, "ffn_post_norm", 8),
		FeedForwardPostNormBias: floatInput(builder, "ffn_post_norm_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	for index, node := range []*tensor.Tensor{
		weights.AttentionQKV, weights.AttentionQKVBias, weights.AttentionOutput,
		weights.AttentionOutputBias, weights.AttentionPostNorm, weights.AttentionPostNormBias,
		weights.FeedForwardUp, weights.FeedForwardUpBias, weights.FeedForwardDown,
		weights.FeedForwardDownBias, weights.FeedForwardPostNorm, weights.FeedForwardPostNormBias,
	} {
		offset := float32(0)
		if node == weights.AttentionPostNorm || node == weights.FeedForwardPostNorm {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+11, 0.05, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 6e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorNeoBERTBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "neo-bert", EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000,
		NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQKV:    floatInput(builder, "qkv", 8, 24),
		AttentionOutput: floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 32),
		FeedForwardDown: floatInput(builder, "ffn_down", 16, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                   patternedValue(input.Shape, 3, 0.2, 0),
		weights.AttentionNorm:   patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 1),
		weights.FeedForwardNorm: patternedValue(weights.FeedForwardNorm.Shape, 7, 0.03, 1),
	}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQKV, weights.AttentionOutput,
		weights.FeedForwardUp, weights.FeedForwardDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 6e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorLlamaEmbedBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "llama-embed", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000, NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "q", 8, 8),
		AttentionK:      floatInput(builder, "k", 8, 4),
		AttentionV:      floatInput(builder, "v", 8, 4),
		AttentionOutput: floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.06, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 31, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 37, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorPanguEmbeddedBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "pangu-embedded", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeAttentionFactor: 1.2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQ:          floatInput(builder, "q", 8, 8),
		AttentionK:          floatInput(builder, "k", 8, 4),
		AttentionV:          floatInput(builder, "v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_out", 8, 8),
		AttentionOutputBias: floatInput(builder, "attn_out_bias", 8),
		RopeFactors:         floatInput(builder, "rope_factors", 2),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.AttentionOutputBias, weights.FeedForwardGate, weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 31, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 37, 0.03, 1)
	feeds[weights.RopeFactors] = patternedValue(weights.RopeFactors.Shape, 41, 0.04, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 7e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorModernBERTBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "modern-bert", BlockCount: 3, EmbeddingLength: 8,
		FeedForwardLength: 16,

		LayerNormEpsilon: 1e-5,
		HiddenActivation: "silu"}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000, RopeFrequencySWA: 50000,
		SlidingWindow: 4, SlidingPattern: 3,
		NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 5)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQKV:    floatInput(builder, "qkv", 8, 24),
		AttentionOutput: floatInput(builder, "attn_out", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 32),
		FeedForwardDown: floatInput(builder, "ffn_down", 16, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2, 3, 4}, nil, nil, 1,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0, weights.AttentionQKV, weights.AttentionOutput, weights.FeedForwardUp, weights.FeedForwardDown)
	feeds[weights.AttentionNorm] = patternedValue(weights.AttentionNorm.Shape, 31, 0.03, 1)
	feeds[weights.FeedForwardNorm] = patternedValue(weights.FeedForwardNorm.Shape, 37, 0.03, 1)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 9e-4},
		graphOutputCheck{output: result.Key, tolerance: 6e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorGemmaEmbeddingBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "gemma-embedding", BlockCount: 6, EmbeddingLength: 8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000, RopeFrequencySWA: 50000,
		SlidingWindow: 4, SlidingPattern: 6,
		NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 5)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQ:          floatInput(builder, "q", 8, 8),
		AttentionK:          floatInput(builder, "k", 8, 4),
		AttentionV:          floatInput(builder, "v", 8, 4),
		AttentionQBias:      floatInput(builder, "q_bias", 8),
		AttentionKBias:      floatInput(builder, "k_bias", 4),
		AttentionVBias:      floatInput(builder, "v_bias", 4),
		AttentionOutput:     floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:      floatInput(builder, "q_norm", 4),
		AttentionKNorm:      floatInput(builder, "k_norm", 4),
		AttentionPostNorm:   floatInput(builder, "attn_post_norm", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardPostNorm: floatInput(builder, "ffn_post_norm", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2, 3, 4}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV,
		weights.AttentionQBias, weights.AttentionKBias, weights.AttentionVBias,
		weights.AttentionOutput, weights.FeedForwardGate, weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 31, 0.03, 1,
		weights.AttentionNorm, weights.AttentionQNorm, weights.AttentionKNorm,
		weights.AttentionPostNorm, weights.FeedForwardNorm, weights.FeedForwardPostNorm,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 8e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorTalkieBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "talkie", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000},
	}
	input := floatInput(builder, "input", 8, 4)
	weights := model.LayerGraphWeights{
		AttentionQ:       floatInput(builder, "q", 8, 8),
		AttentionK:       floatInput(builder, "k", 8, 4),
		AttentionV:       floatInput(builder, "v", 8, 4),
		AttentionQBias:   floatInput(builder, "q_bias", 8),
		AttentionKBias:   floatInput(builder, "k_bias", 4),
		AttentionVBias:   floatInput(builder, "v_bias", 4),
		AttentionOutput:  floatInput(builder, "attn_out", 8, 8),
		AttentionQNorm:   floatInput(builder, "q_norm", 1, 2),
		FeedForwardGate:  floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:    floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:  floatInput(builder, "ffn_down", 12, 8),
		LayerOutputScale: floatInput(builder, "layer_scale", 1),
		EmbeddingSkip:    floatInput(builder, "embedding_skip", 8, 4),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2, 3}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                  patternedValue(input.Shape, 3, 0.2, 0),
		weights.EmbeddingSkip:  patternedValue(weights.EmbeddingSkip.Shape, 5, 0.18, 0),
		weights.AttentionQNorm: patternedValue(weights.AttentionQNorm.Shape, 7, 0.03, 1),
		weights.LayerOutputScale: {
			Shape: weights.LayerOutputScale.Shape, Data: []float32{0.125},
		},
	}
	feedPatterns(feeds, 11, 0.05, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV,
		weights.AttentionQBias, weights.AttentionKBias, weights.AttentionVBias,
		weights.AttentionOutput, weights.FeedForwardGate, weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 8e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorNomicBERTBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "nomic-bert", EmbeddingLength: 8, FeedForwardLength: 16,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000,
		NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionQKV:            floatInput(builder, "qkv", 8, 24),
		AttentionOutput:         floatInput(builder, "attn_out", 8, 8),
		AttentionPostNorm:       floatInput(builder, "attn_post_norm", 8),
		AttentionPostNormBias:   floatInput(builder, "attn_post_norm_bias", 8),
		FeedForwardGate:         floatInput(builder, "ffn_gate", 8, 16),
		FeedForwardUp:           floatInput(builder, "ffn_up", 8, 16),
		FeedForwardDown:         floatInput(builder, "ffn_down", 16, 8),
		FeedForwardPostNorm:     floatInput(builder, "ffn_post_norm", 8),
		FeedForwardPostNormBias: floatInput(builder, "ffn_post_norm_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	for index, node := range []*tensor.Tensor{
		weights.AttentionQKV, weights.AttentionOutput, weights.AttentionPostNorm,
		weights.AttentionPostNormBias, weights.FeedForwardGate, weights.FeedForwardUp,
		weights.FeedForwardDown, weights.FeedForwardPostNorm, weights.FeedForwardPostNormBias,
	} {
		offset := float32(0)
		if node == weights.AttentionPostNorm || node == weights.FeedForwardPostNorm {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+11, 0.05, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorJinaBERTV2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "jina-bert-v2", EmbeddingLength: 8, FeedForwardLength: 16,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		NonCausalAttention: true, RopeDisabled: true, MaxALiBiBias: 8},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionQKV:            floatInput(builder, "qkv", 8, 24),
		AttentionQNorm:          floatInput(builder, "q_norm", 8),
		AttentionQNormBias:      floatInput(builder, "q_norm_bias", 8),
		AttentionKNorm:          floatInput(builder, "k_norm", 8),
		AttentionKNormBias:      floatInput(builder, "k_norm_bias", 8),
		AttentionOutput:         floatInput(builder, "attn_out", 8, 8),
		AttentionPostNorm:       floatInput(builder, "attn_post_norm", 8),
		AttentionPostNormBias:   floatInput(builder, "attn_post_norm_bias", 8),
		AttentionNorm2:          floatInput(builder, "attn_norm_2", 8),
		AttentionNorm2Bias:      floatInput(builder, "attn_norm_2_bias", 8),
		FeedForwardUp:           floatInput(builder, "ffn_up", 8, 32),
		FeedForwardDown:         floatInput(builder, "ffn_down", 16, 8),
		FeedForwardPostNorm:     floatInput(builder, "ffn_post_norm", 8),
		FeedForwardPostNormBias: floatInput(builder, "ffn_post_norm_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	for index, node := range []*tensor.Tensor{
		weights.AttentionQKV, weights.AttentionQNorm, weights.AttentionQNormBias,
		weights.AttentionKNorm, weights.AttentionKNormBias, weights.AttentionOutput,
		weights.AttentionPostNorm, weights.AttentionPostNormBias, weights.AttentionNorm2,
		weights.AttentionNorm2Bias, weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardPostNorm, weights.FeedForwardPostNormBias,
	} {
		offset := float32(0)
		if node == weights.AttentionQNorm || node == weights.AttentionKNorm ||
			node == weights.AttentionPostNorm || node == weights.AttentionNorm2 ||
			node == weights.FeedForwardPostNorm {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+11, 0.04, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 8e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorJinaBERTV3BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "jina-bert-v3", EmbeddingLength: 8, FeedForwardLength: 16,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000,
		NonCausalAttention: true},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionQKV:            floatInput(builder, "qkv", 8, 24),
		AttentionOutput:         floatInput(builder, "attn_out", 8, 8),
		AttentionPostNorm:       floatInput(builder, "attn_post_norm", 8),
		AttentionPostNormBias:   floatInput(builder, "attn_post_norm_bias", 8),
		FeedForwardUp:           floatInput(builder, "ffn_up", 8, 16),
		FeedForwardDown:         floatInput(builder, "ffn_down", 16, 8),
		FeedForwardPostNorm:     floatInput(builder, "ffn_post_norm", 8),
		FeedForwardPostNormBias: floatInput(builder, "ffn_post_norm_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	for index, node := range []*tensor.Tensor{
		weights.AttentionQKV, weights.AttentionOutput, weights.AttentionPostNorm,
		weights.AttentionPostNormBias, weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardPostNorm, weights.FeedForwardPostNormBias,
	} {
		offset := float32(0)
		if node == weights.AttentionPostNorm || node == weights.FeedForwardPostNorm {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+11, 0.05, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorNomicBERTMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "nomic-bert-moe", EmbeddingLength: 8, FeedForwardLength: 16,

		LayerNormEpsilon: 1e-5, BlockCount: 2}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,

		RopeDimensionCount: 4, RopeFrequencyBase: 10000,
		NonCausalAttention: true}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 16, ExpertWeightsScale: 1,
		MoELayerStep: 2},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionQKV:            floatInput(builder, "qkv", 8, 24),
		AttentionOutput:         floatInput(builder, "attn_out", 8, 8),
		AttentionPostNorm:       floatInput(builder, "attn_post_norm", 8),
		AttentionPostNormBias:   floatInput(builder, "attn_post_norm_bias", 8),
		FeedForwardRouter:       floatInput(builder, "router", 8, 4),
		FeedForwardUpExperts:    floatInput(builder, "up_exps", 8, 16, 4),
		FeedForwardDownExperts:  floatInput(builder, "down_exps", 16, 8, 4),
		FeedForwardPostNorm:     floatInput(builder, "ffn_post_norm", 8),
		FeedForwardPostNormBias: floatInput(builder, "ffn_post_norm_bias", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1, 2}, nil, nil, 1))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 3, 0.2, 0)}
	for index, node := range []*tensor.Tensor{
		weights.AttentionQKV, weights.AttentionOutput, weights.AttentionPostNorm,
		weights.AttentionPostNormBias, weights.FeedForwardRouter, weights.FeedForwardUpExperts,
		weights.FeedForwardDownExperts, weights.FeedForwardPostNorm, weights.FeedForwardPostNormBias,
	} {
		offset := float32(0)
		if node == weights.AttentionPostNorm || node == weights.FeedForwardPostNorm {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, index+11, 0.04, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 9e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}
