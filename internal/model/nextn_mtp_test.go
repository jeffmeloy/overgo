package model

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestBuildGLM4NextNMTPPipeline(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "glm4", BlockCount: 1,
		NextNPredictLayers: 1, EmbeddingLength: 8, FeedForwardLength: 12,
		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2,
		HeadCountKV: 1, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000}}
	token := floatInput(builder, "token", 8, 2)
	hidden := builder.Input("hidden", dtype.F32, token.Shape)
	norm := floatInput(builder, "norm", 8)
	projection := floatInput(builder, "projection", 16, 8)
	draft := fixtureDraftProgram(t, spec, Weights{}, 0)
	current := testcheck.Must(draft.BuildDraftInput(builder, token, hidden, norm, norm, projection))(t)
	weights := denseBlockInputs(builder, spec)
	weights.AttentionQ = nil
	weights.AttentionK = nil
	weights.AttentionV = nil
	weights.AttentionQKV = floatInput(builder, "qkv", 8, 16)
	weights.AttentionPostNorm = floatInput(builder, "attn_post", 8)
	weights.FeedForwardPostNorm = floatInput(builder, "ffn_post", 8)
	weights.FeedForwardGate = nil
	weights.FeedForwardUp = floatInput(builder, "gate_up", 8, 24)
	plan := draft.Layer()
	block := testcheck.Must(draft.Build(CachedBlockContext{
		Builder: builder, Input: current, Positions: []uint32{0, 1}, Layer: plan.Layer,
	}, weights))(t)
	head := floatInput(builder, "head", 8, 32)
	logits, nextHidden, err := draft.BuildDraftOutputs(builder, block.Output, norm, head)
	testcheck.NoError(t, err)
	if !logits.Shape.Equal(tensor.MustShape(32, 2)) || !nextHidden.Shape.Equal(token.Shape) ||
		!block.Key.Shape.Equal(tensor.MustShape(4, 1, 2)) {
		t.Fatalf("unexpected GLM4 NextN outputs: logits=%v hidden=%v key=%v", logits.Shape, nextHidden.Shape, block.Key.Shape)
	}
}

func TestBuildEXAONE4NextNMTPBlock(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "exaone4", BlockCount: 3,
		NextNPredictLayers: 1, EmbeddingLength: 8, FeedForwardLength: 12,
		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2,
		HeadCountKV: 1, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 1_000_000, SlidingWindow: 4096, SlidingPattern: 4,
		NoRopeLayerStep: 4}}
	input := floatInput(builder, "input", 8, 2)
	weights := denseBlockInputs(builder, spec)
	weights.AttentionNorm, weights.FeedForwardNorm = nil, nil
	weights.AttentionQ, weights.AttentionK, weights.AttentionV = nil, nil, nil
	weights.AttentionQKV = floatInput(builder, "qkv", 8, 16)
	weights.AttentionQKVBias = floatInput(builder, "qkv_bias", 16)
	weights.AttentionPostNorm = floatInput(builder, "attn_post", 8)
	weights.FeedForwardPostNorm = floatInput(builder, "ffn_post", 8)
	draft := fixtureDraftProgram(t, spec, Weights{}, 0)
	plan := draft.Layer()
	result := testcheck.Must(draft.Build(CachedBlockContext{
		Builder: builder, Input: input, Positions: []uint32{0, 1}, Layer: plan.Layer,
	}, weights))(t)
	if !result.Output.Shape.Equal(input.Shape) || !result.Key.Shape.Equal(tensor.MustShape(4, 1, 2)) {
		t.Fatalf("unexpected EXAONE 4 NextN block: %+v", result)
	}
}
