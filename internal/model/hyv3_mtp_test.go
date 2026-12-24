package model

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

func TestBuildHYV3MTPPipeline(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "hy_v3", BlockCount: 1, NextNPredictLayers: 1,
		EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000},
	}
	token := floatInput(builder, "token", 8, 1)
	hidden := floatInput(builder, "hidden", 8, 1)
	enorm := floatInput(builder, "enorm", 8)
	hnorm := floatInput(builder, "hnorm", 8)
	projection := floatInput(builder, "eh", 16, 8)
	draft := fixtureDraftProgram(t, spec, Weights{}, 0)
	current := testcheck.Must(draft.BuildDraftInput(builder, token, hidden, enorm, hnorm, projection))(t)
	weights := LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "q", 8, 8),
		AttentionK:      floatInput(builder, "k", 8, 4),
		AttentionV:      floatInput(builder, "v", 8, 4),
		AttentionOutput: floatInput(builder, "o", 8, 8),
		AttentionQNorm:  floatInput(builder, "q_norm", 4),
		AttentionKNorm:  floatInput(builder, "k_norm", 4),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "up", 8, 12),
		FeedForwardDown: floatInput(builder, "down", 12, 8),
	}
	plan := draft.Layer()
	block := testcheck.Must(draft.Build(CachedBlockContext{
		Builder: builder, Input: current, Positions: []uint32{4}, Layer: plan.Layer,
	}, weights))(t)
	outputNorm := floatInput(builder, "output_norm", 8)
	head := floatInput(builder, "head", 8, 13)
	logits, nextHidden, err := draft.BuildDraftOutputs(builder, block.Output, outputNorm, head)
	testcheck.NoError(t, err)
	if nextHidden == block.Output || !logits.Shape.Equal(tensor.MustShape(13, 1)) ||
		!nextHidden.Shape.Equal(tensor.MustShape(8, 1)) ||
		!block.Key.Shape.Equal(tensor.MustShape(4, 1, 1)) {
		t.Fatalf("unexpected HY-V3 MTP graph: logits=%v hidden=%v key=%v", logits.Shape, nextHidden.Shape, block.Key.Shape)
	}
}
