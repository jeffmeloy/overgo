package model

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

func TestBuildCohere2MTPPipeline(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "cohere2moe", BlockCount: 2, NextNPredictLayers: 1,
		EmbeddingLength: 8,

		RMSNormEpsilon: 1e-5,

		VocabularySize: 32, LogitScale: 0.5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000, RopeFrequencySWA: 20000,
		SlidingWindow: 128,
		SlidingLayers: []bool{false, true}}, MoESpec: MoESpec{LeadingDenseBlocks: 1,
		ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertGatingFunc: expertGatingSigmoid, ExpertWeightsScale: 1, SharedExpertCount: 1, SharedExpertFF: 6},
	}
	input := floatInput(builder, "token", 8, 2)
	hidden := floatInput(builder, "hidden", 8, 2)
	norm := floatInput(builder, "norm", 8)
	projection := floatInput(builder, "projection", 16, 8)
	draft := fixtureDraftProgram(t, spec, Weights{OptionalCatalogDraft: &SingleDraftWeights{}}, 0)
	current := testcheck.Must(draft.BuildDraftInput(builder, input, hidden, norm, norm, projection))(t)
	weights := LayerGraphWeights{
		AttentionNorm:            norm,
		AttentionQ:               floatInput(builder, "q", 8, 8),
		AttentionK:               floatInput(builder, "k", 8, 4),
		AttentionV:               floatInput(builder, "v", 8, 4),
		AttentionOutput:          floatInput(builder, "o", 8, 8),
		FeedForwardRouter:        floatInput(builder, "router", 8, 4),
		FeedForwardGateUpExperts: floatInput(builder, "gate_up", 8, 12, 4),
		FeedForwardDownExperts:   floatInput(builder, "down", 6, 8, 4),
		FeedForwardSharedGate:    floatInput(builder, "sg", 8, 6),
		FeedForwardSharedUp:      floatInput(builder, "su", 8, 6),
		FeedForwardSharedDown:    floatInput(builder, "sd", 6, 8),
	}
	plan := draft.Layer()
	block := testcheck.Must(draft.Build(CachedBlockContext{
		Builder: builder, Input: current, Positions: []uint32{0, 1}, Layer: plan.Layer,
	}, weights))(t)
	head := floatInput(builder, "head", 8, 32)
	logits, nextHidden, err := draft.BuildDraftOutputs(builder, block.Output, norm, head)
	testcheck.NoError(t, err)
	nodes := testcheck.Must(tensor.Topological(logits))(t)
	var rope, half, scaled int
	var window uint32
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpRoPENormal:
			rope++
		case tensor.OpAttention:
			window = node.Attrs.(tensor.AttentionAttributes).Window
		case tensor.OpScale:
			value := node.Attrs.(tensor.ScaleAttributes).Value
			if value == 0.5 && node == logits {
				scaled++
			} else if value == 0.5 {
				half++
			}
		}
	}
	if logits.Shape.Dims[0] != 32 || !nextHidden.Shape.Equal(tensor.MustShape(8, 2)) ||
		rope != 2 || window != 0 || half != 1 || scaled != 1 {
		t.Fatalf("unexpected Cohere2-MoE MTP graph: logits=%v hidden=%v rope=%d window=%d half=%d scale=%d", logits.Shape, nextHidden.Shape, rope, window, half, scaled)
	}
}
