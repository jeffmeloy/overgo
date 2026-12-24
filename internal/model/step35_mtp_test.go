package model

import (
	"math"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestBuildStep35MTPPipeline(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "step35", BlockCount: 1, NextNPredictLayers: 2,
		EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
		LayerHeadCounts: []uint32{2, 4, 2}, LayerKVHeadCounts: []uint32{1, 2, 1},
		KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4,
		RopeFrequencyBase: 10000,
		SlidingWindow:     32, SlidingLayers: []bool{false, true, false}},
	}
	token := floatInput(builder, "token", 8, 1)
	hidden := floatInput(builder, "hidden", 8, 1)
	enorm := floatInput(builder, "enorm", 8)
	hnorm := floatInput(builder, "hnorm", 8)
	projection := floatInput(builder, "eh", 16, 8)
	draft := fixtureDraftProgram(t, spec, Weights{}, 1)
	current := testcheck.Must(draft.BuildDraftInput(builder, token, hidden, enorm, hnorm, projection))(t)
	weights := LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "q", 8, 8),
		AttentionK:      floatInput(builder, "k", 8, 4),
		AttentionV:      floatInput(builder, "v", 8, 4),
		AttentionOutput: floatInput(builder, "o", 8, 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "up", 8, 12),
		FeedForwardDown: floatInput(builder, "down", 12, 8),
	}
	plan := draft.Layer()
	block := testcheck.Must(draft.Build(CachedBlockContext{
		Builder: builder, Input: current, Positions: []uint32{7}, Layer: plan.Layer,
	}, weights))(t)
	outputNorm := floatInput(builder, "output_norm", 8)
	head := floatInput(builder, "head", 8, 13)
	logits, nextHidden, err := draft.BuildDraftOutputs(builder, block.Output, outputNorm, head)
	testcheck.NoError(t, err)
	if nextHidden != block.Output {
		t.Fatal("Step3.5 MTP hidden state was normalized")
	}
	outputs := []*tensor.Tensor{logits, nextHidden, block.Key, block.Value}
	nodes := testcheck.Must(tensor.Topological(outputs...))(t)
	feeds := make(map[*tensor.Tensor]reference.Value)
	for _, node := range nodes {
		if node.Op != tensor.OpInput {
			continue
		}
		elements, elementErr := node.Shape.Elements()
		if elementErr != nil {
			t.Fatal(elementErr)
		}
		data := make([]float32, elements)
		for index := range data {
			data[index] = 0.05 + float32(index%11)*0.01
		}
		feeds[node] = reference.Value{Shape: node.Shape, Data: data}
	}
	results := testcheck.Must(reference.Execute(outputs, feeds))(t)
	if !results[logits].Shape.Equal(tensor.MustShape(13, 1)) ||
		!results[nextHidden].Shape.Equal(tensor.MustShape(8, 1)) ||
		!results[block.Key].Shape.Equal(tensor.MustShape(4, 1, 1)) {
		t.Fatalf("unexpected Step3.5 MTP shapes: %v %v %v", results[logits].Shape, results[nextHidden].Shape, results[block.Key].Shape)
	}
	for _, value := range results[logits].Data {
		if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
			t.Fatalf("non-finite Step3.5 MTP logit: %v", value)
		}
	}
}
