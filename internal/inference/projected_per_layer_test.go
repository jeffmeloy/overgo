package inference

import (
	"slices"
	"testing"

	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tokenizer"
)

func TestProjectedPerLayerTokenIdentity(t *testing.T) {
	rows := []uint32{2, 19, 20, 7}
	plan := projectedRequestPlan{overridePolicy: model.EmbeddingOverrideRawScaled,
		overrides: []modelapi.EmbeddingOverride{{TokenIndex: 1}, {TokenIndex: 2}}}
	r := fixtureRunner(model.Spec{
		CommonSpec:     model.CommonSpec{Architecture: "gemma4", ContextLength: 16, EmbeddingLength: 4},
		MultimodalSpec: model.MultimodalSpec{EmbeddingPerLayer: 2},
	}, model.Weights{})
	inputs := modelapi.ProjectedInputs{EmbeddingOverrides: plan.overrides}
	r.vocab = &tokenizer.Vocab{PAD: tokenizer.NullToken}
	if r.deviceProjectable(inputs, len(rows)) {
		t.Fatal("per-layer projection without a padding identity")
	}
	r.vocab.PAD = 3
	if !r.deviceProjectable(inputs, len(rows)) {
		t.Fatal("per-layer projection with declared padding was refused")
	}
	selected, err := plan.perLayerEmbeddingRows(rows, 3)
	if err != nil || !slices.Equal(selected, []uint32{2, 3, 3, 7}) {
		t.Fatalf("media identity=%v error=%v", selected, err)
	}
	if !slices.Equal(rows, []uint32{2, 19, 20, 7}) {
		t.Fatalf("caller prompt changed: %v", rows)
	}
	if _, err := plan.perLayerEmbeddingRows(rows, tokenizer.NullToken); err == nil {
		t.Fatal("missing padding declaration accepted")
	}
	plan.overrides = []modelapi.EmbeddingOverride{{TokenIndex: uint32(len(rows))}}
	if _, err := plan.perLayerEmbeddingRows(rows, 3); err == nil {
		t.Fatal("out-of-range media position accepted")
	}
	plan.overrides = nil
	selected, err = plan.perLayerEmbeddingRows(rows, tokenizer.NullToken)
	if err != nil || !slices.Equal(selected, rows) {
		t.Fatalf("text-only identities changed: %v %v", selected, err)
	}
	plan.overridePolicy = model.EmbeddingOverrideMappedBase
	plan.overrides = []modelapi.EmbeddingOverride{{TokenIndex: 1}}
	selected, err = plan.perLayerEmbeddingRows(rows, tokenizer.NullToken)
	if err != nil || !slices.Equal(selected, rows) {
		t.Fatalf("other override policy changed: %v %v", selected, err)
	}
}
