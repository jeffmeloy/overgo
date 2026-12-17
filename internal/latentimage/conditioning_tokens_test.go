package latentimage

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/testcheck"
)

// TestConditioningRowsRequireCompleteSequences checks the mask before a graph can read a token.
func TestConditioningRowsRequireCompleteSequences(t *testing.T) {
	t.Parallel()
	for _, bad := range []textInput{
		{}, {IDs: []int{1}}, {IDs: []int{1}, Mask: []bool{false}}, {IDs: []int{-1}, Mask: []bool{true}},
	} {
		if err := unpadded(bad); err == nil {
			t.Fatalf("accepted an incomplete sequence %+v", bad)
		}
	}
	testcheck.NoError(t, unpadded(textInput{IDs: []int{0}, Mask: []bool{true}}))
}

// TestRotaryConditioningRejectsChangedInputs checks identity, geometry and finite values before a draw.
func TestRotaryConditioningRejectsChangedInputs(t *testing.T) {
	t.Parallel()
	encoder := ConditioningEncoder{inputs: []textInput{{IDs: []int{1, 2}, Mask: []bool{true, true}, PromptRows: 2}}}
	encoder.model.catalog.Spec.EmbeddingLength = 2
	values := []float32{1, 2, 3, 4}
	ids := []int{1, 2}
	fresh := encoder.NextBatch()
	testcheck.NoError(t, encoder.CheckRows(0, ids, values))
	for _, err := range []error{
		encoder.CheckRows(-1, ids, values), encoder.CheckRows(1, ids, values),
		encoder.CheckRows(0, []int{2, 1}, values), encoder.CheckRows(0, ids, values[:3]),
		encoder.CheckRows(0, ids, []float32{1, 2, 3, float32(math.Inf(1))}),
	} {
		if err == nil {
			t.Fatal("accepted changed conditioning")
		}
	}
	encoder.inputs[0].Mask[1] = false
	if err := encoder.CheckRows(0, ids, values); err == nil {
		t.Fatal("accepted masked hidden rows")
	}

	// The fixture has no tokenizer. Even an unsuccessful first prompt
	// invalidates the former batch, and later prompts cannot reset it again.
	if _, _, _, err := fresh(""); err == nil || len(encoder.inputs) != 0 || encoder.CheckRows(0, ids, values) == nil {
		t.Fatal("the new panel retained the old inputs")
	}
	encoder.inputs = append(encoder.inputs, textInput{IDs: ids})
	if _, _, _, err := fresh("second"); err == nil || len(encoder.inputs) != 1 {
		t.Fatal("cleared the current panel twice")
	}
}

// TestRotaryProjectionBypassesPromptCache checks both branches using the native tokenizer.
func TestRotaryProjectionBypassesPromptCache(t *testing.T) {
	root, _ := compactGeneratorFixture(t)
	p := testcheck.Must(ResolveProfile(root))(t)
	c := testcheck.Must(loadModelConditioner(root, p.Prompt))(t)
	defer c.close()
	spec := testcheck.Must(ReadRotaryTransformer(root))(t)
	r := &rotaryGeneration{conditioner: c, transformer: spec, guidance: p.Rotary.Guidance, runtime: &graphruntime.ResidentSession{}}
	g := Generator{profile: p, rotary: r, request: Request{Prompt: "blue cube", Steps: p.Sampling.DefaultSteps, NumTrainTimesteps: p.Sampling.TrainTimesteps}}
	var rows []ProjectionRows
	for i, prompt := range []string{g.request.Prompt, ""} {
		text := testcheck.Must(renderTextInput(c.tokenizer, prompt, c.template))(t)
		row := ProjectionRows{IDs: text.IDs, Hidden: make([]float32, len(text.IDs)*spec.TextHidden)}
		row.Hidden[0] = float32(i + 1)
		rows = append(rows, row)
		r.conditioned.Kept = append(r.conditioned.Kept, prompt)
		r.conditioned.Store("", prompt, []float32{-float32(i + 1)})
	}
	for _, invalid := range [][]ProjectionRows{rows[:1], {rows[1], rows[0]}, {rows[0], {IDs: rows[1].IDs}}} {
		if _, err := g.prepareRotary(t.Context(), g.request, invalid); err == nil || g.prepared {
			t.Fatal("a stale branch reached the denoiser")
		}
	}
	testcheck.Must(g.prepareRotary(t.Context(), g.request, rows))(t)
	if !slices.Equal(r.positive, rows[0].Hidden) || !slices.Equal(r.negative, rows[1].Hidden) {
		t.Fatal("ordinary cache replaced a supplied branch")
	}
	g.prepared = false
	testcheck.Must(g.prepareRotary(t.Context(), g.request, nil))(t)
	if !slices.Equal(r.positive, []float32{-1}) || !slices.Equal(r.negative, []float32{-2}) {
		t.Fatal("experimental rows changed ordinary serving")
	}
}
