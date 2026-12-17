package latentimage

import (
	"math"
	"testing"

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
}
