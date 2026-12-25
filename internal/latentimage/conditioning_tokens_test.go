package latentimage

import (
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
