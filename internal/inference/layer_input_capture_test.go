package inference

import (
	"errors"
	"math"
	"slices"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestLayerInputCapturePreservesRequestedOrder(t *testing.T) {
	capture := testcheck.Must(newLayerInputCapture([]int32{2, 0}, 3))(t)
	capture.set(0, reference.Value{Shape: tensor.MustShape(2, 2), Data: []float32{1, 2, 3, 4}})
	capture.set(2, reference.Value{Shape: tensor.MustShape(2, 2), Data: []float32{5, 6, 7, 8}})
	result := testcheck.Must(capture.result(2, 2))(t)
	want := []float32{5, 6, 1, 2, 7, 8, 3, 4}
	if !result.Shape.Equal(tensor.MustShape(4, 2)) || !slices.Equal(result.Data, want) {
		t.Fatalf("captured layer inputs = %v/%v, want %v", result.Shape.Slice(), result.Data, want)
	}
}

func TestLayerInputCaptureRejectsMissingLayer(t *testing.T) {
	capture := testcheck.Must(newLayerInputCapture([]int32{1}, 2))(t)
	if _, err := capture.result(2, 1); err == nil {
		t.Fatal("accepted missing captured layer")
	}
	if _, err := newLayerInputCapture([]int32{2}, 2); err == nil {
		t.Fatal("accepted out-of-range capture layer")
	}
}

// TestLayerInterventionIsPrivate checks that failed or invalid edits
// cannot change an earlier activation or leave partial state behind.
func TestLayerInterventionIsPrivate(t *testing.T) {
	t.Parallel()
	original := []float32{1, 2, 3, 4}
	input := reference.Value{Shape: tensor.MustShape(2, 2), Data: original}
	refused := errors.New("refused edit")
	capture := layerInputCapture{edit: func(x []float32) error { x[0] = 3; return refused }}
	if err := capture.intervene(&input); !errors.Is(err, refused) || input.Data[0] != 1 {
		t.Fatal("failed edit changed the layer", err, input.Data)
	}
	capture.edit = func(x []float32) error { x[1] = float32(math.NaN()); return nil }
	if capture.intervene(&input) == nil || input.Data[1] != 2 {
		t.Fatal("accepted a nonfinite edit")
	}
	capture.edit = func(x []float32) error { x[2]++; return nil }
	testcheck.NoError(t, capture.intervene(&input))
	if capture.edit != nil || original[2] != 3 || !slices.Equal(input.Data, []float32{1, 2, 4, 4}) {
		t.Fatal("edit was shared or not consumed", input.Data)
	}
}
