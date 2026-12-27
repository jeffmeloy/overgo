package representation

import (
	"slices"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestTapRowsReturnsOneLayer(t *testing.T) {
	// Only the second tap differs at token zero. Contiguous chunks
	// incorrectly attribute that change to the first tap.
	stack := reference.Value{Shape: tensor.MustShape(4, 3), Data: []float32{1, 2, 1, 9, 3, 4, 3, 4, 5, 6, 5, 6}}
	layers := []int32{7, 2}
	values := map[int32]reference.Value{}
	for i, want := range [][]float32{{1, 2, 3, 4, 5, 6}, {1, 9, 3, 4, 5, 6}} {
		values[layers[i]] = reference.Value{Shape: tensor.MustShape(2, 3), Data: want}
		rows := testcheck.Must(TapRows(stack, len(layers), i))(t)
		var got []float32
		for token, row := range rows {
			if token != len(got)/2 || len(row) != 2 || cap(row) != 2 {
				t.Fatalf("tap %d token %d returned %v with capacity %d", i, token, row, cap(row))
			}
			got = append(got, row...)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("tap %d returned %v, want %v", i, got, want)
		}
	}
	if got := testcheck.Must(StackTaps(layers, values, 2, 3))(t); got.Shape != stack.Shape || !slices.Equal(got.Data, stack.Data) {
		t.Fatalf("stack = %v, want %v", got, stack)
	}
	for _, arg := range [][2]int{{0, 0}, {3, 0}, {2, -1}, {2, 2}} {
		if _, err := TapRows(stack, arg[0], arg[1]); err == nil {
			t.Fatalf("accepted count and index %v", arg)
		}
	}
	stack.Data = stack.Data[:11]
	if _, err := TapRows(stack, 2, 0); err == nil {
		t.Fatal("accepted truncated stack")
	}
}
