package latentvideo

import (
	"context"
	"errors"
	"image"
	"slices"
	"testing"

	"overgo/internal/graphruntime"
	"overgo/internal/latentimage"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestFL2VATextConnector(t *testing.T) {
	// Two output channels, one value per tap. The first projected row
	// would be nonzero, but the learned sink must replace it entirely.
	weights := map[string][]float32{
		"text_connector.sink_embedding": {7, -9},
		"text_connector.input_mean":     {1, 2, 3, 4, 5},
		"text_connector.input_std":      {1, 2, 4, 8, 16},
		"text_connector.proj.weight":    {1, 2, 3, 4, 5, 5, 4, 3, 2, 1},
		"text_connector.output_std":     {2, 3},
		"text_connector.output_mean":    {11, 13},
	}
	for _, rows := range []uint64{1, 3} {
		g := testcheck.Must(fl2vaConnector(rows, 1, 2))(t)
		testcheck.Must(graphruntime.CompileResidentProgram("FL2VA connector", g.dynamic, []*tensor.Tensor{g.output}))(t)
		feeds := map[*tensor.Tensor]reference.Value{}
		for _, w := range g.weights {
			feeds[w] = reference.Value{Shape: w.Shape, Data: weights[w.Name]}
		}
		for i, node := range g.dynamic {
			m := float32(i + 1)
			d := float32(int(1) << i)
			feeds[node] = reference.Value{Shape: node.Shape, Data: []float32{99, m + m*d, m - d}}
		}
		got := testcheck.Must(reference.Execute([]*tensor.Tensor{g.output}, feeds))(t)[g.output]
		want := []float32{7, -9, 121, 118, -19, -32}
		if got.Shape != tensor.MustShape(2, rows) || !slices.Equal(got.Data, want[:2*rows]) {
			t.Fatalf("got %v", got)
		}
	}
}

func TestFL2VATextGraphs(t *testing.T) {
	p := latentimage.H3QwenPrompt{IDs: []int32{1, 2}, Positions: [4][]uint32{{0, 1}, {0, 1}, {0, 1}, {0, 0}}}
	data := make([]float32, 2*2560)
	first := 0
	for i, end := range []int{13, 19, 25, 31, 36} {
		if fl2vaTapEnds[i] != end {
			t.Fatal(fl2vaTapEnds)
		}
		g := testcheck.Must(fl2vaTextTap(&p, first, end, data, [3][]float32{data, data, data}))(t)
		testcheck.Must(graphruntime.CompileResidentProgram("FL2VA tap", g.dynamic, []*tensor.Tensor{g.output}))(t)
		if g.output.Shape != tensor.MustShape(2560, 2) || (i == 0 && len(g.feeds) != 4) || (i != 0 && len(g.dynamic) != 1) {
			t.Fatalf("tap %d bindings or shape changed", end)
		}
		if (end == 36) != (g.output.Op == tensor.OpMultiply && g.output.Inputs[1].Name == fl2vaLanguage+"norm.weight") {
			t.Fatalf("tap %d final normalization", end)
		}
		var packed int
		for _, w := range g.weights {
			if w.Type == dtype.I8ConvRot {
				packed++
			}
		}
		if packed != 7*(end-first) {
			t.Fatalf("tap %d has %d packed projections", end, packed)
		}
		first = end
	}
	g := testcheck.Must(fl2vaConnector(2, fl2vaHidden, fl2vaConnected))(t)
	testcheck.Must(graphruntime.CompileResidentProgram("FL2VA connector", g.dynamic, []*tensor.Tensor{g.output}))(t)
	if g.output.Shape != tensor.MustShape(5120, 2) || g.weights.Node("text_connector.proj.weight").Shape != tensor.MustShape(12800, 5120) {
		t.Fatal(g.output.Shape)
	}
}

func TestFL2VATextInput(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, _, err := FL2VAText(ctx, "", "", "Hello", nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	for _, pics := range [][]image.Image{nil, {nil, nil, nil}} {
		if _, _, _, err := FL2VAText(t.Context(), "", "", "", pics); err == nil {
			t.Fatal("invalid keyframes accepted")
		}
	}
}
