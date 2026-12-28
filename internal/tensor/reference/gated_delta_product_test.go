package reference

import (
	"math"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestExecuteGatedDeltaProduct(t *testing.T) {
	t.Run("single-update", checkSingleDeltaUpdate)
	// One query and decay per token, three successive updates. After the
	// first decay (1,2) becomes (3,2), (3,6), then (2.5,5.5). The next
	// token starts there and reaches (1,4), (1,2), then (3,2).
	builder := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]Value{}
	input := func(name string, width, steps uint64, data ...float32) *tensor.Tensor {
		node := builder.Input(name, dtype.F32, tensor.MustShape(width, 1, steps, 1))
		feeds[node] = testcheck.Must(NewValue(node.Shape, data))(t)
		return node
	}
	q := input("q", 2, 2, 1, -1, 1, 1)
	k := input("k", 2, 6, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0)
	v := input("v", 1, 6, 5, 6, 7, 5, 2, 5)
	gate := input("gate", 1, 2, -math.Ln2, 0)
	beta := input("beta", 1, 6, .5, 1, .25, .5, 1, .5)
	state := input("state", 2, 1, 2, 4)
	prompt := builder.GatedDeltaNetRepeatInterleave(q, k, v, gate, beta, state)
	testcheck.NoError(t, builder.Err())
	if !prompt.Shape.Equal(tensor.MustShape(1, 4)) {
		t.Fatalf("packed attention and state shape = %v", prompt.Shape)
	}
	// The pinned graph repeats Q and pads the gate with zero log-decays.
	expanded := builder.GatedDeltaNetRepeatInterleave(
		input("repeated-q", 2, 6, 1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1),
		k, v, input("padded-gate", 1, 6, -math.Ln2, 0, 0, 0, 0, 0), beta, state)
	outputs := []*tensor.Tensor{prompt, expanded}
	for token := range uint64(2) {
		step := func(node *tensor.Tensor) *tensor.Tensor {
			width, updates := node.Shape.Dims[0], node.Shape.Dims[2]/2
			return builder.FlatSlice(node, token*width*updates, width, 1, updates, 1)
		}
		decode := builder.GatedDeltaNetRepeatInterleave(step(q), step(k), step(v), step(gate), step(beta), state)
		state = builder.FlatSlice(decode, 1, 2, 1, 1, 1)
		outputs = append(outputs, decode)
	}
	testcheck.NoError(t, builder.Err())
	result := testcheck.Must(Execute(outputs, feeds))(t)
	got := result[prompt].Data
	// All state arithmetic is dyadic and exact, including exp(-ln 2)
	// rounded to float32. The readout rounds the scale and its product.
	testcheck.RequireRounded(t, "readout", got[:2], []float64{-3 / math.Sqrt2, 5 / math.Sqrt2}, 2, 2, 8/math.Sqrt2)
	exact := func(got, want []float32) {
		t.Helper()
		for i, x := range want {
			if math.Float32bits(got[i]) != math.Float32bits(x) {
				t.Fatalf("element %d = %g, want %g", i, got[i], x)
			}
		}
	}
	exact(got[2:], []float32{3, 2})
	steps := result[expanded].Data
	exact(got, []float32{steps[2], steps[5], steps[6], steps[7]})
	exact(result[outputs[2]].Data, []float32{got[0], 2.5, 5.5})
	exact(result[outputs[3]].Data, got[1:])
}

func checkSingleDeltaUpdate(t *testing.T) {
	// Packed output of the original square recurrence, including decay and
	// a second readout from the updated state.
	builder := tensor.NewBuilder()
	feeds := map[*tensor.Tensor]Value{}
	input := func(name string, width, heads, steps uint64, data ...float32) *tensor.Tensor {
		node := builder.Input(name, dtype.F32, tensor.MustShape(width, heads, steps, 1))
		feeds[node] = testcheck.Must(NewValue(node.Shape, data))(t)
		return node
	}
	out := builder.GatedDeltaNet(
		input("q", 2, 1, 2, .7, -.3, 1, .2),
		input("k", 2, 1, 2, .25, .6, -.2, .8),
		input("v", 2, 1, 2, 1.7, -.2, .5, -1.5),
		input("gate", 1, 1, 2, -.3, -.1),
		input("beta", 1, 1, 2, .55, .2),
		input("state", 2, 2, 1, .4, -.6, .1, .9))
	testcheck.NoError(t, builder.Err())
	got := testcheck.Must(Execute([]*tensor.Tensor{out}, feeds))(t)[out].Data
	want := [...]uint32{
		0x3e72fad8, 0xbdd419b9, 0x3ec0c1de, 0x3d802424,
		0x3ef83576, 0x3e73e94f, 0x3d82254d, 0x3dff5dd0,
	}
	for i, bits := range want {
		if math.Float32bits(got[i]) != bits {
			t.Fatalf("element %d = %08x, want %08x", i, math.Float32bits(got[i]), bits)
		}
	}
}
