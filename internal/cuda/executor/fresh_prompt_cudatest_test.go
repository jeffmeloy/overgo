//go:build cudatest

package executor

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// normalDraws are count draws of a standard normal from draws.
func normalDraws(draws *rand.Rand, count uint64) []float32 {
	values := make([]float32, count)
	for index := range values {
		values[index] = float32(draws.NormFloat64())
	}
	return values
}

// TestFreshPromptReadsItsOwnKeysAndValues runs a prompt chunk of 64 tokens from cell 0 through a cell attention on the
// card at gemma-4-12B-it's two geometries - a sliding layer's 8 K/V heads of 256 reading a window of 24, which the
// tensor-core kernel reads fresh, and a global layer's one K/V head of 512, which the strided-batched path reads fresh
// in TF32 - asked to read its own keys and values (tensor.Builder.SetFreshPromptCells), and again as the cells store
// them. The fresh read stands nearer the host's F32 attention over the chunk's keys and values than the stored read
// does: a fresh read that read the cells instead would stand exactly as far, and one that read its keys, values or
// queries from the wrong place far further.
func TestFreshPromptReadsItsOwnKeysAndValues(t *testing.T) {
	const capacity, tokens = 128, 64
	cuda := newFixtureExecutor(t)
	for _, c := range []struct {
		name                          string
		width, heads, kvHeads, window uint64
	}{
		{"gemma-4-12B sliding", 256, 16, 8, 24},
		{"gemma-4-12B global", 512, 16, 1, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			ctx := context.WithoutCancel(t.Context())
			draws := rand.New(rand.NewPCG(c.width, c.heads))
			pages := uint64(capacity / tensor.CellPageCells)
			cells := c.kvHeads * capacity
			codeShape, scaleShape := tensor.MustShape(c.width, cells), tensor.MustShape(c.width/tensor.QSAScaleGroup, cells)
			tableWords := make([]int32, pages)
			for index, page := range draws.Perm(int(pages)) {
				tableWords[index] = int32(page)
			}
			kinds := []struct {
				name  string
				kind  dtype.Type
				shape tensor.Shape
			}{
				{"key_codes", dtype.I8, codeShape}, {"value_codes", dtype.I8, codeShape},
				{"key_scales", dtype.F16, scaleShape}, {"value_scales", dtype.F16, scaleShape},
				{"page_table", dtype.I32, tensor.MustShape(pages)},
			}
			buffers := newStrataDevice(t, cuda)
			defer buffers.release(t)
			pointers := make([]driver.DevicePtr, len(kinds))
			for index, part := range kinds {
				pointers[index] = buffers.zeros(t, int(testcheck.Must(part.shape.Bytes(part.kind))(t)))
			}
			buffers.write(t, pointers[len(kinds)-1], int32Bytes(tableWords))
			scale := float32(1 / math.Sqrt(float64(c.width)))
			inputs := []reference.Value{
				{Shape: tensor.MustShape(c.width, c.heads, tokens), Data: normalDraws(draws, c.width*c.heads*tokens)},
				{Shape: tensor.MustShape(c.width, c.kvHeads, tokens), Data: normalDraws(draws, c.width*c.kvHeads*tokens)},
				{Shape: tensor.MustShape(c.width, c.kvHeads, tokens), Data: normalDraws(draws, c.width*c.kvHeads*tokens)},
			}
			cellsOf := make([]uint32, tokens)
			for index := range cellsOf {
				cellsOf[index] = uint32(index)
			}
			read := func(fresh bool) []float32 {
				builder := tensor.NewBuilder()
				builder.SetFreshPromptCells(fresh)
				var rows []*tensor.Tensor
				for index, name := range []string{"query", "key", "value"} {
					rows = append(rows, builder.Input(name, dtype.F32, inputs[index].Shape))
				}
				state := make([]*tensor.Tensor, len(kinds))
				for index, part := range kinds {
					state[index] = builder.Input(part.name, part.kind, part.shape)
				}
				output := builder.CellAttention(rows[0], rows[1], rows[2], tensor.CellState{
					KeyCodes: state[0], ValueCodes: state[1], KeyScales: state[2], ValueScales: state[3], PageTable: state[4],
				}, tensor.CellAttentionAttributes{Cells: cellsOf, Capacity: capacity, Window: uint32(c.window), Scale: scale})
				testcheck.NoError(t, builder.Err())
				if _, reads := freshPromptOf(output); reads != fresh {
					t.Fatalf("the chunk asked to read fresh %t reads fresh %t", fresh, reads)
				}
				host := map[*tensor.Tensor]reference.Value{}
				for index, node := range rows {
					host[node] = inputs[index]
				}
				device := map[*tensor.Tensor]driver.DevicePtr{}
				for index, node := range state {
					device[node] = pointers[index]
				}
				return testcheck.Must(cuda.executeWithDeviceFeeds(ctx, []*tensor.Tensor{output}, host, device))(t)[output].Data
			}
			builder := tensor.NewBuilder()
			var rows []*tensor.Tensor
			for index, name := range []string{"query", "key", "value"} {
				rows = append(rows, builder.Input(name, dtype.F32, inputs[index].Shape))
			}
			attention := builder.AttentionWithOptions(rows[0], rows[1], rows[2],
				tensor.AttentionOptions{Scale: scale, Causal: true, Window: uint32(c.window)})
			testcheck.NoError(t, builder.Err())
			feeds := map[*tensor.Tensor]reference.Value{}
			for index, node := range rows {
				feeds[node] = inputs[index]
			}
			want := testcheck.Must(reference.Execute([]*tensor.Tensor{attention}, feeds))(t)[attention].Data
			fresh, stored := read(true), read(false)
			freshApart, _ := maxAbsDifference(t, fresh, want)
			storedApart, _ := maxAbsDifference(t, stored, want)
			if !(freshApart < storedApart) {
				t.Fatalf("the fresh read stands %.3g from the F32 attention, the stored read %.3g", freshApart, storedApart)
			}
			t.Logf("the fresh read stands %.3g from the F32 attention, the stored read %.3g", freshApart, storedApart)
		})
	}
}
