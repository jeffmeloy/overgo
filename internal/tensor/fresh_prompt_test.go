package tensor

import (
	"testing"

	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestFreshPromptCellsMarkCellAttention builds cell attentions under SetFreshPromptCells: each asks to read its prompt
// chunk fresh where the builder's policy says so, and reads the cells where it does not.
func TestFreshPromptCellsMarkCellAttention(t *testing.T) {
	for _, fresh := range []bool{true, false} {
		builder := NewBuilder()
		builder.SetMulMatCompute(MulMatComputeMMQ)
		builder.SetFreshPromptCells(fresh)
		attention := builder.CellAttention(cellAttentionInputs(builder, 256, 4, 2, 128, 32))
		testcheck.NoError(t, builder.Err())
		if got := attention.Attrs.(CellAttentionAttributes); got.FreshPrompt != fresh || got.MMQ != fresh {
			t.Fatalf("fresh=%t gave prompt=%t MMQ=%t", fresh, got.FreshPrompt, got.MMQ)
		}
	}
}

// cellAttentionInputs are a cell attention's F32 query, key and value rows of tokens from cell 0, and its state of
// capacity cells, at width over heads query heads and kvHeads K/V heads.
func cellAttentionInputs(builder *Builder, width, heads, kvHeads uint64, capacity uint32, tokens uint64) (*Tensor, *Tensor, *Tensor, CellState, CellAttentionAttributes) {
	cells := make([]uint32, tokens)
	for index := range cells {
		cells[index] = uint32(index)
	}
	pooled := kvHeads * uint64(capacity)
	codes, scales := MustShape(width, pooled), MustShape(width/QSAScaleGroup, pooled)
	state := CellState{
		KeyCodes: builder.Input("key_codes", dtype.I8, codes), ValueCodes: builder.Input("value_codes", dtype.I8, codes),
		KeyScales: builder.Input("key_scales", dtype.F16, scales), ValueScales: builder.Input("value_scales", dtype.F16, scales),
		PageTable: builder.Input("page_table", dtype.I32, MustShape(uint64(capacity)/CellPageCells)),
	}
	return builder.Input("query", dtype.F32, MustShape(width, heads, tokens)), builder.Input("key", dtype.F32, MustShape(width, kvHeads, tokens)),
		builder.Input("value", dtype.F32, MustShape(width, kvHeads, tokens)), state,
		CellAttentionAttributes{Cells: cells, Capacity: capacity, Scale: 1}
}
