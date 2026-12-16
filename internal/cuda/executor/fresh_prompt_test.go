package executor

import (
	"strings"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// recordPrecision is what a card-less executor's recording of graphs keeps: each graph it was asked to run, which it
// refuses.
func recordPrecision(t *testing.T, graphs ...*CompiledGraph) ExecutedPrecision {
	t.Helper()
	card := new(Executor)
	stop := card.RecordPrecision()
	for _, compiled := range graphs {
		if _, err := card.ExecuteCompiled(t.Context(), compiled, nil, nil); err == nil {
			t.Fatal("a card-less executor ran a graph")
		}
	}
	return stop()
}

// cellAttentionNode is a cell attention of tokens from cell 0 over a state of 128 cells, at width over heads query heads
// and kvHeads K/V heads, built with fresh prompt cells as fresh says (tensor.Builder.SetFreshPromptCells).
func cellAttentionNode(t *testing.T, fresh bool, width, heads, kvHeads, tokens uint64) *tensor.Tensor {
	t.Helper()
	builder := tensor.NewBuilder()
	builder.SetFreshPromptCells(fresh)
	cells := make([]uint32, tokens)
	for index := range cells {
		cells[index] = uint32(index)
	}
	return buildTestCellAttention(t, builder, width, heads, kvHeads, tensor.CellAttentionAttributes{Cells: cells, Capacity: 128, Scale: 1})
}

func buildTestCellAttention(t *testing.T, builder *tensor.Builder, width, heads, kvHeads uint64, a tensor.CellAttentionAttributes) *tensor.Tensor {
	t.Helper()
	tokens, capacity := uint64(len(a.Cells)), uint64(a.Capacity)
	pooled := kvHeads * capacity
	codes, scales := tensor.MustShape(width, pooled), tensor.MustShape(width/tensor.QSAScaleGroup, pooled)
	attention := builder.CellAttention(
		builder.Input("query", dtype.F32, tensor.MustShape(width, heads, tokens)),
		builder.Input("key", dtype.F32, tensor.MustShape(width, kvHeads, tokens)),
		builder.Input("value", dtype.F32, tensor.MustShape(width, kvHeads, tokens)),
		tensor.CellState{
			KeyCodes: builder.Input("key_codes", dtype.I8, codes), ValueCodes: builder.Input("value_codes", dtype.I8, codes),
			KeyScales: builder.Input("key_scales", dtype.F16, scales), ValueScales: builder.Input("value_scales", dtype.F16, scales),
			PageTable: builder.Input("page_table", dtype.I32, tensor.MustShape(capacity/tensor.CellPageCells)),
		},
		a,
	)
	testcheck.NoError(t, builder.Err())
	return attention
}

// TestFreshPromptReadsTheChunksItAdmits compiles cell attentions at Gemma 4 12B's two geometries. Asked to read a prompt
// chunk fresh, a sliding layer's chunk of 64 tokens reads on the tensor-core kernel and reserves nothing, and a global
// layer's, whose heads of 512 that kernel does not take, reads on the strided-batched path with a query row's scores in
// the matmul staging, which its graph reserves; its tile holds as many rows as a staging holds, and a staging short of
// a row holds none. A decode step, a chunk short of the strided-batched path's queries, or a node not asked reads the
// cells. Each fresh read's key names it; every other cell attention keeps the key it had. A fresh read's runtime
// attributes are launch arguments, so no captured graph replays its first cell's choice.
func TestFreshPromptReadsTheChunksItAdmits(t *testing.T) {
	sliding, global := cellAttentionNode(t, true, 256, 4, 2, 64), cellAttentionNode(t, true, 512, 16, 1, 64)
	if read, fresh := freshPromptOf(sliding); !fresh || !read.flash || read.rowBytes != 0 {
		t.Fatalf("the sliding layer's chunk reads fresh %t as %+v, want the tensor-core kernel", fresh, read)
	}
	read, fresh := freshPromptOf(global)
	launch, row, admitted := freshPromptBlas(global, read.rowBytes)
	if !fresh || read.flash || read.rowBytes == 0 || !admitted || launch.chunk != 1 || row != read.rowBytes {
		t.Fatalf("the global layer's chunk reads fresh %t as %+v, a row's staging tiling %d rows of %d bytes (%t)", fresh, read, launch.chunk, row, admitted)
	}
	if _, _, admitted := freshPromptBlas(global, read.rowBytes-1); admitted {
		t.Fatal("a staging short of a query row's scores admitted the global layer's fresh chunk")
	}
	compiled := testcheck.Must(Compile(global))(t)
	if !compiled.needBlas || compiled.matmulStagingBytes < read.rowBytes {
		t.Fatalf("the global layer's graph reserves %d staging bytes (cuBLAS %t), want a query row's %d", compiled.matmulStagingBytes, compiled.needBlas, read.rowBytes)
	}
	for _, kept := range []struct {
		name string
		node *tensor.Tensor
	}{
		{"a decode step", cellAttentionNode(t, true, 256, 4, 2, q8InputSpanColumns)},
		{"a chunk short of the strided-batched queries", cellAttentionNode(t, true, 512, 16, 1, uint64(attentionBlasQueryFloor)-1)},
		{"a node not asked", cellAttentionNode(t, false, 512, 16, 1, 64)},
	} {
		if _, fresh := freshPromptOf(kept.node); fresh {
			t.Fatalf("%s reads its prompt fresh", kept.name)
		}
	}
	keys := recordPrecision(t, testcheck.Must(Compile(sliding))(t), compiled).Keys
	stored := recordPrecision(t, testcheck.Must(Compile(cellAttentionNode(t, false, 512, 16, 1, 64)))(t)).Keys
	if len(keys) != 1 || !keys[0].FreshPrompt || !strings.HasSuffix(keys[0].Name, " fresh-prompt") ||
		len(stored) != 1 || stored[0].FreshPrompt || keys[0].Name != stored[0].Name+" fresh-prompt" {
		t.Fatalf("the fresh reads recorded %+v, the stored read %+v", keys, stored)
	}
	for _, node := range []*tensor.Tensor{global, cellAttentionNode(t, true, 256, 4, 2, q8InputSpanColumns)} {
		graph := testcheck.Must(Compile(node))(t)
		attributes := graph.NewRuntimeAttributes()
		testcheck.NoError(t, attributes.Set(node, node.Attrs))
		if _, fresh := freshPromptOf(node); attributes.launchArguments != fresh {
			t.Fatalf("a cell attention reading fresh %t passes launch arguments %t", fresh, attributes.launchArguments)
		}
	}
}
