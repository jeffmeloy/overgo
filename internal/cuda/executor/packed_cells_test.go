package executor

import (
	"slices"
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

func TestPackedCellBounds(t *testing.T) {
	a := tensor.CellAttentionAttributes{Capacity: 192, Cells: []uint32{62, 63, 64, 130, 131}, Bases: []uint32{0, 0, 0, 128, 128}, Scale: 1}
	b := tensor.NewBuilder()
	b.SetFreshPromptCells(true)
	node := buildTestCellAttention(t, b, 256, 4, 1, a)
	if _, fresh := freshPromptOf(node); fresh || node.Attrs.(tensor.CellAttentionAttributes).FreshPrompt || cellReadCapacity(a) != 128 {
		t.Fatal("packed rows could read a peer or reserved partials for its pages")
	}
	words := make([]uint32, len(a.Cells)*tensor.QSAStepWords)
	testcheck.Must(tensor.RuntimeAttributeWords(node, node.Attrs, words))(t)
	if !slices.Equal(words, []uint32{62, 63, 0, 63, 63, 64, 0, 64, 64, 65, 0, 65, 130, 131, 128, 3, 131, 132, 128, 4}) {
		t.Fatalf("packed step records %v", words)
	}
	graph := testcheck.Must(Compile(node))(t)
	override := graph.NewRuntimeAttributes()
	testcheck.NoError(t, override.Set(node, a))
	for name, change := range map[string]func(*tensor.CellAttentionAttributes){
		"peer page":    func(x *tensor.CellAttentionAttributes) { x.Cells = []uint32{126, 127, 128, 130, 131} },
		"overflow":     func(x *tensor.CellAttentionAttributes) { x.Cells[4] = x.Capacity },
		"gap":          func(x *tensor.CellAttentionAttributes) { x.Cells[4]++ },
		"reach":        func(x *tensor.CellAttentionAttributes) { x.Reach = slices.Clone(x.Cells) },
		"partition":    func(x *tensor.CellAttentionAttributes) { x.Bases[2] = 64 },
		"unaligned":    func(x *tensor.CellAttentionAttributes) { x.Bases[3], x.Bases[4] = 127, 127 },
		"missing base": func(x *tensor.CellAttentionAttributes) { x.Bases = x.Bases[:4] },
	} {
		x := a
		x.Cells, x.Bases = slices.Clone(a.Cells), slices.Clone(a.Bases)
		change(&x)
		if err := override.Set(node, x); err == nil {
			t.Errorf("accepted %s", name)
		}
		if name != "partition" && x.ValidateCells() == nil {
			t.Errorf("built %s", name)
		}
	}
}

// A zero query gives every visible cell equal weight. Distinct constant
// values expose both reads of a preceding row and writes to its pages.
func TestPackedCellIsolation(t *testing.T) {
	a := tensor.CellAttentionAttributes{Cells: []uint32{0, 1, 64, 65, 66}, Bases: []uint32{0, 0, 64, 64, 64}, Capacity: 128, Scale: 1}
	node := buildTestCellAttention(t, tensor.NewBuilder(), 256, 4, 1, a)
	feeds := make(map[*tensor.Tensor]reference.Value)
	for _, n := range node.Inputs {
		feeds[n] = reference.Value{Shape: n.Shape, Data: make([]float32, testcheck.Must(n.Shape.Elements())(t))}
	}
	values := feeds[node.Inputs[cellInputValue]].Data
	for i, v := range []float32{127, 381, -127, -381, -254} {
		for j := range 256 {
			values[256*i+j] = v
		}
	}
	table := feeds[node.Inputs[cellInputPageTable]].Data
	table[0], table[1] = 1, 0
	run := func() []float32 {
		return testcheck.Must(reference.Execute([]*tensor.Tensor{node}, feeds))(t)[node].Data
	}
	got := run()
	for i, v := range []float32{127, 254, -127, -254, -254} {
		for _, x := range got[i*1024:][:1024] {
			if x != v {
				t.Fatalf("row %d has %g, want %g", i, x, v)
			}
		}
	}
	table[0] = table[1]
	if slices.Equal(run(), got) {
		t.Fatal("aliased pages escaped the isolation check")
	}
}
