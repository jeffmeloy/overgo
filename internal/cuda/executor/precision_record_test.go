package executor

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestRecordedPrecisionNamesArithmeticNotShape runs graphs through a card-less executor, which keeps each graph a
// recording names before it refuses to run it. A graph of a BF16 projection multiplied natively over 16 tokens records
// the digest the same graph over 48 tokens records, run twice; multiplied exactly, or over an F16 weight, it records
// another, and its key names the weight's type and the compute. A stopped recording keeps nothing more, and the
// executor runs on with none.
func TestRecordedPrecisionNamesArithmeticNotShape(t *testing.T) {
	graph := func(compute tensor.MulMatCompute, weight dtype.Type, tokens uint64) *CompiledGraph {
		t.Helper()
		builder := tensor.NewBuilder()
		builder.SetMulMatCompute(compute)
		product := builder.MulMat(builder.Input("w", weight, tensor.MustShape(64, 64)), builder.Input("x", dtype.F32, tensor.MustShape(64, tokens)))
		return testcheck.Must(Compile(builder.Add(product, product)))(t)
	}
	card := new(Executor)
	record := func(graphs ...*CompiledGraph) ExecutedPrecision {
		t.Helper()
		stop := card.RecordPrecision()
		for _, compiled := range graphs {
			if _, err := card.ExecuteCompiled(t.Context(), compiled, nil, nil); err == nil {
				t.Fatal("a card-less executor ran a graph")
			}
		}
		return stop()
	}
	native := record(graph(tensor.MulMatComputeNativeTensorCore, dtype.BF16, 16))
	if len(native.Keys) != 1 || native.Keys[0].Op != tensor.OpMulMat || native.Keys[0].Compute != tensor.MulMatComputeNativeTensorCore ||
		native.Keys[0].Inputs[0] != dtype.BF16 || native.Keys[0].Inputs[1] != dtype.F32 {
		t.Fatalf("the native graph recorded %+v, want its one product's key", native.Keys)
	}
	longer := graph(tensor.MulMatComputeNativeTensorCore, dtype.BF16, 48)
	if again := record(longer, longer); again.Digest != native.Digest {
		t.Fatalf("the native graph over 48 tokens, run twice, recorded %s, over 16 %s", again.Digest, native.Digest)
	}
	for _, other := range []*CompiledGraph{graph(tensor.MulMatComputeExact, dtype.BF16, 16), graph(tensor.MulMatComputeNativeTensorCore, dtype.F16, 16)} {
		if got := record(other); got.Digest == native.Digest {
			t.Fatalf("another arithmetic recorded the native graph's digest: %+v", got.Keys)
		}
	}
	if card.precision.running.Load() != nil {
		t.Fatal("a stopped recording still keeps the graphs the executor runs")
	}
}

// TestOverlappingRecordingsKeepTheirOwnRuns records a card-less executor's graphs in two overlapping recordings, as a
// measured pass records its decode inside its whole pass: a recording started while another runs keeps only the graphs
// run while it lasts, answering the digest a recording of those graphs alone answers, and the recording around it keeps
// every graph run while it lasts, those before, inside and after the inner one. With both stopped, a run is recorded by
// none.
func TestOverlappingRecordingsKeepTheirOwnRuns(t *testing.T) {
	graph := func(compute tensor.MulMatCompute, weight dtype.Type) *CompiledGraph {
		t.Helper()
		builder := tensor.NewBuilder()
		builder.SetMulMatCompute(compute)
		product := builder.MulMat(builder.Input("w", weight, tensor.MustShape(64, 64)), builder.Input("x", dtype.F32, tensor.MustShape(64, 16)))
		return testcheck.Must(Compile(product))(t)
	}
	card := new(Executor)
	run := func(compiled *CompiledGraph) {
		t.Helper()
		if _, err := card.ExecuteCompiled(t.Context(), compiled, nil, nil); err == nil {
			t.Fatal("a card-less executor ran a graph")
		}
	}
	before, inside, after := graph(tensor.MulMatComputeNativeTensorCore, dtype.BF16), graph(tensor.MulMatComputeExact, dtype.BF16),
		graph(tensor.MulMatComputeNativeTensorCore, dtype.F16)
	alone := card.RecordPrecision()
	run(inside)
	insideAlone := alone()
	outer := card.RecordPrecision()
	run(before)
	inner := card.RecordPrecision()
	run(inside)
	innerKept := inner()
	run(after)
	outerKept := outer()
	if innerKept.Digest != insideAlone.Digest || len(innerKept.Keys) != 1 || len(outerKept.Keys) != 3 {
		t.Fatalf("the inner recording kept %+v (alone %s) and the outer %+v", innerKept.Keys, insideAlone.Digest, outerKept.Keys)
	}
	if card.precision.running.Load() != nil {
		t.Fatal("stopped recordings still keep the graphs the executor runs")
	}
}
