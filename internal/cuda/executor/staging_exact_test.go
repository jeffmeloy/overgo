package executor

import (
	"testing"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

func TestReserveExactWeightStagingRestoresFullFootprint(t *testing.T) {
	const inner, rows, tokens = 4096, 4096, 8
	builder := tensor.NewBuilder()
	weight := builder.Input("weight", dtype.BF16, tensor.MustShape(inner, rows))
	right := floatInput(builder, "right", inner, tokens)
	compiled := testcheck.Must(Compile(builder.MulMat(weight, right)))(t)
	full := uint64(inner) * uint64(rows) * 4
	if full <= nativeWeightStagingLimitBytes {
		t.Fatalf("fixture footprint %d does not exceed the bounded limit %d", full, nativeWeightStagingLimitBytes)
	}
	if compiled.matmulStagingBytes != nativeWeightStagingLimitBytes {
		t.Fatalf("bounded staging = %d, want %d", compiled.matmulStagingBytes, nativeWeightStagingLimitBytes)
	}
	testcheck.NoError(t, compiled.ReserveExactWeightStaging())
	if compiled.matmulStagingBytes != full {
		t.Fatalf("exact staging = %d, want %d", compiled.matmulStagingBytes, full)
	}
}

func TestReserveExactWeightStagingLeavesDecodeAndTensorCoreAlone(t *testing.T) {
	const inner, rows = 4096, 65536
	decodeBuilder := tensor.NewBuilder()
	decodeWeight := decodeBuilder.Input("weight", dtype.BF16, tensor.MustShape(inner, rows))
	decodeRight := floatInput(decodeBuilder, "right", inner, 1)
	decodeCompiled := testcheck.Must(Compile(decodeBuilder.MulMat(decodeWeight, decodeRight)))(t)
	tcBuilder := tensor.NewBuilder()
	tcBuilder.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
	tcWeight := tcBuilder.Input("weight", dtype.BF16, tensor.MustShape(inner, rows))
	tcRight := floatInput(tcBuilder, "right", inner, 8)
	tcCompiled := testcheck.Must(Compile(tcBuilder.MulMat(tcWeight, tcRight)))(t)
	for name, compiled := range map[string]*CompiledGraph{"decode": decodeCompiled, "tensor-core": tcCompiled} {
		before := compiled.matmulStagingBytes
		testcheck.NoError(t, compiled.ReserveExactWeightStaging())
		if compiled.matmulStagingBytes != before {
			t.Fatalf("%s staging changed %d -> %d", name, before, compiled.matmulStagingBytes)
		}
	}
	if err := (*CompiledGraph)(nil).ReserveExactWeightStaging(); err == nil {
		t.Fatal("nil compiled graph accepted")
	}
}

// TestDecodeServedSpanReservesNoStaging holds a graph's weight staging to its launches: a span the decode kernel serves,
// four columns of a 2-byte weight or eight of fp8, reads the weight as stored and reserves nothing, as a 6-token prompt
// over gemma-4-12B-it-fp8 does; a column more stages the weight.
func TestDecodeServedSpanReservesNoStaging(t *testing.T) {
	const inner, rows = 4096, 4096
	for _, served := range []struct {
		weight  dtype.Type
		columns uint64
	}{{dtype.BF16, 4}, {dtype.F16, 4}, {dtype.F8E4M3, 8}} {
		for _, columns := range []uint64{served.columns, served.columns + 1} {
			builder := tensor.NewBuilder()
			weight := builder.Input("weight", served.weight, tensor.MustShape(inner, rows))
			right := floatInput(builder, "right", inner, columns)
			compiled := testcheck.Must(Compile(builder.MulMat(weight, right)))(t)
			if staged := compiled.matmulStagingBytes != 0; staged != (columns > served.columns) {
				t.Fatalf("%s over %d columns reserves %d staging bytes", served.weight, columns, compiled.matmulStagingBytes)
			}
		}
	}
}
