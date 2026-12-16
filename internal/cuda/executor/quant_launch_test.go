package executor

import (
	"encoding/binary"
	"math"
	"testing"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestAnOversizedKQuantProductKeepsItsSpanKernels: a product whose flattened size a native kernel's int32 cannot count stays
// on the span kernels with no q8_1 staging reserved, and the native launches refuse it by name.
func TestAnOversizedKQuantProductKeepsItsSpanKernels(t *testing.T) {
	t.Parallel()
	const inner, columns = 1 << 28, 8
	if _, routed := kQuantNativeProduct(dtype.Q4K, 2560, columns); !routed {
		t.Fatal("an ordinary product left the native kernels")
	}
	if _, routed := kQuantNativeProduct(dtype.Q4K, inner, columns); routed {
		t.Fatal("a product past int32 stayed on the native kernels")
	}
	if err := strataNativeShape(inner, columns, strataNativeQ8K); err == nil {
		t.Fatal("a flattened extent past int32 was accepted")
	}
	builder := tensor.NewBuilder()
	builder.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	weights := builder.Input("weights", dtype.Q4K, tensor.MustShape(inner, 1))
	input := builder.Input("input", dtype.F32, tensor.MustShape(inner, columns))
	product := builder.MulMat(weights, input)
	testcheck.NoError(t, builder.Err())
	compiled := testcheck.Must(Compile(product))(t)
	if compiled.q81Bytes != 0 {
		t.Fatalf("%d bytes of q8_1 staging reserved for a product the native kernels cannot take", compiled.q81Bytes)
	}
}

func TestQuantMulMatSpansAdvanceOnlyColumns(t *testing.T) {
	const inner, width, columns = uint32(256), uint32(17408), uint32(8192)
	trace := &device.LaunchTrace{Probe: true}
	state := &device.State{Trace: trace}
	function := boundKernel{id: kernelMulMatIq4XsF32, argumentCount: 6}
	err := launchQuantMulMatSpans(state, function, dtype.IQ4XS, 16, 32, 48, inner, width, columns)
	testcheck.NoError(t, err)
	const recordBytes = 4*8 + 3*8 + 3*4
	raw := trace.Data
	if len(raw) != 2*recordBytes {
		t.Fatalf("launch bytes %d: want two launches", len(raw))
	}
	var covered uint32
	for offset := 0; offset < len(raw); offset += recordBytes {
		record := raw[offset : offset+recordBytes]
		left := binary.LittleEndian.Uint64(record[32:])
		right := binary.LittleEndian.Uint64(record[40:])
		output := binary.LittleEndian.Uint64(record[48:])
		rows := binary.LittleEndian.Uint32(record[64:])
		if left != 16 || right != 32+uint64(covered)*uint64(inner)*4 || output != 48+uint64(covered)*uint64(width)*4 {
			t.Fatalf("column %d: invalid pointers %d/%d/%d", covered, left, right, output)
		}
		if rows == 0 || rows > columns-covered {
			t.Fatalf("column %d: invalid span %d", covered, rows)
		}
		covered += rows
	}
	if covered != columns {
		t.Fatalf("covered %d columns; want %d", covered, columns)
	}
	trace.Reset(true)
	ptr := driver.DevicePtr(0)
	testcheck.NoError(t, launch1DABI(state, boundKernel{argumentCount: 1}, math.MaxUint32, &ptr))
	if blocks := binary.LittleEndian.Uint32(trace.Data[8:]); blocks != 1<<24 {
		t.Fatalf("maximum launch wrapped to %d blocks", blocks)
	}
}

func TestQuantMulMatSpansRespectThreadIndex(t *testing.T) {
	for _, storage := range []dtype.Type{dtype.Q3K, dtype.IQ4XS, dtype.Q8_0} {
		for _, width := range []uint32{1, 17408, math.MaxUint32 / 32} {
			capacity, err := quantMulMatSpanRows(storage, width)
			if err != nil || capacity == 0 {
				t.Fatalf("%s width %d: capacity %d, %v", storage, width, capacity, err)
			}
			if _, err := quantMulMatLaunchCount(storage, width, capacity); err != nil {
				t.Fatal(err)
			}
			if _, err := quantMulMatLaunchCount(storage, width, capacity+1); err == nil {
				t.Fatalf("%s width %d: capacity does not cover the launch boundary", storage, width)
			}
		}
	}
	for _, width := range []uint32{0, math.MaxUint32} {
		if _, err := quantMulMatSpanRows(dtype.Q3K, width); err == nil {
			t.Fatalf("accepted unlaunchable width %d", width)
		}
	}
}

// TestQuantizedProductsRespectInputPrecision checks the workspace decision and the
// rewrites that can bypass a projection's own launch.
func TestQuantizedProductsRespectInputPrecision(t *testing.T) {
	for _, kind := range []dtype.Type{dtype.Q8_0, dtype.Q4K, dtype.Q5K, dtype.Q6K} {
		for _, policy := range []tensor.MulMatCompute{tensor.MulMatComputeExact, tensor.MulMatComputeNativeTensorCore} {
			b := tensor.NewBuilder()
			b.SetMulMatCompute(policy)
			x := b.Input("input", dtype.F32, tensor.MustShape(256, 1))
			w := b.Input("weight", kind, tensor.MustShape(256, 4096))
			logits := b.MulMat(w, x)
			top := b.TopK(logits, 1)
			testcheck.NoError(t, b.Err())
			graph := testcheck.Must(Compile(top))(t)
			native := policy == tensor.MulMatComputeNativeTensorCore
			if (graph.q8InputBytes != 0) != native || (graph.q81Bytes != 0) != (native && kind != dtype.Q8_0) {
				t.Errorf("%s policy %d reserved q8 %d, q8_1 %d", kind, policy, graph.q8InputBytes, graph.q81Bytes)
			}
			fusion := graph.nodes[graph.orderIndexes[top]].fusion
			if (fusion != nil && fusion.kind == compiledFusionQ8ArgmaxReduction) != (native && kind == dtype.Q8_0) {
				t.Errorf("%s policy %d chose the wrong argmax", kind, policy)
			}
		}
	}
}

// TestSharedInputKeepsItsExactConsumer checks that native products can still
// read Q8 blocks without taking the exact half of a shared expert with them.
func TestSharedInputKeepsItsExactConsumer(t *testing.T) {
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	shape := tensor.MustShape(256, 1)
	weight := func(name string) *tensor.Tensor { return b.Input(name, dtype.Q8_0, tensor.MustShape(256, 256)) }
	x := b.Input("x", dtype.F32, shape)
	gate := b.MulMat(weight("gate"), x)
	up := b.MulMatWithCompute(weight("up"), x, tensor.MulMatComputeExact)
	product := b.SwiGLU(gate, up)
	down := b.MulMatWithCompute(weight("down"), product, tensor.MulMatComputeExact)
	shared := b.Multiply(down, b.Sigmoid(b.Input("mix", dtype.F32, tensor.MustShape(1, 1))))
	output := b.Add(b.Input("residual", dtype.F32, shape), shared)
	testcheck.NoError(t, b.Err())
	graph := testcheck.Must(Compile(output))(t)
	for _, n := range []*tensor.Tensor{gate, up, output} {
		if f := graph.nodes[graph.orderIndexes[n]].fusion; f != nil {
			t.Fatalf("node %d changed the exact input through fusion %d", n.ID, f.kind)
		}
	}
	if f := graph.nodes[graph.orderIndexes[product]].fusion; f == nil || f.kind != compiledFusionActivatedGate || f.emitQ8 {
		t.Fatal("the gated activation must feed its exact projection directly")
	}
}
