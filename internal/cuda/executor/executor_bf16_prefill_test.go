//go:build cudatest

package executor

import (
	"context"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/processmeasure"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestExecutorBF16MulMatMatchesReference: native BF16; exact decode/prefill.
func TestExecutorBF16MulMatMatchesReference(t *testing.T) {
	leftShape := tensor.MustShape(64, 19)
	leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
	storage := testcheck.Must(quant.Quantize(dtype.BF16, leftValue.Data))(t)
	dequantized := testcheck.Must(quant.Dequantize(dtype.BF16, storage, uint64(len(leftValue.Data))))(t)
	checkResidentMulMat(t, dtype.BF16, leftShape, storage, dequantized)
}

func TestExecutorBF16GetRowsMatchesReference(t *testing.T) {
	shape := tensor.MustShape(8, 4)
	value := patternedValue(shape, 11, 0.03, -0.1)
	storage := testcheck.Must(quant.Quantize(dtype.BF16, value.Data))(t)
	dequantized := testcheck.Must(quant.Dequantize(dtype.BF16, storage, uint64(len(value.Data))))(t)
	builder := tensor.NewBuilder()
	table := builder.Input("table", dtype.BF16, shape)
	rows := builder.GetRows(table, []uint32{3, 1})
	worker := newFixtureWorker(t)
	pointer := copyFixtureDeviceBytes(t, worker, storage)
	cuda := newFixtureExecutorWithWorker(t, worker)
	got := testcheck.Must(cuda.executeWithDeviceFeeds(
		context.WithoutCancel(t.Context()), []*tensor.Tensor{rows}, nil,
		map[*tensor.Tensor]driver.DevicePtr{table: pointer},
	))(t)
	want := append([]float32(nil), dequantized[24:32]...)
	want = append(want, dequantized[8:16]...)
	compare(t, got[rows].Data, want, accuracyExact)
}

func TestExecutorBF16TensorCoreMulMatMatchesRoundedReference(t *testing.T) {
	leftShape, rightShape := tensor.MustShape(64, 37), tensor.MustShape(64, 29)
	leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
	rightValue := patternedValue(rightShape, 7, 0.05, 0.02)
	leftStorage := testcheck.Must(quant.Quantize(dtype.BF16, leftValue.Data))(t)
	leftRounded := testcheck.Must(quant.Dequantize(dtype.BF16, leftStorage, uint64(len(leftValue.Data))))(t)
	rightStorage := testcheck.Must(quant.Quantize(dtype.BF16, rightValue.Data))(t)
	rightRounded := testcheck.Must(quant.Dequantize(dtype.BF16, rightStorage, uint64(len(rightValue.Data))))(t)

	referenceBuilder := tensor.NewBuilder()
	referenceLeft := referenceBuilder.Input("left", dtype.F32, leftShape)
	referenceRight := referenceBuilder.Input("right", dtype.F32, rightShape)
	referenceOutput := referenceBuilder.MulMat(referenceLeft, referenceRight)
	want := testcheck.Must(reference.Execute(
		[]*tensor.Tensor{referenceOutput},
		map[*tensor.Tensor]reference.Value{
			referenceLeft:  {Shape: leftShape, Data: leftRounded},
			referenceRight: {Shape: rightShape, Data: rightRounded},
		},
	))(t)

	builder := tensor.NewBuilder()
	left := builder.Input("left", dtype.BF16, leftShape)
	right := builder.Input("right", dtype.F32, rightShape)
	output := builder.MulMatWithCompute(left, right, tensor.MulMatComputeBF16TensorCore)
	worker := newFixtureWorker(t)
	pointer := copyFixtureDeviceBytes(t, worker, leftStorage)
	cuda := newFixtureExecutorWithWorker(t, worker)
	run := func(ctx context.Context) map[*tensor.Tensor]reference.Value {
		return testcheck.Must(cuda.executeWithDeviceFeeds(
			ctx, []*tensor.Tensor{output},
			map[*tensor.Tensor]reference.Value{right: rightValue},
			map[*tensor.Tensor]driver.DevicePtr{left: pointer},
		))(t)
	}
	// The ordinary path pays first-use library setup. Profile the same
	// inputs once it is warm, and keep both numerical checks.
	ctx := context.WithoutCancel(t.Context())
	got := run(ctx)
	compare(t, got[output].Data, want[referenceOutput].Data, accuracyProjection)
	staged, stages := processmeasure.WithStages(ctx)
	var launches processmeasure.LaunchSums
	stages.Launches = launches.Take
	compare(t, run(staged)[output].Data, got[output].Data, accuracyExact)
	var packed, projected bool
	for _, call := range launches.Sorted() {
		if call.Floor == nil {
			t.Logf("%s: %s", call.Kernel, call.FloorUnavailable)
			continue
		}
		t.Logf("device=%s kernel=%s work=%+v launches=%d ms=%g floor=%+v", call.Device, call.Kernel, call.Work, call.Launches, call.Milliseconds, *call.Floor)
		w := call.Work
		packed = packed || w.Bytes == 64*29*(4+2) && w.DType == "f32" && w.Output == "bf16" && call.Floor.Kind == "copy"
		projected = projected || w == productWork(37, 29, 64, 37, dtype.BF16, dtype.F32) && call.Floor.Kind == "tensor-core product"
	}
	if !packed || !projected {
		t.Fatalf("missing measured activation copy (%v) or product (%v)", packed, projected)
	}
}
