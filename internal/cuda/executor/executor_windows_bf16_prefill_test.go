package executor

import (
	"context"
	"testing"

	"overgo/internal/cuda/driver"
	cudatest "overgo/internal/cuda/testutil"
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
	storage, err := quant.Quantize(dtype.BF16, leftValue.Data)
	testcheck.NoError(t, err)
	dequantized, err := quant.Dequantize(dtype.BF16, storage, uint64(len(leftValue.Data)))
	testcheck.NoError(t, err)
	checkResidentMulMat(t, dtype.BF16, leftShape, storage, dequantized)
}

func TestExecutorBF16GetRowsMatchesReference(t *testing.T) {
	cudatest.Require(t)
	shape := tensor.MustShape(8, 4)
	value := patternedValue(shape, 11, 0.03, -0.1)
	storage, err := quant.Quantize(dtype.BF16, value.Data)
	testcheck.NoError(t, err)
	dequantized, err := quant.Dequantize(dtype.BF16, storage, uint64(len(value.Data)))
	testcheck.NoError(t, err)
	builder := tensor.NewBuilder()
	table := builder.Input("table", dtype.BF16, shape)
	rows := builder.GetRows(table, []uint32{3, 1})
	worker := newFixtureWorker(t)
	pointer := copyFixtureDeviceBytes(t, worker, storage)
	cuda := newFixtureExecutorWithWorker(t, worker)
	got, err := cuda.executeWithDeviceFeeds(
		context.WithoutCancel(t.Context()), []*tensor.Tensor{rows}, nil,
		map[*tensor.Tensor]driver.DevicePtr{table: pointer},
	)
	testcheck.NoError(t, err)
	want := append([]float32(nil), dequantized[24:32]...)
	want = append(want, dequantized[8:16]...)
	compare(t, got[rows].Data, want, accuracyExact)
}

func TestExecutorBF16TensorCoreMulMatMatchesRoundedReference(t *testing.T) {
	cudatest.Require(t)
	leftShape, rightShape := tensor.MustShape(64, 37), tensor.MustShape(64, 29)
	leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
	rightValue := patternedValue(rightShape, 7, 0.05, 0.02)
	leftStorage, err := quant.Quantize(dtype.BF16, leftValue.Data)
	testcheck.NoError(t, err)
	leftRounded, err := quant.Dequantize(dtype.BF16, leftStorage, uint64(len(leftValue.Data)))
	testcheck.NoError(t, err)
	rightStorage, err := quant.Quantize(dtype.BF16, rightValue.Data)
	testcheck.NoError(t, err)
	rightRounded, err := quant.Dequantize(dtype.BF16, rightStorage, uint64(len(rightValue.Data)))
	testcheck.NoError(t, err)

	referenceBuilder := tensor.NewBuilder()
	referenceLeft := referenceBuilder.Input("left", dtype.F32, leftShape)
	referenceRight := referenceBuilder.Input("right", dtype.F32, rightShape)
	referenceOutput := referenceBuilder.MulMat(referenceLeft, referenceRight)
	want, err := reference.Execute(
		[]*tensor.Tensor{referenceOutput},
		map[*tensor.Tensor]reference.Value{
			referenceLeft:  {Shape: leftShape, Data: leftRounded},
			referenceRight: {Shape: rightShape, Data: rightRounded},
		},
	)
	testcheck.NoError(t, err)

	builder := tensor.NewBuilder()
	left := builder.Input("left", dtype.BF16, leftShape)
	right := builder.Input("right", dtype.F32, rightShape)
	output := builder.MulMatWithCompute(left, right, tensor.MulMatComputeBF16TensorCore)
	worker := newFixtureWorker(t)
	pointer := copyFixtureDeviceBytes(t, worker, leftStorage)
	cuda := newFixtureExecutorWithWorker(t, worker)
	got, err := cuda.executeWithDeviceFeeds(
		context.WithoutCancel(t.Context()), []*tensor.Tensor{output},
		map[*tensor.Tensor]reference.Value{right: rightValue},
		map[*tensor.Tensor]driver.DevicePtr{left: pointer},
	)
	testcheck.NoError(t, err)
	compare(t, got[output].Data, want[referenceOutput].Data, accuracyProjection)
}
