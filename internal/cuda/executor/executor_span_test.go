//go:build cudatest

package executor

import (
	"testing"

	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// TestExecutorSpanColumns pins the span kernel contract: up to eight
// input columns ride the q8-input integer kernels in one launch, one
// weight read serving every column, at the documented int8-activation
// tolerance; per-column greedy selection stays exact; and a ninth column
// opens a second span launch on the same path rather than falling back
// to the per-column float kernel.
func TestExecutorSpanColumns(t *testing.T) {
	for _, storageType := range []dtype.Type{dtype.Q8_0, dtype.Q4K, dtype.Q5K, dtype.Q6K} {
		t.Run(storageType.String(), func(t *testing.T) {
			leftShape := tensor.MustShape(512, 19)
			leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
			storage := testcheck.Must(quant.Quantize(storageType, leftValue.Data))(t)
			dequantized := testcheck.Must(quant.Dequantize(storageType, storage, uint64(len(leftValue.Data))))(t)
			const inputQuantizedDecodeTolerance = 8e-2
			for _, testCase := range []residentProjectionCase{
				{name: "span2", rightRows: 2, tolerance: inputQuantizedDecodeTolerance},
				{name: "span5", rightRows: 5, tolerance: inputQuantizedDecodeTolerance},
				{name: "span8", rightRows: 8, tolerance: inputQuantizedDecodeTolerance},
				{name: "span8-greedy", rightRows: 8, selectTopK: true, tolerance: accuracyExact},
				{name: "span9", rightRows: 9, tolerance: inputQuantizedDecodeTolerance},
			} {
				t.Run(testCase.name, func(t *testing.T) {
					rightShape := tensor.MustShape(leftShape.Slice()[0], testCase.rightRows)
					rightValue := patternedValue(rightShape, 7, 0.05, 0.02)
					checkResidentBinaryGraph(
						t, storageType, leftShape, storage, dequantized, rightValue,
						func(builder *tensor.Builder, left, right *tensor.Tensor) *tensor.Tensor {
							output := builder.MulMatWithCompute(left, right, tensor.MulMatComputeNativeTensorCore)
							if testCase.selectTopK {
								return builder.TopK(output, 1)
							}
							return output
						},
						testCase.tolerance,
					)
				})
			}
		})
	}
}

// TestExactQuantizedProductsKeepFloatInputs puts a small activation beside a
// unit one in the same block. Q8 rounds it away. The two nonzero products are
// power-of-two scalings of the decoded weights, so even their sum needs only
// one rounding in both the host and device orders.
func TestExactQuantizedProductsKeepFloatInputs(t *testing.T) {
	const width = 256
	for _, kind := range []dtype.Type{dtype.Q8_0, dtype.Q4K, dtype.Q5K, dtype.Q6K} {
		t.Run(kind.String(), func(t *testing.T) {
			shape := tensor.MustShape(width, 3)
			weights := patternedValue(shape, 11, 0.03, -0.1)
			raw := testcheck.Must(quant.Quantize(kind, weights.Data))(t)
			values := testcheck.Must(quant.Dequantize(kind, raw, uint64(len(weights.Data))))(t)
			for _, columns := range []uint64{1, q8InputSpanColumns + 1, uint64(quantStagedColumnFloor)} {
				input := reference.Value{Shape: tensor.MustShape(width, columns), Data: make([]float32, width*columns)}
				for i := range columns {
					input.Data[i*width], input.Data[i*width+1] = 1, 1.0/1024
				}
				checkResidentBinaryGraph(t, kind, shape, raw, values, input,
					func(b *tensor.Builder, left, right *tensor.Tensor) *tensor.Tensor {
						return b.MulMatWithCompute(left, right, tensor.MulMatComputeExact)
					}, accuracyExact)
			}
		})
	}
}
