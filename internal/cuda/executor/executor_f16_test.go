//go:build cudatest

package executor

import (
	"testing"

	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
)

// TestExecutorF16MulMatMatchesReference: native-F16 residency serves matmul
// weights at 2 bytes. Decode (right rows == 1) reads F16 directly via the custom
// warp kernel; prefill (right rows > 1) upconverts the F16 weight to F32 and runs
// SGEMM. Both must match the F16-dequantized F32 reference; the greedy selection
// must be exact.
func TestExecutorF16MulMatMatchesReference(t *testing.T) {
	leftShape := tensor.MustShape(64, 19)
	leftValue := patternedValue(leftShape, 11, 0.03, -0.1)
	storage := testcheck.Must(quant.Quantize(dtype.F16, leftValue.Data))(t)
	dequantized := testcheck.Must(quant.Dequantize(dtype.F16, storage, uint64(len(leftValue.Data))))(t)
	checkResidentMulMat(t, dtype.F16, leftShape, storage, dequantized)
}
