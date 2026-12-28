package executor

import (
	"testing"

	"overgo/internal/cuda/cublas"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor/dtype"
)

// A three-column decode must not borrow the floor of a BF16 by BF16
// projection of the same shape. Its activation is still F32.
func TestLaunchFloorsUseSubmittedWork(t *testing.T) {
	t.Parallel()
	inner, rows, columns := uint32(128), uint32(64), uint32(3)
	args := []any{nil, nil, nil, &inner, &rows, &columns}
	decode := kernelWork(kernelMulMatBf16F32, args)
	if decode.RightDType != "f32" || decode.DType != "bf16" || decode.Columns != columns {
		t.Fatalf("lost decode work %+v", decode)
	}
	if _, err := productFloor(decode); err == nil {
		t.Fatal("assigned a homogeneous product floor to mixed operands")
	}
	chunk := productWork(rows, columns, inner, 2*rows, dtype.BF16, dtype.F32)
	product, err := productFloor(chunk)
	if err != nil || chunk.Stride != 2*rows || product.input != cublas.DataBF16 || product.output != cublas.DataF32 || product.compute != cublas.ComputeF32 {
		t.Fatalf("staged product %+v: %+v, %v", chunk, product, err)
	}
	pack := kernelWork(kernelF32ToBf16, []any{nil, nil, &inner})
	if pack.Bytes != 128*(4+2) || pack.DType != "f32" || pack.Output != "bf16" || pack.Inner != 0 {
		t.Fatalf("pack traffic %+v", pack)
	}
	if add := kernelWork(kernelAddF32, []any{nil, nil, nil, &rows}); add.Bytes != 64*3*4 {
		t.Fatalf("addition traffic %+v", add)
	}
	if unknown := kernelWork(kernelAttentionF32, args); unknown != (processmeasure.LaunchWork{}) {
		t.Fatalf("invented a floor from an unrelated count: %+v", unknown)
	}
}
