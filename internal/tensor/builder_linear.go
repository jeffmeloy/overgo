package tensor

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/hostmath"
	"overgo/internal/tensor/dtype"
)

// RepeatHeads: broadcasts single head in [width,1,tokens] tensor across
// requested head count without changing token ordering
func (b *Builder) RepeatHeads(input *Tensor, heads uint32) *Tensor {
	if b.err != nil {
		return nil
	}
	if input == nil || input.Type != dtype.F32 || input.Shape.Rank != 3 ||
		input.Shape.Dims[1] != 1 || heads == 0 {
		b.setError(errors.New("RepeatHeads requires rank-3 F32 [width,1,tokens] input and positive heads"))
		return nil
	}
	shape, err := NewShape(input.Shape.Dims[0], uint64(heads), input.Shape.Dims[2])
	if err != nil {
		b.setError(err)
		return nil
	}
	return b.add("", dtype.F32, shape, OpRepeatHeads, []*Tensor{input}, RepeatHeadsAttributes{Heads: heads})
}

// SwiGLU: computes SiLU(gate) * up
func (b *Builder) SwiGLU(gate, up *Tensor) *Tensor {
	return b.Multiply(b.SiLU(gate), up)
}

// GEGLU: computes GELU(gate) * up
func (b *Builder) GEGLU(gate, up *Tensor) *Tensor {
	return b.Multiply(b.GELU(gate), up)
}

func (b *Builder) QuickGELU(input *Tensor) *Tensor {
	return b.Multiply(input, b.Sigmoid(b.Scale(input, hostmath.QuickGELUScale)))
}

// ReGLU: ReLU(gate) * up
func (b *Builder) ReGLU(gate, up *Tensor) *Tensor {
	return b.Multiply(b.ReLU(gate), up)
}

// GELUTanhExact: exact float32 tanh GELU composed from elementwise ops.
// OpGELU keeps llama.cpp's fp16-rounded table semantics; diffusion
// transformers need the unrounded PyTorch approximate="tanh" activation.
func (b *Builder) GELUTanhExact(x *Tensor) *Tensor {
	cubic := b.Multiply(b.Multiply(x, x), x)
	inner := b.Scale(b.Add(x, b.Scale(cubic, float32(hostmath.GELUTanhCubicCoefficient))), float32(math.Sqrt(2/math.Pi)))
	half := b.Scale(x, 0.5)
	return b.Add(half, b.Multiply(half, b.Tanh(inner)))
}

// MulMat: follows ggml semantics; Left has shape [K,M], right has shape [K,N],
// and result has shape [M,N]
func (b *Builder) MulMat(left, right *Tensor) *Tensor {
	return b.MulMatWithCompute(left, right, b.mulMatCompute)
}

// SetHostProjectionArithmetic follows the host BF16 graph. It accumulates
// normalization squares in double and rounds inputs of the named matrices
// even when the host materializes their weights in F32. Resident BF16
// decode uses paired dot products. Keep names immutable for this graph.
func (b *Builder) SetHostProjectionArithmetic(names map[string]bool) {
	b.bf16Projections = names
	b.bf16Inputs = make(map[*Tensor]*Tensor)
}

// MulMatWithCompute declares backend arithmetic for one projection.
func (b *Builder) MulMatWithCompute(left, right *Tensor, compute MulMatCompute) *Tensor {
	if b.bf16Projections != nil && left != nil && right != nil && b.bf16Projections[left.Name] {
		rounded := b.bf16Inputs[right]
		if rounded == nil {
			rounded = b.BF16Round(right)
			b.bf16Inputs[right] = rounded
		}
		right = rounded
	}
	result := b.mulMat(left, right, compute)
	if result == nil || left == nil || left.Name == "" {
		return result
	}
	for _, definition := range b.loras[left.Name] {
		if definition.Scale == 0 || definition.Embedding {
			continue
		}
		a := b.loraInput(definition.AName, definition.AShape, definition.AData)
		c := b.loraInput(definition.BName, definition.BShape, definition.BData)
		delta := b.mulMat(c, b.mulMat(a, right, MulMatComputeExact), MulMatComputeExact)
		result = b.Add(result, b.Scale(delta, definition.Scale))
	}
	return result
}

// HalfProduct rounds both F32 operands and the accumulator to binary16.
// Widen the packed result once for the next graph operation.
func (b *Builder) HalfProduct(left, right *Tensor) *Tensor {
	if left == nil || right == nil || left.Type != dtype.F32 || right.Type != dtype.F32 {
		b.setError(errors.New("half product requires two F32 matrices"))
		return nil
	}
	product := b.projection(left, right, MulMatComputeExact, true)
	if product == nil {
		return nil
	}
	rows, cols := product.Shape.Dims[0], product.Shape.Dims[1]
	return b.Reshape(b.GroupSlice(product, 0, rows, 1, rows), rows, cols)
}

// Q8HalfProjection accumulates in F16 and retains its packed output until GroupSlice.
func (b *Builder) Q8HalfProjection(left, right *Tensor) *Tensor {
	if left == nil || right == nil || left.Type != dtype.Q8_0 || right.Type != dtype.F32 || len(b.loras[left.Name]) != 0 {
		b.setError(errors.New("packed half projection requires unadapted Q8_0 and F32 operands"))
		return nil
	}
	return b.projection(left, right, MulMatComputeNativeTensorCore, true)
}

func (b *Builder) mulMat(left, right *Tensor, compute MulMatCompute) *Tensor {
	return b.projection(left, right, compute, false)
}

func (b *Builder) projection(left, right *Tensor, compute MulMatCompute, half bool) *Tensor {
	if b.err != nil {
		return nil
	}
	if left == nil || right == nil {
		b.setError(errors.New("mul_mat input is nil"))
		return nil
	}
	if compute > MulMatComputeMMQ {
		b.setError(fmt.Errorf("mul_mat compute policy %d is invalid", compute))
		return nil
	}
	if left.Type == dtype.I8ConvRot {
		// An int8 ConvRot weight multiplies only as comfy_kitchen's int8_linear does, whatever the graph's policy names
		// for its other projections (moss-int8).
		compute = MulMatComputeExact
	}
	if compute == MulMatComputeBF16TensorCore && (left.Type != dtype.BF16 || right.Type != dtype.F32) {
		b.setError(fmt.Errorf("BF16 tensor-core mul_mat requires BF16 x F32, got %s x %s", left.Type, right.Type))
		return nil
	}
	if compute == MulMatComputeMMQ && ((left.Type != dtype.Q8_0 && left.Type != dtype.Q6K) || right.Type != dtype.F32) {
		compute = MulMatComputeExact
	}
	if compute == MulMatComputeNativeTensorCore && !nativeTensorCoreApplies(left.Type, right.Type) {
		compute = MulMatComputeExact
	}
	if left.Shape.Rank != 2 || right.Shape.Rank != 2 {
		b.setError(errors.New("initial mul_mat implementation requires rank-2 inputs"))
		return nil
	}
	if left.Shape.Dims[0] != right.Shape.Dims[0] {
		b.setError(fmt.Errorf(
			"mul_mat inner dimensions differ: %d and %d",
			left.Shape.Dims[0],
			right.Shape.Dims[0],
		))
		return nil
	}
	outputType := left.Type
	if (left.Type.IsQuantized() || left.Type == dtype.BF16 || left.Type == dtype.F16 ||
		left.Type == dtype.F8E4M3 || left.Type == dtype.I8ConvRot) && right.Type == dtype.F32 {
		outputType = dtype.F32
	} else if left.Type != right.Type {
		b.setError(fmt.Errorf("mul_mat types are unsupported: %s and %s", left.Type, right.Type))
		return nil
	}
	shape, err := NewShape(left.Shape.Dims[1], right.Shape.Dims[1])
	if err != nil {
		b.setError(err)
		return nil
	}
	if half {
		outputType = dtype.F16
	}
	var attributes Attributes
	paired := left.Type == dtype.BF16 && b.bf16Projections[left.Name] && right.Op == OpBF16Round && left.Shape.Dims[0]%64 == 0
	if compute != MulMatComputeExact || paired {
		attributes = MulMatAttributes{
			PairedBF16: paired,
			Compute:    compute,
			StageQ8:    half || compute == MulMatComputeNativeTensorCore && left.Type == dtype.Q8_0 && b.groupedQ8Columns != 0 && right.Shape.Dims[1] == b.groupedQ8Columns,
		}
	}
	return b.add("", outputType, shape, OpMulMat, []*Tensor{left, right}, attributes)
}

// GroupedMulMat: per-group ggml matmul; [K,M,G] x [K,G,N] -> [M,G,N]
func (b *Builder) GroupedMulMat(left, right *Tensor) *Tensor {
	result := b.groupedMulMat(left, right)
	if result == nil || left == nil || left.Name == "" {
		return result
	}
	for _, definition := range b.loras[left.Name] {
		if definition.Scale == 0 || definition.Embedding {
			continue
		}
		a := b.loraInput(definition.AName, definition.AShape, definition.AData)
		c := b.loraInput(definition.BName, definition.BShape, definition.BData)
		delta := b.groupedMulMat(c, b.groupedMulMat(a, right))
		result = b.Add(result, b.Scale(delta, definition.Scale))
	}
	return result
}

func (b *Builder) groupedMulMat(left, right *Tensor) *Tensor {
	if b.err != nil {
		return nil
	}
	if left == nil || right == nil || left.Shape.Rank != 3 || right.Shape.Rank != 3 {
		b.setError(errors.New("grouped_mul_mat requires rank-3 inputs"))
		return nil
	}
	if left.Shape.Dims[0] != right.Shape.Dims[0] || left.Shape.Dims[2] != right.Shape.Dims[1] {
		b.setError(errors.New("grouped_mul_mat inner or group dimensions differ"))
		return nil
	}
	outputType := left.Type
	if left.Type.IsQuantized() && right.Type == dtype.F32 {
		outputType = dtype.F32
	} else if left.Type != right.Type {
		b.setError(fmt.Errorf("grouped_mul_mat types are unsupported: %s and %s", left.Type, right.Type))
		return nil
	}
	shape, err := NewShape(left.Shape.Dims[1], left.Shape.Dims[2], right.Shape.Dims[2])
	if err != nil {
		b.setError(err)
		return nil
	}
	return b.add("", outputType, shape, OpGroupedMulMat, []*Tensor{left, right}, nil)
}

// GetRows gathers vocabulary rows from rank-2 table in ggml layout;
// table shape is [embedding, rows] and result is [embedding, len(rows)]
func (b *Builder) GetRows(table *Tensor, rows []uint32) *Tensor {
	result := b.getRows(table, rows)
	if result == nil || table == nil || table.Name == "" {
		return result
	}
	for _, definition := range b.loras[table.Name] {
		if definition.Scale == 0 || !definition.Embedding {
			continue
		}
		a := b.loraInput(definition.AName, definition.AShape, definition.AData)
		c := b.loraInput(definition.BName, definition.BShape, definition.BData)
		delta := b.mulMat(c, b.getRows(a, rows), MulMatComputeExact)
		result = b.Add(result, b.Scale(delta, definition.Scale))
	}
	return result
}

func (b *Builder) getRows(table *Tensor, rows []uint32) *Tensor {
	if b.err != nil {
		return nil
	}
	if table == nil {
		b.setError(errors.New("get_rows input is nil"))
		return nil
	}
	if table.Shape.Rank != 2 {
		b.setError(errors.New("get_rows table must have rank 2"))
		return nil
	}
	if len(rows) == 0 {
		b.setError(errors.New("get_rows row list is empty"))
		return nil
	}
	for index, row := range rows {
		if uint64(row) >= table.Shape.Dims[1] {
			b.setError(fmt.Errorf("get_rows row %d at index %d exceeds table size %d", row, index, table.Shape.Dims[1]))
			return nil
		}
	}
	shape, err := NewShape(table.Shape.Dims[0], uint64(len(rows)))
	if err != nil {
		b.setError(err)
		return nil
	}
	attributes := GetRowsAttributes{Rows: slices.Clone(rows)}
	outputType := table.Type
	if table.Type != dtype.F32 {
		outputType = dtype.F32
	}
	return b.add("", outputType, shape, OpGetRows, []*Tensor{table}, attributes)
}
