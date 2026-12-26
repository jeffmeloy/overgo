package executor

import (
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// H3's denoisers and video decoder rotate two equal spans of each head
// with shared per-token tables. Keep the suffix and the separate F32 or
// BF16 product roundings. Leave a chain alone if another output needs a part.
func applyPartialRotaryRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpConcat || node.Shape.Rank != 3 || node.Type != dtype.F32 || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		chain := roundedChain{context: context, ok: true}
		pair, tail := chain.operand(node, 0), chain.operand(node, 1)
		left, right := chain.operand(pair, 0), chain.operand(pair, 1)
		ac, neg := chain.operand(left, 0), chain.operand(left, 1)
		as, bc := chain.operand(right, 0), chain.operand(right, 1)
		bs := chain.operand(neg, 0)
		// Realita rounds each product before adding. Require the same
		// precision on all four products and leave the final round intact.
		rounded := chain.ok && ac.Op == tensor.OpBF16Round
		if rounded {
			ac, bs = chain.rounded(ac, tensor.OpMultiply), chain.rounded(bs, tensor.OpMultiply)
			as, bc = chain.rounded(as, tensor.OpMultiply), chain.rounded(bc, tensor.OpMultiply)
		}
		if !chain.ok || pair.Op != tensor.OpConcat || node.Attrs.(tensor.ConcatAttributes).Axis != 0 || pair.Attrs.(tensor.ConcatAttributes).Axis != 0 ||
			left.Op != tensor.OpAdd || right.Op != tensor.OpAdd || ac.Op != tensor.OpMultiply || bs.Op != tensor.OpMultiply || as.Op != tensor.OpMultiply || bc.Op != tensor.OpMultiply {
			continue
		}
		for _, op := range []*tensor.Tensor{left, right, ac, bs, as, bc} {
			if _, native := op.Attrs.(tensor.NativeMathAttributes); native {
				chain.ok = false
			}
		}
		if scale, ok := scaleFactorFor(neg); !chain.ok || !ok || scale != -tensor.UnitScale {
			continue
		}
		a, cos := ac.Inputs[0], ac.Inputs[1]
		b, sin := bs.Inputs[0], bs.Inputs[1]
		if as.Inputs[0] != a || as.Inputs[1] != sin || bc.Inputs[0] != b || bc.Inputs[1] != cos ||
			!context.fusableIntermediate(a, 2) || !context.fusableIntermediate(b, 2) {
			continue
		}
		if compiled.fusions[a] != nil || compiled.fusions[b] != nil || a.Op != tensor.OpReshape || b.Op != tensor.OpReshape || tail.Op != tensor.OpReshape {
			continue
		}
		width, heads, tokens := node.Shape.Dims[0], node.Shape.Dims[1], node.Shape.Dims[2]
		pairs := a.Shape.Dims[0]
		if pairs == 0 || 2*pairs >= width || !cos.Shape.Equal(tensor.MustShape(pairs, 1, tokens)) || !sin.Shape.Equal(cos.Shape) || cos.Type != dtype.F32 || sin.Type != dtype.F32 {
			continue
		}
		var source *tensor.Tensor
		for i, part := range []*tensor.Tensor{a, b, tail} {
			slice := chain.operand(part, 0)
			count := pairs
			if i == 2 {
				count = width - 2*pairs
			}
			if !chain.ok || slice.Op != tensor.OpGroupSlice || !part.Shape.Equal(tensor.MustShape(count, heads, tokens)) ||
				slice.Attrs.(tensor.GroupSliceAttributes) != (tensor.GroupSliceAttributes{Offset: uint64(i) * pairs, Width: count, Groups: 1, Stride: count}) ||
				source != nil && source != slice.Inputs[0] {
				chain.ok = false
				break
			}
			source = slice.Inputs[0]
		}
		if !chain.ok || source.Type != dtype.F32 || !source.Shape.Equal(node.Shape) {
			continue
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionPartialRotary, operands: []*tensor.Tensor{source, cos, sin}, roundProducts: rounded})
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, part := range append(chain.parts, a, b) {
			compiled.skipped[part] = struct{}{}
		}
	}
}
