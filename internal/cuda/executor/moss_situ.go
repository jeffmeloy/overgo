package executor

import (
	"math"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
)

// mossSituFusion is a rounded SITU activation's bounds: the scales by each bound's inverse and by the bound, the gate's
// and the hidden value's; and, where its gate and hidden values are the second and first halves of each row of one
// gate-and-up product, its sole operand, the halves' width.
type mossSituFusion struct {
	gateInverse, gateBound, hiddenInverse, hiddenBound float32
	halves                                             uint32
}

// roundedChain walks a chain of rounded operations backward from its last rounding: each step answers the operation a
// BF16 rounding rounds, and every node it passes is read by the next alone, is no output and belongs to no fusion.
type roundedChain struct {
	context *rewriteContext
	parts   []*tensor.Tensor
	ok      bool
}

// claim adds node to the chain's parts where the next node is its only reader and nothing else holds it.
func (c *roundedChain) claim(node *tensor.Tensor) {
	_, retained := c.context.outputSet[node]
	_, skipped := c.context.compiled.skipped[node]
	if node == nil || retained || skipped || c.context.uses[node] != 1 || c.context.compiled.fusions[node] != nil {
		c.ok = false
		return
	}
	c.parts = append(c.parts, node)
}

// rounded answers the operation of op a rounding rounds, claiming the operation.
func (c *roundedChain) rounded(round *tensor.Tensor, op tensor.Op) *tensor.Tensor {
	if !c.ok || round == nil || round.Op != tensor.OpBF16Round || len(round.Inputs) != 1 || round.Inputs[0].Op != op {
		c.ok = false
		return nil
	}
	operation := round.Inputs[0]
	if _, native := operation.Attrs.(tensor.NativeMathAttributes); native {
		c.ok = false
		return nil
	}
	c.claim(operation)
	return operation
}

// operand is input index of operation, claimed as a rounding the chain passes through.
func (c *roundedChain) operand(operation *tensor.Tensor, index int) *tensor.Tensor {
	if !c.ok || operation == nil || index >= len(operation.Inputs) {
		c.ok = false
		return nil
	}
	c.claim(operation.Inputs[index])
	return operation.Inputs[index]
}

// bounded walks bounded(x), a rounded scale of a rounded tanh of a rounded scale of x, from its last rounding, and
// answers x and the two scales.
func (c *roundedChain) bounded(round *tensor.Tensor) (*tensor.Tensor, float32, float32) {
	outer := c.rounded(round, tensor.OpScale)
	tanh := c.rounded(c.operand(outer, 0), tensor.OpTanh)
	inner := c.rounded(c.operand(tanh, 0), tensor.OpScale)
	if !c.ok {
		return nil, 0, 0
	}
	return inner.Inputs[0], inner.Attrs.(tensor.ScaleAttributes).Value, outer.Attrs.(tensor.ScaleAttributes).Value
}

// applyMOSSSituRewrite folds MOSS's rounded SITU activation, bounded(gate) times sigmoid(gate), times bounded(up), each
// operation rounded to BF16 (latentimage rotaryGraph.situ), into one kernel that reads the gate and the hidden values
// once and writes the result once. Its nine launches took 238 ms of a 1.449 s denoising step.
func applyMOSSSituRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if _, skipped := compiled.skipped[node]; skipped || node.Op != tensor.OpBF16Round || len(node.Inputs) != 1 || compiled.fusions[node] != nil {
			continue
		}
		chain := &roundedChain{context: context, ok: true}
		outer := chain.rounded(node, tensor.OpMultiply)
		gated := chain.rounded(chain.operand(outer, 0), tensor.OpMultiply)
		gate, gateInverse, gateBound := chain.bounded(chain.operand(gated, 0))
		sigmoid := chain.rounded(chain.operand(gated, 1), tensor.OpSigmoid)
		up, hiddenInverse, hiddenBound := chain.bounded(chain.operand(outer, 1))
		if !chain.ok || sigmoid.Inputs[0] != gate || !gate.Shape.Equal(node.Shape) || !up.Shape.Equal(node.Shape) {
			continue
		}
		situ := mossSituFusion{gateInverse: gateInverse, gateBound: gateBound, hiddenInverse: hiddenInverse, hiddenBound: hiddenBound}
		operands := []*tensor.Tensor{gate, up}
		if product, width, held := productHalves(context, gate, up); held {
			operands, situ.halves = []*tensor.Tensor{product}, width
			chain.parts = append(chain.parts, gate, gate.Inputs[0], up, up.Inputs[0])
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionMOSSSitu, operands: operands, payload: situ})
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, part := range chain.parts {
			compiled.skipped[part] = struct{}{}
		}
	}
}

// productHalves answers the gate-and-up product whose rows' second and first halves gate and up view, each a reshape of
// a group slice of it that the activation alone reads (the gate's read by its bound and its sigmoid), and the halves'
// width, as MOSS's denoiser splits the product (latentimage rotaryGraph.part), so the activation reads the halves where
// the product holds them instead of each copied apart.
func productHalves(context *rewriteContext, gate, up *tensor.Tensor) (*tensor.Tensor, uint32, bool) {
	viewed := func(node *tensor.Tensor) (*tensor.Tensor, tensor.GroupSliceAttributes) {
		if node.Op != tensor.OpReshape || len(node.Inputs) != 1 || node.Inputs[0].Op != tensor.OpGroupSlice || len(node.Inputs[0].Inputs) != 1 {
			return nil, tensor.GroupSliceAttributes{}
		}
		attributes, _ := node.Inputs[0].Attrs.(tensor.GroupSliceAttributes)
		return node.Inputs[0], attributes
	}
	gateSlice, gateRange := viewed(gate)
	upSlice, upRange := viewed(up)
	if gateSlice == nil || upSlice == nil || gateSlice.Inputs[0] != upSlice.Inputs[0] {
		return nil, 0, false
	}
	product, width := gateSlice.Inputs[0], upRange.Width
	if product.Shape.Rank != 2 || product.Shape.Dims[0] != 2*width || width > math.MaxUint32 ||
		upRange != (tensor.GroupSliceAttributes{Offset: 0, Width: width, Groups: 1, Stride: width}) ||
		gateRange != (tensor.GroupSliceAttributes{Offset: width, Width: width, Groups: 1, Stride: width}) {
		return nil, 0, false
	}
	for node, reads := range map[*tensor.Tensor]int{gate: 2, gateSlice: 1, up: 1, upSlice: 1} {
		_, retained := context.outputSet[node]
		_, skipped := context.compiled.skipped[node]
		if retained || skipped || context.uses[node] != reads || context.compiled.fusions[node] != nil {
			return nil, 0, false
		}
	}
	return product, uint32(width), true
}

// launchMOSSSitu computes a folded SITU activation from its gate and hidden values into its last rounding's output: two
// operands of the output's shape, or one gate-and-up product whose rows' halves they are.
func launchMOSSSitu(state *device.State, functions functionSet, node *tensor.Tensor, fusion *compiledFusion, pointers launchPointerFrame) error {
	situ := fusion.situ()
	packIn, packOut := kernelBool(fusion.packedInput), kernelBool(fusion.packedOutput)
	count := shapeCount32(node.Shape)
	output, width, stride := pointers.output(), count, count
	var gate, up driver.DevicePtr
	if situ.halves != 0 {
		up = pointers.input(0)
		bytes := f32ScalarBytes()
		if fusion.packedInput {
			bytes = bf16ScalarBytes()
		}
		gate, width, stride = up+driver.DevicePtr(bytes*uint64(situ.halves)), situ.halves, 2*situ.halves
	} else {
		gate, up = pointers.input(0), pointers.input(1)
	}
	return launch1DABI(
		state, functions[kernelMossSituBf16RoundF32], count,
		&gate, &up, &output, &situ.gateInverse, &situ.gateBound, &situ.hiddenInverse, &situ.hiddenBound, &width, &stride, &count, &packIn, &packOut,
	)
}

// packRoundedEdges keeps the BF16 bytes of a private edge in its arena
// slot. A retained or shared value still materializes as F32. The SiTU
// halves account for two graph reads but just one fused reader.
func (context *rewriteContext) packRoundedEdges() {
	for _, consumer := range context.compiled.fusions {
		var input *tensor.Tensor
		uses := 1
		want := compiledFusionBF16Linear
		switch consumer.kind {
		case compiledFusionMOSSSitu:
			if consumer.situ().halves == 0 {
				continue
			}
			input, uses = consumer.operands[0], 2
		case compiledFusionGatedAdd:
			input = consumer.operands[1]
		case compiledFusionBF16Linear:
			input, want = consumer.operands[1], compiledFusionMOSSSitu
		default:
			continue
		}
		producer := context.compiled.fusions[input]
		// Biased cuBLASLt plans require their aligned staging operands.
		if producer == nil || producer.kind != want {
			continue
		}
		linear := producer
		if consumer.kind == compiledFusionBF16Linear {
			linear = consumer
		}
		if linear.bf16ProjAdd().addend == nil && context.fusableIntermediate(input, uses) {
			producer.packedOutput, consumer.packedInput = true, true
		}
	}
}
