package executor

import (
	"math"
	"slices"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

type weightedRMSFusion struct {
	normalization *tensor.Tensor
	weight        *tensor.Tensor
	addLeft       *tensor.Tensor
	addRight      *tensor.Tensor
	bias          *tensor.Tensor
	// weightRows are the rows of weight: input row r takes weight row r mod weightRows.
	weightRows uint64
}

type activatedGateKind uint32

const (
	activatedGateSiLU activatedGateKind = iota + 1
	activatedGateSigmoid
)

type activatedGateFusion struct {
	gate       *tensor.Tensor
	up         *tensor.Tensor
	activation *tensor.Tensor
	kind       activatedGateKind
}

type weightedRMSGateFusion struct {
	weightedRMSFusion
	gate *tensor.Tensor
	kind activatedGateKind
}

// geluTanhFusion: the exact tanh-GELU elementwise chain
// (x -> half + half*tanh((x + c*x^3)*s), half = h*x) collapsed into one
// kernel pass; scale factors come from the graph's Scale attributes. bias
// non-nil additionally folds the preceding rank-1 broadcast bias add.
type geluTanhFusion struct {
	input            *tensor.Tensor
	bias             *tensor.Tensor
	cubicCoefficient float32
	innerScale       float32
	halfScale        float32
}

// layerNormModulateFusion: LayerNorm with the per-channel modulation
// epilogue folded into its write-back pass. adaptive selects
// n + n*scale + shift (adaptive shift-scale) over n*scale + shift (affine).
type layerNormModulateFusion struct {
	normalization *tensor.Tensor
	scaleVector   *tensor.Tensor
	shiftVector   *tensor.Tensor
	adaptive      bool
	// emitBF16 writes BF16 directly into tensor-core staging when every
	// consumer is a BF16 tensor-core MulMat with no intervening staging write.
	emitBF16 bool
}

// axisRoPEFusion collapses contiguous per-axis normal RoPE partitions
// (GroupSlice -> Reshape -> RoPENormal -> Concat -> Concat) into one pass.
type axisRoPEFusion struct {
	packed           *tensor.Tensor
	channels         [4]uint32
	frequencyBase    float32
	attributeIndexes [4]int
	hasNorm          bool
	hasBias          bool
	normEpsilon      float32
}

// gatedBiasAddFusion collapses residual + (projection + bias) * gate into one
// pass; either bias or gate may be nil.
type gatedBiasAddFusion struct {
	hasBias bool
	hasGate bool
	// GetRows follows its table in the graph, so slot zero denotes a broadcast.
	gateRows, shiftRows int
}

// bf16GeluLinearFusion folds a BF16 tensor-core MulMat, rank-1 bias, and
// tanh-GELU into one cuBLASLt GELU+bias product writing BF16 directly into
// tensor-core staging for the immediately following BF16 tensor-core MulMat.
type bf16GeluLinearFusion struct {
	projection *tensor.Tensor
	bias       *tensor.Tensor
}

// streamSumFusion: a token's streams, consecutive slices of width values of
// values, summed in stream order and scaled, in one pass; gate, where set,
// is an activated gate of kind folded into each value.
type streamSumFusion struct {
	gate, values   *tensor.Tensor
	kind           activatedGateKind
	width, streams uint64
	scale          float32
}

// scaledActivationFusion: the SiLU or sigmoid of input times scale, in one
// pass.
type scaledActivationFusion struct {
	input *tensor.Tensor
	kind  activatedGateKind
	scale float32
}

// streamCombineFusion: residual + current*gate, current a token's row
// repeated over its streams and gate one value a stream and token, in one
// pass; scaled folds outer*sigmoid(inner*gate) into the gate.
type streamCombineFusion struct {
	residual, current, gate *tensor.Tensor
	scaled                  bool
	inner, outer            float32
}

// bf16ProjAddFusion: one-token BF16 matvec with the residual add folded into
// the epilogue.
type bf16ProjAddFusion struct {
	projection *tensor.Tensor
	addend     *tensor.Tensor
}

// bf16GateFusion: one-token BF16 gate/up matvec pair with the activation
// product folded into the epilogue.
type bf16GateFusion struct {
	gate *tensor.Tensor
	up   *tensor.Tensor
	kind activatedGateKind
}

// ropeAppendFusion: rope_normal rotated directly into its cache-append slot.
type ropeAppendFusion struct {
	rope           *tensor.Tensor
	attributeIndex int
}

// bf16AppendFusion: one-token BF16 matvec written directly into its
// cache-append slot.
type bf16AppendFusion struct {
	projection *tensor.Tensor
}

// bf16AttentionFusion: Attention(BF16Round(q), BF16Round(k), BF16Round(v))
// collapsed into the tensor-core attention kernel. The kernel rounds
// the pre-round F32 inputs on stage-in (round-to-nearest-even, identical to
// the elided bf16_round launches), accumulates products in F32, and keeps
// the online softmax exact F32; probabilities round to BF16 for the value
// product (declared kernel semantics, measured by the differential fixture).
type bf16AttentionFusion struct {
	query, key, value, keyBias, valueBias, addInput *tensor.Tensor
	stagedTarget                                    *tensor.Tensor
	scale                                           float32
	native                                          bool
	// registers takes the kernel that keeps the scores in registers (tensor.AttentionAttributes.ScoresInRegisters).
	registers bool
	causal    bool
	window    uint32
	// int8 takes comfy_kitchen's int8 attention (tensor.AttentionAttributes.Int8), reading the pre-round heads, which its
	// kernels round to BF16 as they read them.
	int8     bool
	emitBF16 bool
}

type rewriteContext struct {
	compiled   *CompiledGraph
	order      []*tensor.Tensor
	uses       map[*tensor.Tensor]int
	consumers  map[*tensor.Tensor][]*tensor.Tensor
	outputSet  map[*tensor.Tensor]struct{}
	dependency map[*tensor.Tensor][]*tensor.Tensor
}

type graphRewrite struct {
	name   string
	needs  []tensor.Op
	weight dtype.Type // Nonzero requires a MulMat with this weight type.
	apply  func(*rewriteContext)
}

func (c *CompiledGraph) setFusion(node *tensor.Tensor, fusion *compiledFusion) {
	if c.fusions == nil {
		c.fusions = make(map[*tensor.Tensor]*compiledFusion)
	}
	c.fusions[node] = fusion
}

func (c *CompiledGraph) hasFusion(node *tensor.Tensor, kinds ...compiledFusionKind) bool {
	fusion := c.fusions[node]
	if fusion == nil {
		return false
	}
	return slices.Contains(kinds, fusion.kind)
}

var graphRewriteCatalog = [...]graphRewrite{
	{name: "bf16-linear", weight: dtype.BF16, needs: []tensor.Op{tensor.OpBF16Round}, apply: applyBF16LinearRewrite},
	{name: "weighted-rms", needs: []tensor.Op{tensor.OpMultiply, tensor.OpRMSNorm}, apply: applyWeightedRMSRewrite},
	{name: "activated-gate", needs: []tensor.Op{tensor.OpMultiply}, apply: applyActivatedGateRewrite},
	{name: "stream-sum", needs: []tensor.Op{tensor.OpScale, tensor.OpAdd, tensor.OpGroupSlice}, apply: applyStreamSumRewrite},
	{name: "stream-combine", needs: []tensor.Op{tensor.OpAdd, tensor.OpMultiply}, apply: applyStreamCombineRewrite},
	{name: "scaled-activation", needs: []tensor.Op{tensor.OpScale}, apply: applyScaledActivationRewrite},
	{name: "q8-pair", weight: dtype.Q8_0, needs: []tensor.Op{tensor.OpMultiply}, apply: applyQ8PairRewrite},
	{name: "q8-gated-add", weight: dtype.Q8_0, needs: []tensor.Op{tensor.OpAdd, tensor.OpSigmoid, tensor.OpMultiply}, apply: applyQ8GatedAddRewrite},
	{name: "gelu-tanh", needs: []tensor.Op{tensor.OpAdd, tensor.OpTanh, tensor.OpScale}, apply: applyGELUTanhRewrite},
	{name: "bf16-gelu-linear", weight: dtype.BF16, needs: []tensor.Op{tensor.OpBF16Round, tensor.OpTanh}, apply: applyBF16GeluLinearRewrite},
	{name: "layer-norm-modulate", needs: []tensor.Op{tensor.OpAdd, tensor.OpLayerNorm}, apply: applyLayerNormModulateRewrite},
	{name: "axis-rope", needs: []tensor.Op{tensor.OpConcat, tensor.OpRoPENormal}, apply: applyAxisRoPERewrite},
	{name: "spatial-silu", needs: []tensor.Op{tensor.OpConv2D, tensor.OpGroupNorm, tensor.OpSiLU}, apply: applySpatialSiLURewrite},
	{name: "partial-rotary", needs: []tensor.Op{tensor.OpConcat, tensor.OpMultiply, tensor.OpAdd}, apply: applyPartialRotaryRewrite},
	{name: "cache-rows", needs: []tensor.Op{tensor.OpGetRows, tensor.OpConcat}, apply: applyCacheRowsRewrite},
	{name: "gated-bias-add", needs: []tensor.Op{tensor.OpAdd}, apply: applyGatedBiasAddRewrite},
	{name: "q8-emission", weight: dtype.Q8_0, apply: applyQ8EmissionRewrite},
	{name: "q8-argmax", weight: dtype.Q8_0, needs: []tensor.Op{tensor.OpTopK}, apply: applyQ8ArgmaxRewrite},
	{name: "bf16-gate", weight: dtype.BF16, needs: []tensor.Op{tensor.OpMultiply}, apply: applyBF16GateRewrite},
	{name: "bf16-projection-add", weight: dtype.BF16, needs: []tensor.Op{tensor.OpAdd}, apply: applyBF16ProjAddRewrite},
	{name: "rope-append", needs: []tensor.Op{tensor.OpCacheAppend}, apply: applyRopeAppendRewrite},
	{name: "bf16-append", weight: dtype.BF16, needs: []tensor.Op{tensor.OpCacheAppend}, apply: applyBF16AppendRewrite},
	{name: "bf16-attention", needs: []tensor.Op{tensor.OpAttention, tensor.OpBF16Round}, apply: applyBF16AttentionRewrite},
	{name: "bf16-stage-emit", weight: dtype.BF16, apply: applyBF16StageEmitRewrite},
	{name: "bf16-argmax", weight: dtype.BF16, needs: []tensor.Op{tensor.OpTopK}, apply: applyBF16ArgmaxRewrite},
	{name: "moss-situ", needs: []tensor.Op{tensor.OpBF16Round, tensor.OpMultiply}, apply: applyMOSSSituRewrite},
	{name: "moss-rotary", needs: []tensor.Op{tensor.OpBF16Round, tensor.OpConcat, tensor.OpMultiply}, apply: applyMOSSRotaryRewrite},
	{name: "moss-norm", needs: []tensor.Op{tensor.OpBF16Round, tensor.OpRMSNorm}, apply: applyMOSSNormRewrite},
	{name: "moss-norm-rotary", needs: []tensor.Op{tensor.OpBF16Round, tensor.OpRMSNorm, tensor.OpConcat}, apply: applyMOSSNormRotaryRewrite},
	{name: "gated-add", needs: []tensor.Op{tensor.OpBF16Round, tensor.OpAdd}, apply: applyGatedAddRewrite},
	{name: "int8-prologue", weight: dtype.I8ConvRot, apply: applyInt8PrologueRewrite},
	{name: "int8-gated-add", weight: dtype.I8ConvRot, needs: []tensor.Op{tensor.OpBF16Round, tensor.OpAdd}, apply: applyInt8GatedAddRewrite},
	{name: "int8-norm-rotary", weight: dtype.I8ConvRot, needs: []tensor.Op{tensor.OpBF16Round, tensor.OpRMSNorm, tensor.OpConcat}, apply: applyInt8NormRotaryRewrite},
	// Last, so a rounding another rewrite reads keeps to it.
	{name: "rounded-elementwise", needs: []tensor.Op{tensor.OpBF16Round}, apply: applyRoundedElementwiseRewrite},
}

// applyBF16LinearRewrite preserves explicitly rounded BF16 product storage and optional bias epilogues.
func applyBF16LinearRewrite(context *rewriteContext) {
	for _, node := range context.order {
		if _, native := node.Attrs.(tensor.NativeBF16Attributes); node.Op != tensor.OpBF16Round || !native {
			continue
		}
		product := node.Inputs[0]
		parts := []*tensor.Tensor{product}
		var bias *tensor.Tensor
		if product.Op == tensor.OpAdd {
			product, bias = product.Inputs[0], product.Inputs[1]
			if product.Op != tensor.OpMulMat {
				product, bias = bias, product
			}
			parts = append(parts, product)
		}
		if !tensorCoreMulMat(product) || product.Op != tensor.OpMulMat || product.Inputs[0].Type != dtype.BF16 {
			continue
		}
		if bias != nil && (bias.Op != tensor.OpBF16Round || bias.Shape.Rank != 1 || bias.Shape.Dims[0] != product.Shape.Dims[0]) {
			continue
		}
		eligible := true
		for _, part := range parts {
			_, retained := context.outputSet[part]
			_, skipped := context.compiled.skipped[part]
			if retained || skipped || context.uses[part] != 1 {
				eligible = false
			}
		}
		if !eligible {
			continue
		}
		compiled := context.compiled
		operands := slices.Clone(product.Inputs)
		if bias != nil {
			operands = append(operands, bias)
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionBF16Linear, operands: operands, payload: bf16ProjAddFusion{projection: product, addend: bias}})
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, part := range parts {
			compiled.skipped[part] = struct{}{}
		}
	}
}

func compileGraphRewrites(
	compiled *CompiledGraph,
	order []*tensor.Tensor,
	uses map[*tensor.Tensor]int,
	consumers map[*tensor.Tensor][]*tensor.Tensor,
	outputSet map[*tensor.Tensor]struct{},
) map[*tensor.Tensor][]*tensor.Tensor {
	context := &rewriteContext{
		compiled:   compiled,
		order:      order,
		uses:       uses,
		consumers:  consumers,
		outputSet:  outputSet,
		dependency: make(map[*tensor.Tensor][]*tensor.Tensor),
	}
	// Rewrites fold nodes, never introduce operations. A missing input
	// therefore rules out a pass even after earlier passes have run.
	ops := make(map[tensor.Op]bool)
	weights := make(map[dtype.Type]bool)
	for _, node := range order {
		ops[node.Op] = true
		if node.Op == tensor.OpMulMat {
			weights[node.Inputs[0].Type] = true
		}
	}
passes:
	for _, rewrite := range graphRewriteCatalog {
		if rewrite.weight != 0 && !weights[rewrite.weight] {
			continue
		}
		for _, op := range rewrite.needs {
			if !ops[op] {
				continue passes
			}
		}
		rewrite.apply(context)
	}
	context.packRoundedEdges()
	context.stagePackedFeeds()
	context.foldSummedHeads()
	context.compileDependencies()
	return context.dependency
}

// A private SwiGLU followed immediately by a half projection can write
// its rounded result straight into the activation end of GEMM staging.
// A shared or retained feed still exposes the original F32 result.
func (context *rewriteContext) stagePackedFeeds() {
	c := context.compiled
	var previous *tensor.Tensor
	for _, node := range context.order {
		if _, skipped := c.skipped[node]; skipped || node.Op == tensor.OpInput {
			continue
		}
		feed := previous
		previous = node
		if node.Type != dtype.F16 || !quantStagedMulMat(node) || node.Inputs[1] != feed ||
			c.fusions[node] != nil || !context.fusableIntermediate(feed, 1) {
			continue
		}
		f := c.fusions[feed]
		if f == nil || f.kind != compiledFusionPackedFeed || f.operands[0].Type != dtype.F16 {
			continue
		}
		if _, gate := f.payload.(activatedGateFusion); !gate {
			continue
		}
		f.packedOutput = true
		if c.stagedOnly == nil {
			c.stagedOnly = make(map[*tensor.Tensor]struct{})
		}
		c.stagedOnly[feed] = struct{}{}
	}
}

// Resolve all three readers after the other rewrites. The denoiser
// adds an adapter per token and the decoder adds the same bias to each.
func (context *rewriteContext) foldSummedHeads() {
	c := context.compiled
sums:
	for _, sum := range context.order {
		if sum.Op != tensor.OpAdd || sum.Type != dtype.F32 || !context.fusableIntermediate(sum, 3) || c.fusions[sum] != nil ||
			sum.Shape.Dims[0] > math.MaxUint32 || sum.Inputs[0].Type != dtype.F32 || sum.Inputs[1].Type != dtype.F32 ||
			!sum.Inputs[0].Shape.Equal(sum.Shape) {
			continue
		}
		width := uint64(128)
		if !sum.Inputs[1].Shape.Equal(sum.Shape) {
			if sum.Inputs[1].Shape.Rank != 1 || sum.Inputs[1].Shape.Dims[0] != sum.Shape.Dims[0] {
				continue
			}
			width = 64
		}
		var heads [3]*tensor.Tensor
		for i, part := range context.consumers[sum] {
			layout, ok := part.Attrs.(tensor.GroupSliceAttributes)
			if !ok || part.Op != tensor.OpGroupSlice || part.Type != dtype.F32 || layout.Width != width || layout.Stride > math.MaxUint32 || c.fusions[part] != nil {
				continue sums
			}
			heads[i] = part
			if _, skipped := c.skipped[part]; skipped {
				if width != 128 {
					continue sums
				}
				norms := context.consumers[part]
				if len(norms) != 1 || len(context.consumers[norms[0]]) != 1 {
					continue sums
				}
				head := context.consumers[norms[0]][0]
				if _, elided := c.skipped[head]; elided || !c.hasFusion(head, compiledFusionPackedHeads) || c.fusions[head].weightedRMS().normalization != norms[0] {
					continue sums
				}
				heads[i] = head
			} else if width == 64 && context.fusableIntermediate(part, 1) {
				norm := context.consumers[part][0]
				attr, ok := norm.Attrs.(tensor.RMSNormAttributes)
				if _, skipped := c.skipped[norm]; !skipped && norm.Op == tensor.OpRMSNorm && ok && attr.Epsilon > 0 &&
					!attr.Native && !attr.NativeMean && !attr.DoubleSum && !attr.MMQ && c.fusions[norm] == nil {
					heads[i] = norm
				}
			}
		}
		for _, head := range heads {
			if head.Op == tensor.OpRMSNorm {
				skip(c, head.Inputs)
				c.setFusion(head, &compiledFusion{kind: compiledFusionPackedHeads, operands: sum.Inputs, payload: weightedRMSFusion{normalization: head}})
			} else if head.Op == tensor.OpGroupSlice {
				c.setFusion(head, &compiledFusion{kind: compiledFusionPackedHeads, operands: sum.Inputs, payload: weightedRMSFusion{}})
			} else {
				f := c.fusions[head]
				f.operands = []*tensor.Tensor{sum.Inputs[0], f.weightedRMS().weight, sum.Inputs[1]}
			}
		}
		skip(c, []*tensor.Tensor{sum})
	}
}

func applyWeightedRMSRewrite(context *rewriteContext) {
	for _, node := range context.order {
		if node.Op != tensor.OpMultiply || len(node.Inputs) != 2 {
			continue
		}
		normalization, weight := node.Inputs[0], node.Inputs[1]
		if normalization.Op != tensor.OpRMSNorm {
			normalization, weight = weight, normalization
		}
		if normalization.Op != tensor.OpRMSNorm || context.uses[normalization] != 1 {
			continue
		}
		if attributes := normalization.Attrs.(tensor.RMSNormAttributes); attributes.Native || attributes.NativeMean || attributes.DoubleSum {
			continue
		}
		weightRows, compatible := rmsWeightRows(normalization, weight)
		if _, retained := context.outputSet[normalization]; retained ||
			!compatible {
			continue
		}
		compiled := context.compiled
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		fusion := weightedRMSFusion{normalization: normalization, weight: weight, weightRows: weightRows}
		operands := []*tensor.Tensor{fusion.normalization.Inputs[0], fusion.weight}
		kind := compiledFusionWeightedRMS
		// A query or key head needs only its own span of the projection.
		// Keep a shared slice, and leave MMQ's reduction order alone.
		if part := operands[0]; part.Op == tensor.OpGroupSlice && part.Type == dtype.F32 && weightRows == 1 &&
			!normalization.Attrs.(tensor.RMSNormAttributes).MMQ && context.fusableIntermediate(part, 1) {
			layout := part.Attrs.(tensor.GroupSliceAttributes)
			if layout.Width == 128 && layout.Stride <= math.MaxUint32 && part.Inputs[0].Shape.Dims[0] <= math.MaxUint32 {
				kind = compiledFusionPackedHeads
				operands[0] = part.Inputs[0]
				compiled.skipped[part] = struct{}{}
			}
		}
		if source := normalization.Inputs[0]; weightRows == 1 && source.Op == tensor.OpAdd && context.uses[source] == 1 {
			if _, retained := context.outputSet[source]; !retained {
				if source.Inputs[0].Shape.Equal(source.Shape) && source.Inputs[1].Shape.Equal(source.Shape) {
					fusion.addLeft, fusion.addRight = source.Inputs[0], source.Inputs[1]
					operands = append(operands, fusion.addLeft, fusion.addRight)
					compiled.skipped[source] = struct{}{}
				} else {
					in, bias := source.Inputs[0], source.Inputs[1]
					if !in.Shape.Equal(source.Shape) {
						in, bias = bias, in
					}
					if in.Shape.Equal(source.Shape) && modulationVectorFor(source, bias) {
						fusion.bias = bias
						operands = []*tensor.Tensor{in, fusion.weight, bias}
						compiled.skipped[source] = struct{}{}
					}
				}
			}
		}
		compiled.setFusion(node, &compiledFusion{kind: kind, operands: operands, payload: fusion})
		compiled.skipped[normalization] = struct{}{}
	}
}

func applyActivatedGateRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpMultiply || len(node.Inputs) != 2 {
			continue
		}
		activation, up := node.Inputs[0], node.Inputs[1]
		if _, native := activation.Attrs.(tensor.NativeMathAttributes); native && activation.Op == tensor.OpSiLU {
			if context.fusableIntermediate(activation, 1) && activation.Shape.Equal(up.Shape) && node.Shape.Equal(up.Shape) {
				gate := activatedGateFusion{gate: activation.Inputs[0], up: up, activation: activation, kind: activatedGateSiLU}
				foldPackedFeed(context, node, &compiledFusion{operands: []*tensor.Tensor{gate.gate, up}, payload: gate}, 1)
			}
			continue
		}
		kind, ok := activatedGateKindFor(activation)
		if !ok {
			activation, up = up, activation
			kind, ok = activatedGateKindFor(activation)
		}
		if !ok || context.uses[activation] != 1 ||
			!activation.Shape.Equal(up.Shape) || !node.Shape.Equal(up.Shape) {
			continue
		}
		if _, retained := context.outputSet[activation]; retained {
			continue
		}
		if prior := compiled.fusions[up]; prior != nil && prior.kind == compiledFusionWeightedRMS && prior.weightedRMS().weightRows == 1 && prior.weightedRMS().bias == nil && context.uses[up] == 1 {
			if _, retained := context.outputSet[up]; !retained {
				weighted := prior.weightedRMS()
				operands := []*tensor.Tensor{weighted.normalization.Inputs[0], activation.Inputs[0], weighted.weight}
				if weighted.addLeft != nil {
					operands = append(operands, weighted.addLeft, weighted.addRight)
				}
				compiled.setFusion(node, &compiledFusion{kind: compiledFusionWeightedRMSGate, operands: operands, payload: weightedRMSGateFusion{
					weightedRMSFusion: weighted,
					gate:              activation.Inputs[0],
					kind:              kind,
				}})
				delete(compiled.fusions, up)
				compiled.skipped[up] = struct{}{}
				compiled.skipped[activation] = struct{}{}
				continue
			}
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		compiled.skipped[activation] = struct{}{}
		gate := activatedGateFusion{gate: activation.Inputs[0], up: up, activation: activation, kind: kind}
		fusion := &compiledFusion{kind: compiledFusionActivatedGate, operands: []*tensor.Tensor{gate.gate, up}, payload: gate}
		if kind != activatedGateSiLU || !foldPackedFeed(context, node, fusion, 1) {
			compiled.setFusion(node, fusion)
		}
	}
}

func (f *compiledFusion) nativePackedGate() bool {
	gate, ok := f.payload.(activatedGateFusion)
	if !ok || gate.activation == nil {
		return false
	}
	_, native := gate.activation.Attrs.(tensor.NativeMathAttributes)
	return native
}

// foldPackedFeed reads the projection's trailing GELU or SwiGLU spans in
// place. A single reader joining attention can take the result directly.
func foldPackedFeed(context *rewriteContext, node *tensor.Tensor, fusion *compiledFusion, uses int) bool {
	parts := fusion.operands
	if node.Shape.Rank != tensor.PairedExtent || parts[0].Op != tensor.OpReshape {
		return false
	}
	first, ok := parts[0].Inputs[0].Attrs.(tensor.GroupSliceAttributes)
	if !ok {
		return false
	}
	product, ok := streamSlices(context, parts, node.Shape, first.Offset, uses)
	if !ok || product.Shape.Dims[0] > math.MaxUint32 || product.Type != dtype.F32 && !(product.Type == dtype.F16 && len(parts) == 2) {
		return false
	}
	compiled := context.compiled
	operands := []*tensor.Tensor{product}
	if fusion.nativePackedGate() {
		// Keep the decoder's bias and native SiLU together. The kernel
		// reads adjacent halves with the same bias vector on each row.
		if first.Offset != 0 || product.Op != tensor.OpAdd || product.Type != dtype.F32 ||
			!context.fusableIntermediate(product, 2) || compiled.fusions[product] != nil ||
			product.Inputs[0].Type != dtype.F32 || !product.Inputs[0].Shape.Equal(product.Shape) ||
			product.Inputs[1].Type != dtype.F32 || product.Inputs[1].Shape != tensor.MustShape(product.Shape.Dims[0]) {
			return false
		}
		operands = product.Inputs
		skip(compiled, []*tensor.Tensor{product, fusion.activatedGate().activation})
	} else if context.fusableIntermediate(node, 1) && len(context.consumers[node]) == 1 {
		join := context.consumers[node][0]
		// H3 rescales the two packed halves and then the gated result.
		// Skip both scales only when those halves consume the whole scaled
		// projection exclusively and nobody else needs the unscaled gate.
		_, scaledInput := scaleFactorFor(product)
		_, scaledOutput := scaleFactorFor(join)
		if len(parts) == 2 && product.Type == dtype.F32 && scaledInput && scaledOutput &&
			context.fusableIntermediate(product, len(parts)) && compiled.fusions[product] == nil && compiled.fusions[join] == nil {
			compiled.skipped[product] = struct{}{}
			compiled.skipped[node] = struct{}{}
			sum := product.Inputs[0]
			operands[0] = sum
			// Read the adapter alongside the base projection. Broadcast biases
			// and shared sums still need their own layout or storage.
			if sum.Op == tensor.OpAdd && context.fusableIntermediate(sum, 1) && compiled.fusions[sum] == nil &&
				sum.Inputs[0].Shape.Equal(sum.Shape) && sum.Inputs[1].Shape.Equal(sum.Shape) &&
				sum.Inputs[0].Type == dtype.F32 && sum.Inputs[1].Type == dtype.F32 {
				compiled.skipped[sum] = struct{}{}
				operands = sum.Inputs
			}
			node = join
		} else if attr, ok := join.Attrs.(tensor.ConcatAttributes); ok && join.Op == tensor.OpConcat && attr.Axis == 0 && join.Inputs[1] == node && join.Inputs[0] != node {
			operands = append(operands, join.Inputs[0])
			compiled.skipped[node] = struct{}{}
			node = join
		}
	}
	for _, part := range parts {
		compiled.skipped[part] = struct{}{}
		compiled.skipped[part.Inputs[0]] = struct{}{}
	}
	fusion.kind, fusion.operands = compiledFusionPackedFeed, operands
	compiled.setFusion(node, fusion)
	return true
}

// applyStreamSumRewrite: the reduction of a gated hyper-connection mix,
// Scale(((p0 + p1) + p2) + ...) where each p_s reshapes
// GroupSlice(x, s*width, width, 1, ·) of one [width*streams, tokens] x,
// becomes one kernel: Flash-Next's decode ran its group slices, adds and
// scale as eight kernels a mix, two mixes a layer. Where x is an activated
// gate read by the slices alone, the gate folds in and x is never written.
func applyStreamSumRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		scale, ok := scaleFactorFor(node)
		if !ok || node.Type != dtype.F32 || node.Shape.Rank != tensor.PairedExtent {
			continue
		}
		var parts, interior []*tensor.Tensor
		sum := node.Inputs[0]
		for sum.Op == tensor.OpAdd && len(sum.Inputs) == tensor.PairedExtent && sum.Shape.Equal(node.Shape) && context.fusableIntermediate(sum, 1) {
			interior = append(interior, sum)
			parts = append(parts, sum.Inputs[1])
			sum = sum.Inputs[0]
		}
		parts = append(parts, sum)
		slices.Reverse(parts)
		if len(parts) < tensor.PairedExtent {
			continue
		}
		source, ok := streamSlices(context, parts, node.Shape, 0, 1)
		if !ok || source.Type != dtype.F32 {
			continue
		}
		fusion := streamSumFusion{values: source, width: node.Shape.Dims[0], streams: uint64(len(parts)), scale: scale}
		operands := []*tensor.Tensor{source}
		if prior := compiled.fusions[source]; prior != nil && prior.kind == compiledFusionActivatedGate && context.fusableIntermediate(source, len(parts)) {
			gate := prior.activatedGate()
			fusion.gate, fusion.values, fusion.kind = gate.gate, gate.up, gate.kind
			operands = []*tensor.Tensor{gate.gate, gate.up}
			delete(compiled.fusions, source)
			interior = append(interior, source)
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, part := range parts {
			interior = append(interior, part, part.Inputs[0])
		}
		for _, item := range interior {
			compiled.skipped[item] = struct{}{}
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionStreamSum, operands: operands, payload: fusion})
	}
}

// applyStreamCombineRewrite: a hyper-connection combine,
// Add(residual, Multiply(RepeatHeads(Reshape(current)), gate)) with gate a
// [1, streams, tokens] value a stream and token, becomes one kernel; a gate
// that reshapes Scale(Sigmoid(Scale(x))) read by the combine alone folds in.
// Flash-Next's decode ran the repeat, product and add, and the gate's scale,
// sigmoid and scale, as six kernels a combine, two combines a layer.
func applyStreamCombineRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != tensor.PairedExtent || node.Type != dtype.F32 ||
			node.Shape.Rank != tensor.TripleExtent || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		residual, product := node.Inputs[0], node.Inputs[1]
		if product.Op != tensor.OpMultiply {
			residual, product = product, residual
		}
		if product.Op != tensor.OpMultiply || len(product.Inputs) != tensor.PairedExtent || !residual.Shape.Equal(node.Shape) ||
			!product.Shape.Equal(node.Shape) || compiled.fusions[product] != nil || !context.fusableIntermediate(product, 1) {
			continue
		}
		repeated, gate := product.Inputs[0], product.Inputs[1]
		if repeated.Op != tensor.OpRepeatHeads {
			repeated, gate = gate, repeated
		}
		streams, tokens := node.Shape.Dims[1], node.Shape.Dims[tensor.PairedExtent]
		if repeated.Op != tensor.OpRepeatHeads || !context.fusableIntermediate(repeated, 1) || gate.Type != dtype.F32 ||
			gate.Shape.Rank != tensor.TripleExtent || gate.Shape.Dims[0] != 1 || gate.Shape.Dims[1] != streams || gate.Shape.Dims[tensor.PairedExtent] != tokens {
			continue
		}
		interior := []*tensor.Tensor{product, repeated}
		current := repeated.Inputs[0]
		if current.Op == tensor.OpReshape && context.fusableIntermediate(current, 1) {
			interior, current = append(interior, current), current.Inputs[0]
		}
		fusion := streamCombineFusion{residual: residual, current: current, gate: gate}
		if chain, ok := scaledSigmoid(context, gate); ok {
			innerScale := chain[len(chain)-1]
			inner, _ := scaleFactorFor(innerScale)
			outer, _ := scaleFactorFor(gate.Inputs[0])
			fusion.gate, fusion.scaled, fusion.inner, fusion.outer = innerScale.Inputs[0], true, inner, outer
			interior = append(interior, chain...)
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, item := range interior {
			compiled.skipped[item] = struct{}{}
		}
		compiled.setFusion(node, &compiledFusion{
			kind: compiledFusionStreamCombine, operands: []*tensor.Tensor{residual, current, fusion.gate}, payload: fusion,
		})
	}
}

// applyScaledActivationRewrite: SiLU or Sigmoid of Scale(x), the scale read
// by the activation alone, becomes one kernel, which writes the Q8_0 blocks
// of a product reading it: a gated hyper-connection mix's low-rank gate ran
// scale, silu and a quantization as three kernels.
func applyScaledActivationRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		kind, ok := activatedGateKindFor(node)
		if !ok || node.Type != dtype.F32 || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		scaled := node.Inputs[0]
		scale, ok := scaleFactorFor(scaled)
		if !ok || scaled.Type != dtype.F32 || !context.fusableIntermediate(scaled, 1) {
			continue
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		compiled.skipped[scaled] = struct{}{}
		compiled.setFusion(node, &compiledFusion{
			kind: compiledFusionScaledActivation, operands: []*tensor.Tensor{scaled.Inputs[0]},
			payload: scaledActivationFusion{input: scaled.Inputs[0], kind: kind, scale: scale},
		})
	}
}

// scaledSigmoid returns, where view reshapes Scale(Sigmoid(Scale(x))) and
// each is read once and by nothing else, the chain from view to the inner
// scale: view, the outer scale, the sigmoid and the inner scale.
func scaledSigmoid(context *rewriteContext, view *tensor.Tensor) ([]*tensor.Tensor, bool) {
	if view.Op != tensor.OpReshape || !context.fusableIntermediate(view, 1) {
		return nil, false
	}
	chain := []*tensor.Tensor{view}
	for _, op := range []tensor.Op{tensor.OpScale, tensor.OpSigmoid, tensor.OpScale} {
		next := chain[len(chain)-1].Inputs[0]
		if next.Op != op || len(next.Inputs) != 1 || next.Type != dtype.F32 || !context.fusableIntermediate(next, 1) {
			return nil, false
		}
		chain = append(chain, next)
	}
	return chain, true
}

// streamSlices finds consecutive spans with the expected readers from offset through
// the end of each row, reshaped to the same output shape.
func streamSlices(context *rewriteContext, parts []*tensor.Tensor, shape tensor.Shape, offset uint64, uses int) (*tensor.Tensor, bool) {
	width := shape.Dims[0]
	var source *tensor.Tensor
	for stream, part := range parts {
		if part.Op != tensor.OpReshape || !part.Shape.Equal(shape) || !context.fusableIntermediate(part, uses) {
			return nil, false
		}
		slice := part.Inputs[0]
		attributes, ok := slice.Attrs.(tensor.GroupSliceAttributes)
		if slice.Op != tensor.OpGroupSlice || !ok || !context.fusableIntermediate(slice, 1) ||
			attributes.Offset != offset+uint64(stream)*width || attributes.Width != width || attributes.Groups != 1 ||
			source != nil && slice.Inputs[0] != source {
			return nil, false
		}
		source = slice.Inputs[0]
	}
	if source == nil || source.Shape.Rank != tensor.PairedExtent ||
		source.Shape.Dims[0] != offset+width*uint64(len(parts)) || source.Shape.Dims[1] != shape.Dims[1] {
		return nil, false
	}
	return source, true
}

func scaleFactorFor(node *tensor.Tensor) (float32, bool) {
	if node == nil || node.Op != tensor.OpScale || len(node.Inputs) != 1 {
		return 0, false
	}
	attributes, ok := node.Attrs.(tensor.ScaleAttributes)
	return attributes.Value, ok
}

// fusableIntermediate: single-consumer interior node available for elision.
// applyQ8PairRewrite: a gated layer's gate and up Q8_0 decode products of one input, read by their activated gate
// alone, run as one launch whose sums are each product's: Flash-Next's shared expert ran them as two launches of 4 us.
// The later product in the graph's order launches both, so the earlier one's output already holds its place.
func applyQ8PairRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		descriptor := compiled.fusions[node]
		if descriptor == nil || descriptor.kind != compiledFusionActivatedGate {
			continue
		}
		gate, up := descriptor.activatedGate().gate, descriptor.activatedGate().up
		if gate == up || !context.q8DecodeProduct(gate) || !context.q8DecodeProduct(up) || gate.Inputs[1] != up.Inputs[1] ||
			!gate.Inputs[0].Shape.Equal(up.Inputs[0].Shape) {
			continue
		}
		earlier, later := gate, up
		if compiled.orderIndexes[later] < compiled.orderIndexes[earlier] {
			earlier, later = later, earlier
		}
		operands := []*tensor.Tensor{gate.Inputs[0], up.Inputs[0], gate.Inputs[1], earlier}
		compiled.setFusion(later, &compiledFusion{kind: compiledFusionQ8Pair, operands: operands, payload: q8PairFusion{gate: gate, up: up}})
		compiled.setFusion(earlier, &compiledFusion{kind: compiledFusionQ8PairPeer, peer: later})
	}
}

// applyQ8GatedAddRewrite: Add(addend, Multiply(product, Sigmoid(gate))) with product a Q8_0 decode product and gate
// one value a column runs as one launch, rounded as the kernels it replaces: Flash-Next's gated shared expert ran its
// down product, sigmoid, product and addition as four kernels.
func applyQ8GatedAddRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != tensor.PairedExtent || node.Type != dtype.F32 ||
			node.Shape.Rank != tensor.PairedExtent || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		addend, product := node.Inputs[0], node.Inputs[1]
		if product.Op != tensor.OpMultiply {
			addend, product = product, addend
		}
		if product.Op != tensor.OpMultiply || len(product.Inputs) != tensor.PairedExtent || !addend.Shape.Equal(node.Shape) ||
			!product.Shape.Equal(node.Shape) || compiled.fusions[product] != nil || !context.fusableIntermediate(product, 1) {
			continue
		}
		matrix, sigmoid := product.Inputs[0], product.Inputs[1]
		if matrix.Op != tensor.OpMulMat {
			matrix, sigmoid = sigmoid, matrix
		}
		if sigmoid.Op != tensor.OpSigmoid || compiled.fusions[sigmoid] != nil || !context.fusableIntermediate(sigmoid, 1) ||
			!context.q8DecodeProduct(matrix) || !matrix.Shape.Equal(node.Shape) {
			continue
		}
		gate := sigmoid.Inputs[0]
		if gate.Type != dtype.F32 || !gate.Shape.Equal(tensor.MustShape(tensor.SingletonExtent, node.Shape.Dims[1])) {
			continue
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, item := range []*tensor.Tensor{product, sigmoid, matrix} {
			compiled.skipped[item] = struct{}{}
		}
		compiled.setFusion(node, &compiledFusion{
			kind: compiledFusionQ8GatedAdd, operands: []*tensor.Tensor{matrix.Inputs[0], matrix.Inputs[1], gate, addend},
		})
	}
}

// q8DecodeProduct reports a Q8_0 product of an F32 input of at most q8InputSpanColumns columns, a decode step's or a
// verify span's, that one node reads and no fusion has taken.
func (context *rewriteContext) q8DecodeProduct(node *tensor.Tensor) bool {
	if kernel, ok := q8InputKernel(node); !ok || kernel != kernelMulMatQ80InputF32 {
		return false
	}
	right := node.Inputs[1]
	return right.Type == dtype.F32 && right.Shape.Rank == tensor.PairedExtent && right.Shape.Dims[1] <= q8InputSpanColumns &&
		context.compiled.fusions[node] == nil && context.fusableIntermediate(node, 1)
}

func (context *rewriteContext) fusableIntermediate(node *tensor.Tensor, uses int) bool {
	if node == nil || context.uses[node] != uses {
		return false
	}
	if _, skipped := context.compiled.skipped[node]; skipped {
		return false
	}
	_, retained := context.outputSet[node]
	return !retained
}

// applyGELUTanhRewrite: the GELUTanhExact builder chain
// (squared = x*x; cubic = squared*x; shifted = x + Scale(cubic, c);
// inner = Scale(shifted, s); half = Scale(x, h); out = half + half*Tanh(inner))
// collapses into one elementwise kernel that replays the identical
// per-element rounding sequence. When x is itself a single-purpose rank-1
// broadcast bias add (a biased projection), the bias add folds in too.
func applyGELUTanhRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != 2 {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		half, product := node.Inputs[0], node.Inputs[1]
		if half.Op != tensor.OpScale {
			half, product = product, half
		}
		if half.Op != tensor.OpScale || product == nil ||
			product.Op != tensor.OpMultiply || len(product.Inputs) != 2 {
			continue
		}
		hyperbolic := product.Inputs[0]
		if hyperbolic == half {
			hyperbolic = product.Inputs[1]
		}
		if (product.Inputs[0] != half && product.Inputs[1] != half) ||
			hyperbolic.Op != tensor.OpTanh || len(hyperbolic.Inputs) != 1 {
			continue
		}
		inner := hyperbolic.Inputs[0]
		innerScale, innerOK := scaleFactorFor(inner)
		if !innerOK {
			continue
		}
		shifted := inner.Inputs[0]
		if shifted.Op != tensor.OpAdd || len(shifted.Inputs) != 2 {
			continue
		}
		x := half.Inputs[0]
		scaledCubic := shifted.Inputs[0]
		if scaledCubic == x {
			scaledCubic = shifted.Inputs[1]
		}
		if shifted.Inputs[0] != x && shifted.Inputs[1] != x {
			continue
		}
		cubicCoefficient, cubicOK := scaleFactorFor(scaledCubic)
		if !cubicOK {
			continue
		}
		halfScale, halfOK := scaleFactorFor(half)
		if !halfOK {
			continue
		}
		cubic := scaledCubic.Inputs[0]
		if cubic.Op != tensor.OpMultiply || len(cubic.Inputs) != 2 {
			continue
		}
		squared := cubic.Inputs[0]
		if squared == x {
			squared = cubic.Inputs[1]
		}
		if (cubic.Inputs[0] != x && cubic.Inputs[1] != x) ||
			squared.Op != tensor.OpMultiply || len(squared.Inputs) != 2 ||
			squared.Inputs[0] != x || squared.Inputs[1] != x {
			continue
		}
		if !x.Shape.Equal(node.Shape) {
			continue
		}
		if !context.fusableIntermediate(half, 2) ||
			!context.fusableIntermediate(product, 1) ||
			!context.fusableIntermediate(hyperbolic, 1) ||
			!context.fusableIntermediate(inner, 1) ||
			!context.fusableIntermediate(shifted, 1) ||
			!context.fusableIntermediate(scaledCubic, 1) ||
			!context.fusableIntermediate(cubic, 1) ||
			!context.fusableIntermediate(squared, 1) {
			continue
		}
		fusion := geluTanhFusion{
			input:            x,
			cubicCoefficient: cubicCoefficient,
			innerScale:       innerScale,
			halfScale:        halfScale,
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		// Bias fold: x = biased projection whose every use is this chain
		// (squared twice, cubic, shifted, half).
		if x.Op == tensor.OpAdd && len(x.Inputs) == 2 && context.fusableIntermediate(x, 5) {
			projection, bias := x.Inputs[0], x.Inputs[1]
			if projection.Shape.Rank == 1 {
				projection, bias = bias, projection
			}
			if bias.Shape.Rank == 1 && x.Shape.Rank == 2 &&
				projection.Shape.Equal(x.Shape) && bias.Shape.Dims[0] == x.Shape.Dims[0] {
				fusion.input = projection
				fusion.bias = bias
				compiled.skipped[x] = struct{}{}
			}
		}
		operands := []*tensor.Tensor{fusion.input}
		if fusion.bias != nil {
			operands = append(operands, fusion.bias)
		}
		descriptor := &compiledFusion{kind: compiledFusionGELUTanh, operands: operands, payload: fusion}
		if fusion.bias != nil || !foldPackedFeed(context, node, descriptor, 5) {
			compiled.setFusion(node, descriptor)
		}
		for _, interior := range [...]*tensor.Tensor{
			half, product, hyperbolic, inner, shifted, scaledCubic, cubic, squared,
		} {
			compiled.skipped[interior] = struct{}{}
		}
	}
}

// modulationVectorFor: rank-1 per-channel vector broadcastable over the
// rank-2 node's rows.
func modulationVectorFor(node, vector *tensor.Tensor) bool {
	return vector != nil && vector.Shape.Rank == 1 && node.Shape.Rank == 2 &&
		vector.Shape.Dims[0] == node.Shape.Dims[0]
}

// applyLayerNormModulateRewrite: the adaptive shift-scale chain
// Add(Add(ln, Multiply(ln, scale)), shift) and the affine norm chain
// Add(Multiply(ln, weight), bias) fold into the layer-norm write-back pass.
func applyLayerNormModulateRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != 2 {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		if compiled.hasFusion(node, compiledFusionGELUTanh) {
			continue
		}
		inner, shift := node.Inputs[0], node.Inputs[1]
		if !modulationVectorFor(node, shift) {
			inner, shift = shift, inner
		}
		if !modulationVectorFor(node, shift) || !inner.Shape.Equal(node.Shape) {
			continue
		}
		var fusion layerNormModulateFusion
		var interior []*tensor.Tensor
		if inner.Op == tensor.OpAdd && len(inner.Inputs) == 2 {
			// Adaptive: inner = Add(ln, Multiply(ln, scale)).
			normalization, product := inner.Inputs[0], inner.Inputs[1]
			if product.Op != tensor.OpMultiply {
				normalization, product = product, normalization
			}
			if normalization.Op != tensor.OpLayerNorm || product.Op != tensor.OpMultiply ||
				len(product.Inputs) != 2 {
				continue
			}
			scale := product.Inputs[0]
			if scale == normalization {
				scale = product.Inputs[1]
			}
			if (product.Inputs[0] != normalization && product.Inputs[1] != normalization) ||
				!modulationVectorFor(node, scale) {
				continue
			}
			if !context.fusableIntermediate(normalization, 2) ||
				!context.fusableIntermediate(product, 1) ||
				!context.fusableIntermediate(inner, 1) {
				continue
			}
			fusion = layerNormModulateFusion{
				normalization: normalization, scaleVector: scale, shiftVector: shift, adaptive: true,
			}
			interior = []*tensor.Tensor{normalization, product, inner}
		} else if inner.Op == tensor.OpMultiply && len(inner.Inputs) == 2 {
			// Affine: inner = Multiply(ln, weight).
			normalization, weight := inner.Inputs[0], inner.Inputs[1]
			if normalization.Op != tensor.OpLayerNorm {
				normalization, weight = weight, normalization
			}
			if normalization.Op != tensor.OpLayerNorm || !modulationVectorFor(node, weight) {
				continue
			}
			if !context.fusableIntermediate(normalization, 1) ||
				!context.fusableIntermediate(inner, 1) {
				continue
			}
			fusion = layerNormModulateFusion{
				normalization: normalization, scaleVector: weight, shiftVector: shift, adaptive: false,
			}
			interior = []*tensor.Tensor{normalization, inner}
		} else {
			continue
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		compiled.setFusion(node, &compiledFusion{
			kind:     compiledFusionLayerNormModulate,
			operands: []*tensor.Tensor{fusion.normalization.Inputs[0], fusion.scaleVector, fusion.shiftVector},
			payload:  fusion,
		})
		for _, item := range interior {
			compiled.skipped[item] = struct{}{}
		}
	}
}

// applyQ8EmissionRewrite has a Q8_0 product's fused producer write the product's Q8_0 input beside its F32 output,
// for a decode step's column and a verify span's columns alike: the producers' kernels write each column's blocks where
// the separate quantization would (a span's two columns ran weighted_rms_norm_f32 and quantize_q8_0_input_f32 apart).
func applyQ8EmissionRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if kernel, ok := q8InputKernel(node); !ok || kernel != kernelMulMatQ80InputF32 ||
			node.Inputs[1].Shape.Rank != 2 || node.Inputs[1].Shape.Dims[1] > q8InputSpanColumns {
			continue
		}
		// A producer read through a reshape serves the product's blocks where its rows hold whole blocks.
		producer := q8Source(node.Inputs[1])
		if !compiled.hasFusion(
			producer, compiledFusionWeightedRMS, compiledFusionActivatedGate, compiledFusionWeightedRMSGate, compiledFusionStreamSum,
			compiledFusionScaledActivation,
		) || producer.Shape.Dims[0]%q8InputTraits().BlockSize != 0 {
			continue
		}
		if f := compiled.fusions[producer]; f != nil && f.kind == compiledFusionWeightedRMS && f.weightedRMS().bias != nil {
			continue
		}
		if compiled.q8Emit == nil {
			compiled.q8Emit = make(map[*tensor.Tensor]struct{})
		}
		compiled.q8Emit[producer] = struct{}{}
	}
}

func applyQ8ArgmaxRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, projection := range context.order {
		if kernel, ok := q8InputKernel(projection); !ok || kernel != kernelMulMatQ80InputF32 ||
			projection.Inputs[1].Shape.Rank != 2 || projection.Inputs[1].Shape.Dims[1] != 1 ||
			context.uses[projection] != 1 {
			continue
		}
		if _, retained := context.outputSet[projection]; retained {
			continue
		}
		selection := context.consumers[projection][0]
		attributes, ok := selection.Attrs.(tensor.TopKAttributes)
		rows := projection.Shape.Dims[0]
		partials, partialsOK := q8ArgmaxPartialCount(rows)
		if selection.Op != tensor.OpTopK || !ok || attributes.K != 1 || rows < 2 ||
			!partialsOK || q8ArgmaxPartialValues*uint64(partials) > rows {
			continue
		}
		compiled.setFusion(projection, &compiledFusion{kind: compiledFusionQ8ArgmaxPartials, operands: projection.Inputs, peer: selection})
		compiled.setFusion(selection, &compiledFusion{kind: compiledFusionQ8ArgmaxReduction, operands: []*tensor.Tensor{projection}, peer: projection})
	}
}

// bf16DecodeProjection: one-token BF16 matvec candidate for epilogue fusion.
func (context *rewriteContext) bf16DecodeProjection(node *tensor.Tensor) bool {
	if node == nil || node.Op != tensor.OpMulMat || len(node.Inputs) != 2 {
		return false
	}
	left, right := node.Inputs[0], node.Inputs[1]
	if left.Type != dtype.BF16 || right.Type != dtype.F32 ||
		right.Shape.Rank != 2 || right.Shape.Dims[1] != 1 || left.Shape.Dims[0]%2 != 0 {
		return false
	}
	if context.uses[node] != 1 {
		return false
	}
	if _, skipped := context.compiled.skipped[node]; skipped {
		return false
	}
	_, retained := context.outputSet[node]
	return !retained
}

func applyBF16GateRewrite(context *rewriteContext) {
	compiled := context.compiled
	for node, descriptor := range compiled.fusions {
		if descriptor.kind != compiledFusionActivatedGate {
			continue
		}
		fusion := descriptor.activatedGate()
		if _, emit := compiled.q8Emit[node]; emit {
			continue
		}
		gate, up := fusion.gate, fusion.up
		if !context.bf16DecodeProjection(gate) || !context.bf16DecodeProjection(up) ||
			gate.Inputs[1] != up.Inputs[1] || gate == up {
			continue
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionBF16Gate, operands: []*tensor.Tensor{gate.Inputs[0], up.Inputs[0], gate.Inputs[1]}, payload: bf16GateFusion{
			gate: gate, up: up, kind: fusion.kind,
		}})
		compiled.skipped[gate] = struct{}{}
		compiled.skipped[up] = struct{}{}
	}
}

func applyBF16ProjAddRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != 2 {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		projection, addend := node.Inputs[0], node.Inputs[1]
		if !context.bf16DecodeProjection(projection) {
			projection, addend = addend, projection
		}
		if !context.bf16DecodeProjection(projection) || projection == addend ||
			!node.Shape.Equal(projection.Shape) || !addendEpilogueCompatible(node, addend) {
			continue
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionBF16ProjAdd, operands: []*tensor.Tensor{projection.Inputs[0], projection.Inputs[1], addend}, payload: bf16ProjAddFusion{
			projection: projection, addend: addend,
		}})
		compiled.skipped[projection] = struct{}{}
	}
}

// addendEpilogueCompatible: residual (same shape) or rank-1 bias vector
// broadcast over the single decode column; the epilogue kernel indexes
// addend[row] identically in both layouts.
func addendEpilogueCompatible(node, addend *tensor.Tensor) bool {
	if addend.Shape.Equal(node.Shape) {
		return true
	}
	return addend.Shape.Rank == 1 && node.Shape.Rank == 2 &&
		node.Shape.Dims[1] == 1 && addend.Shape.Dims[0] == node.Shape.Dims[0]
}

// applyBF16AppendRewrite: cache_append of a reshaped single-use one-token
// BF16 matvec writes its rows directly into the cache slot. The projection is
// elided from launching only; its buffer stays planned for alias resolution.
func applyBF16AppendRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		// Both fused appends write F32 rows; a BF16 cache takes its rows through the converting append.
		if node.Op != tensor.OpCacheAppend || len(node.Inputs) != 2 || node.Type != dtype.F32 {
			continue
		}
		if compiled.hasFusion(node, compiledFusionRopeAppend) {
			continue
		}
		view := node.Inputs[1]
		if view.Op != tensor.OpReshape || len(view.Inputs) != 1 || context.uses[view] != 1 {
			continue
		}
		if _, retained := context.outputSet[view]; retained {
			continue
		}
		projection := view.Inputs[0]
		if !context.bf16DecodeProjection(projection) {
			continue
		}
		if compiled.hasFusion(projection, compiledFusionBF16ProjAdd) {
			continue
		}
		if compiled.elided == nil {
			compiled.elided = make(map[*tensor.Tensor]struct{})
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionBF16Append, operands: []*tensor.Tensor{node.Inputs[0], projection.Inputs[0], projection.Inputs[1]}, payload: bf16AppendFusion{
			projection: projection,
		}})
		compiled.elided[projection] = struct{}{}
	}
}

// applyBF16ArgmaxRewrite: greedy selection over a one-token BF16 projection
// computes block-level argmax partials in the projection kernel; logits never
// materialize. Partials reuse the projection allocation.
func applyBF16ArgmaxRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, projection := range context.order {
		if !context.bf16DecodeProjection(projection) {
			continue
		}
		if compiled.hasFusion(projection, compiledFusionBF16ProjAdd) {
			continue
		}
		if _, elided := compiled.elided[projection]; elided {
			continue
		}
		selection := context.consumers[projection][0]
		attributes, ok := selection.Attrs.(tensor.TopKAttributes)
		rows := projection.Shape.Dims[0]
		partials, partialsOK := q8ArgmaxPartialCount(rows)
		if selection.Op != tensor.OpTopK || !ok || attributes.K != 1 || rows < 2 ||
			!partialsOK || q8ArgmaxPartialValues*uint64(partials) > rows {
			continue
		}
		compiled.setFusion(projection, &compiledFusion{kind: compiledFusionBF16ArgmaxPartials, operands: projection.Inputs, peer: selection})
		compiled.setFusion(selection, &compiledFusion{kind: compiledFusionBF16ArgmaxReduction, operands: []*tensor.Tensor{projection}, peer: projection})
	}
}

// applyRopeAppendRewrite: cache_append of a single-use rope_normal/rope_neox
// rotates directly into the cache slot.
func applyRopeAppendRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		// Both fused appends write F32 rows; a BF16 cache takes its rows through the converting append.
		if node.Op != tensor.OpCacheAppend || len(node.Inputs) != 2 || node.Type != dtype.F32 {
			continue
		}
		rope := node.Inputs[1]
		if (rope.Op != tensor.OpRoPENormal && rope.Op != tensor.OpRoPENeoX) ||
			context.uses[rope] != 1 || rope.Attrs.(tensor.RoPEAttributes).NativeBF16 {
			continue
		}
		if _, skipped := compiled.skipped[rope]; skipped {
			continue
		}
		if _, retained := context.outputSet[rope]; retained {
			continue
		}
		if compiled.elided == nil {
			compiled.elided = make(map[*tensor.Tensor]struct{})
		}
		// launch-only elision: the retained cache output's alias validation
		// still addresses the rope buffer
		operands := append([]*tensor.Tensor{node.Inputs[0]}, rope.Inputs...)
		compiled.setFusion(node, &compiledFusion{
			kind: compiledFusionRopeAppend, operands: operands,
			payload: ropeAppendFusion{rope: rope, attributeIndex: compiled.orderIndexes[rope]},
		})
		compiled.elided[rope] = struct{}{}
	}
}

// applyBF16AttentionRewrite: aligned attention up to width 128 whose
// three inputs are single-use BF16Round nodes fuses into the tensor-core
// flash kernel; the rounds elide entirely (the kernel rounds on stage-in).
func applyBF16AttentionRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAttention || (len(node.Inputs) != 3 && len(node.Inputs) != 4) {
			continue
		}
		attributes, ok := node.Attrs.(tensor.AttentionAttributes)
		if !ok || attributes.NativeMath || attributes.NonCausalFlash || attributes.EightBit || attributes.HasSinks || attributes.HasBlockMask ||
			attributes.ChunkedWindow || attributes.Routed != (tensor.RoutedAttention{}) ||
			attributes.Softcap != 0 || attributes.MaxALiBiBias != 0 ||
			(!attributes.Causal && attributes.QueryStart != 0) || attributes.KeyValueTokens != 0 ||
			(attributes.Window != 0) != attributes.SymmetricWindow || attributes.RelativeBuckets != 0 {
			continue
		}
		if len(node.Inputs) == 4 && !attributes.HasKeyBias {
			continue
		}
		query, key, value := node.Inputs[0], node.Inputs[1], node.Inputs[2]
		if query == key || query == value || key == value {
			continue
		}
		_, native := query.Attrs.(tensor.NativeBF16Attributes)
		if attributes.SymmetricWindow && (!native || attributes.ScoresInRegisters || attributes.NaiveF32 ||
			attributes.Int8 || attributes.Causal || len(node.Inputs) != 3) {
			continue
		}
		if attributes.Causal && (native || !attributes.ScoresInRegisters || len(node.Inputs) != 3 ||
			attributes.NaiveF32 || attributes.TensorCores || attributes.Int8 ||
			uint64(attributes.QueryStart)+query.Shape.Dims[2] != key.Shape.Dims[2] ||
			value.Shape.Dims[0] != uint64(attentionBF16Width)) {
			continue
		}
		fusable := native || query.Shape.Dims[0] == uint64(attentionBF16Width)
		for _, round := range [...]*tensor.Tensor{query, key, value} {
			_, nativeRound := round.Attrs.(tensor.NativeBF16Attributes)
			if round.Op != tensor.OpBF16Round || context.uses[round] != 1 ||
				nativeRound != native ||
				round.Shape.Rank < attentionMinimumRank || round.Shape.Dims[0] != query.Shape.Dims[0] ||
				round.Shape.Dims[0] > uint64(attentionBF16Width) || round.Shape.Dims[0]%attentionBF16CopyChannels != 0 {
				fusable = false
				break
			}
			if _, retained := context.outputSet[round]; retained {
				fusable = false
				break
			}
			if _, alreadySkipped := compiled.skipped[round]; alreadySkipped {
				fusable = false
				break
			}
		}
		if !fusable {
			continue
		}
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		fusion := bf16AttentionFusion{
			query: query.Inputs[0], key: key.Inputs[0], value: value.Inputs[0],
			scale: attributes.Scale, native: native, registers: attributes.ScoresInRegisters, int8: attributes.Int8,
			causal: attributes.Causal, window: attributes.Window,
		}
		if attributes.HasKeyBias {
			fusion.keyBias = node.Inputs[3]
		}
		// Fold a single-consumer Reshape(Add(src, bias)) on the value branch
		// directly into the BF16 value pack, eliminating the standalone bias add.
		if !fusion.int8 {
			if raw := fusion.value; raw.Op == tensor.OpReshape && context.fusableIntermediate(raw, 1) {
				if add := raw.Inputs[0]; add.Op == tensor.OpAdd && len(add.Inputs) == 2 && context.fusableIntermediate(add, 1) &&
					compiled.fusions[add] == nil {
					src, bias := add.Inputs[0], add.Inputs[1]
					if !src.Shape.Equal(add.Shape) {
						src, bias = bias, src
					}
					if src.Shape.Equal(add.Shape) && modulationVectorFor(add, bias) &&
						raw.Shape.Rank >= 2 && raw.Shape.Dims[0]*raw.Shape.Dims[1] == bias.Shape.Dims[0] {
						fusion.value = src
						fusion.valueBias = bias
						compiled.skipped[raw] = struct{}{}
						compiled.skipped[add] = struct{}{}
					}
				}
			}
		}
		operands := []*tensor.Tensor{fusion.query, fusion.key, fusion.value}
		if fusion.keyBias != nil {
			operands = append(operands, fusion.keyBias)
		}
		if fusion.valueBias != nil {
			operands = append(operands, fusion.valueBias)
		}
		compiled.setFusion(node, &compiledFusion{kind: compiledFusionBF16Attention, operands: operands, payload: fusion})
		compiled.skipped[query] = struct{}{}
		compiled.skipped[key] = struct{}{}
		compiled.skipped[value] = struct{}{}
	}
	// Fold Add(other, Reshape(attn)) into attention_flash_bf16_f32's add_in
	// epilogue so dual cross-attention branches (e.g. text + CLIP vision)
	// accumulate directly without an extra full-tensor Add pass.
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != 2 || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		for _, order := range [2][2]int{{0, 1}, {1, 0}} {
			other, branch := node.Inputs[order[0]], node.Inputs[order[1]]
			if !other.Shape.Equal(node.Shape) || !branch.Shape.Equal(node.Shape) {
				continue
			}
			attn := branch
			if branch.Op == tensor.OpReshape && context.fusableIntermediate(branch, 1) {
				attn = branch.Inputs[0]
			}
			desc := compiled.fusions[attn]
			if desc == nil || desc.kind != compiledFusionBF16Attention || !context.fusableIntermediate(attn, 1) {
				continue
			}
			f := desc.bf16Attention()
			if !f.registers || f.native || f.int8 || f.causal || f.addInput != nil || f.query.Shape.Dims[0] != uint64(attentionBF16Width) {
				continue
			}
			if other == f.query || other == f.key || other == f.value || other == attn || other == branch {
				continue
			}
			f.addInput = other
			operands := append(append([]*tensor.Tensor(nil), desc.operands...), other)
			compiled.setFusion(node, &compiledFusion{kind: compiledFusionBF16Attention, operands: operands, payload: f, peer: attn})
			delete(compiled.fusions, attn)
			compiled.skipped[attn] = struct{}{}
			if branch != attn {
				compiled.skipped[branch] = struct{}{}
			}
			break
		}
	}
}

// applyBF16GeluLinearRewrite folds a BF16 tensor-core MulMat, rank-1 bias,
// tanh-GELU, and explicit BF16Round into one cuBLASLt GELU+bias product
// writing BF16 directly into tensor-core staging for the immediately following
// BF16 tensor-core MulMat. Requiring OpBF16Round keeps unrounded GELUTanhExact
// chains (such as Krea's txt_in) on exact F32 arithmetic while BF16-rounded FFN
// chains (such as Wan's) take the fused epilogue.
func applyBF16GeluLinearRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpBF16Round || len(node.Inputs) != 1 || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		geluNode := node.Inputs[0]
		descriptor := compiled.fusions[geluNode]
		if descriptor == nil || descriptor.kind != compiledFusionGELUTanh || !context.fusableIntermediate(geluNode, 1) {
			continue
		}
		gelu := descriptor.geluTanh()
		if gelu.bias == nil || gelu.input == nil {
			continue
		}
		mulMat := gelu.input
		if mulMat.Op != tensor.OpMulMat || !tensorCoreMulMat(mulMat) ||
			mulMat.Inputs[0].Type != dtype.BF16 || mulMat.Inputs[1].Type != dtype.F32 ||
			!context.fusableIntermediate(mulMat, 1) {
			continue
		}
		inner, rows, tokens := mulMat.Inputs[0].Shape.Dims[0], mulMat.Inputs[0].Shape.Dims[1], mulMat.Inputs[1].Shape.Dims[1]
		if inner%8 != 0 || rows%8 != 0 || tokens <= 1 || nativeDecodeSpanFits(bf16ScalarBytes(), uint32(tokens)) {
			continue
		}
		// Match cuBLASLt's standard tanh-GELU constants (half=0.5, cubic=0.044715, inner=sqrt(2/pi)).
		if math.Abs(float64(gelu.halfScale)-0.5) > 1e-6 ||
			math.Abs(float64(gelu.cubicCoefficient)-0.044715) > 1e-6 ||
			math.Abs(float64(gelu.innerScale)-math.Sqrt(2/math.Pi)) > 1e-5 {
			continue
		}
		if !context.fusableIntermediate(node, 1) {
			continue
		}
		consumer := context.consumers[node][0]
		if consumer.Op != tensor.OpMulMat || consumer.Inputs[1] != node ||
			!tensorCoreMulMat(consumer) || consumer.Inputs[0].Type != dtype.BF16 ||
			consumer.Inputs[1].Shape.Dims[1] <= 1 || nativeDecodeSpanFits(bf16ScalarBytes(), uint32(consumer.Inputs[1].Shape.Dims[1])) {
			continue
		}
		if mulMat.Shape.Dims[0]%8 != 0 || mulMat.Inputs[1].Shape.Dims[0]%8 != 0 {
			continue
		}
		if !context.noStagingBetween(node, consumer, node) {
			continue
		}
		compiled.setFusion(node, &compiledFusion{
			kind:     compiledFusionBF16GeluLinear,
			operands: []*tensor.Tensor{mulMat.Inputs[0], mulMat.Inputs[1], gelu.bias},
			payload:  bf16GeluLinearFusion{projection: mulMat, bias: gelu.bias},
		})
		delete(compiled.fusions, geluNode)
		if compiled.skipped == nil {
			compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		compiled.skipped[geluNode] = struct{}{}
		compiled.skipped[mulMat] = struct{}{}
		if compiled.stagedOnly == nil {
			compiled.stagedOnly = make(map[*tensor.Tensor]struct{})
		}
		compiled.stagedOnly[node] = struct{}{}
	}
}

// applyAxisRoPERewrite folds three contiguous axes or four packed Klein axes.
func applyAxisRoPERewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpConcat || len(node.Inputs) != 2 || compiled.fusions[node] != nil {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		outerAttrs, ok := node.Attrs.(tensor.ConcatAttributes)
		if !ok || outerAttrs.Axis != 0 || node.Shape.Rank != 3 {
			continue
		}
		join01, rot2 := node.Inputs[0], node.Inputs[1]
		if join01.Op != tensor.OpConcat || len(join01.Inputs) != 2 || !context.fusableIntermediate(join01, 1) {
			continue
		}
		innerAttrs, ok := join01.Attrs.(tensor.ConcatAttributes)
		if !ok || innerAttrs.Axis != 0 {
			continue
		}
		ropes := []*tensor.Tensor{join01.Inputs[0], join01.Inputs[1], rot2}
		parts := []*tensor.Tensor{join01}
		if first := ropes[0]; first.Op == tensor.OpConcat {
			attrs, ok := first.Attrs.(tensor.ConcatAttributes)
			if !ok || attrs.Axis != 0 || len(first.Inputs) != 2 || !context.fusableIntermediate(first, 1) {
				continue
			}
			ropes = []*tensor.Tensor{first.Inputs[0], first.Inputs[1], ropes[1], rot2}
			parts = append(parts, first)
		}
		var (
			source     *tensor.Tensor
			channels   [4]uint32
			attrIdx    [4]int
			base       float32
			offsetWant uint64
			matched    = true
		)
		for axis, rope := range ropes {
			if rope.Op != tensor.OpRoPENormal || len(rope.Inputs) != 1 || !context.fusableIntermediate(rope, 1) {
				matched = false
				break
			}
			attrs, ok := rope.Attrs.(tensor.RoPEAttributes)
			if !ok || attrs.NativeBF16 || attrs.FrequencyScale != 1 || attrs.ExtFactor != 0 || attrs.AttentionFactor != 0 && attrs.AttentionFactor != 1 {
				matched = false
				break
			}
			span := rope.Shape.Dims[0]
			if span == 0 || span%2 != 0 || uint64(attrs.RotaryDimensions) != span {
				matched = false
				break
			}
			if axis == 0 {
				base = attrs.FrequencyBase
			} else if attrs.FrequencyBase != base {
				matched = false
				break
			}
			reshaped := rope.Inputs[0]
			if reshaped.Op != tensor.OpReshape || len(reshaped.Inputs) != 1 || !context.fusableIntermediate(reshaped, 1) {
				matched = false
				break
			}
			sliced := reshaped.Inputs[0]
			if sliced.Op != tensor.OpGroupSlice || len(sliced.Inputs) != 1 || !context.fusableIntermediate(sliced, 1) {
				matched = false
				break
			}
			sliceAttrs, ok := sliced.Attrs.(tensor.GroupSliceAttributes)
			if !ok || sliceAttrs.Offset != offsetWant || sliceAttrs.Width != span || sliceAttrs.Groups != 1 || sliceAttrs.Stride != span {
				matched = false
				break
			}
			if axis == 0 {
				source = sliced.Inputs[0]
				if !source.Shape.Equal(node.Shape) {
					matched = false
					break
				}
			} else if sliced.Inputs[0] != source {
				matched = false
				break
			}
			channels[axis] = uint32(span)
			attrIdx[axis] = compiled.orderIndexes[rope]
			offsetWant += span
			parts = append(parts, rope, reshaped, sliced)
		}
		if !matched || offsetWant != node.Shape.Dims[0] {
			continue
		}
		fusion := axisRoPEFusion{
			channels:         channels,
			frequencyBase:    base,
			attributeIndexes: attrIdx,
		}
		operands := []*tensor.Tensor{source}
		if len(ropes) == 4 && channels != [4]uint32{32, 32, 32, 32} {
			continue
		}
		// Both Z-Image and Klein normalize packed heads before slicing.
		if prior := compiled.fusions[source]; prior != nil && prior.kind == compiledFusionPackedHeads && context.fusableIntermediate(source, len(ropes)) {
			norm := prior.weightedRMS().normalization
			fusion.packed = norm.Inputs[0]
			fusion.normEpsilon = norm.Attrs.(tensor.RMSNormAttributes).Epsilon
			operands = prior.operands
			delete(compiled.fusions, source)
			parts = append(parts, source)
		} else if len(ropes) == 4 {
			continue
		}
		// Fold a preceding Reshape(WeightedRMSNorm[+Bias](x, w)) directly into
		// the 3-axis RoPE pass when the source reshape serves only these 3 slices.
		if source.Op == tensor.OpReshape && len(source.Inputs) == 1 && context.fusableIntermediate(source, 3) &&
			node.Shape.Dims[0] <= 256 && node.Shape.Dims[0]%2 == 0 {
			normNode := source.Inputs[0]
			if desc := compiled.fusions[normNode]; desc != nil && desc.kind == compiledFusionWeightedRMS &&
				context.fusableIntermediate(normNode, 1) && normNode.Shape.Rank == 2 &&
				normNode.Shape.Dims[0] == node.Shape.Dims[0]*node.Shape.Dims[1] &&
				normNode.Shape.Dims[1] == node.Shape.Dims[2] {
				rms := desc.weightedRMS()
				if rms.addLeft == nil && rms.addRight == nil && rms.weightRows == 1 && rms.weight != nil && len(desc.operands) >= 2 {
					if rmsAttrs, ok := rms.normalization.Attrs.(tensor.RMSNormAttributes); ok {
						fusion.hasNorm = true
						fusion.hasBias = rms.bias != nil
						fusion.normEpsilon = rmsAttrs.Epsilon
						operands = []*tensor.Tensor{desc.operands[0], rms.weight}
						if rms.bias != nil {
							operands = append(operands, rms.bias)
						}
						delete(compiled.fusions, normNode)
						parts = append(parts, normNode, source)
					}
				}
			}
		}
		compiled.setFusion(node, &compiledFusion{
			kind:     compiledFusionAxisRoPE,
			operands: operands,
			payload:  fusion,
		})
		skip(compiled, parts)
	}
}

// foldGatedRMS keeps one-use weighted rows in registers, including
// self-modulation h + h*gate where both inputs are the same row.
func foldGatedRMS(context *rewriteContext, node, residual, branch, update, gate *tensor.Tensor) bool {
	compiled := context.compiled
	// NORM_ROW_VALUES floats per thread in a 256-thread normalization block.
	prior := compiled.fusions[update]
	if prior == nil || prior.kind != compiledFusionWeightedRMS || update.Shape.Dims[0] > 256*16 {
		return false
	}
	rms := prior.weightedRMS()
	if rms.bias != nil || rms.addLeft != nil || rms.weightRows != 1 || rms.normalization.Attrs.(tensor.RMSNormAttributes).MMQ {
		return false
	}
	operands := []*tensor.Tensor{rms.normalization.Inputs[0], rms.weight, gate}
	uses := 2
	if residual != update {
		operands = append(operands, residual)
		uses = 1
	}
	if !context.fusableIntermediate(update, uses) {
		return false
	}
	delete(compiled.fusions, update)
	skip(compiled, []*tensor.Tensor{branch, update})
	compiled.setFusion(node, &compiledFusion{kind: compiledFusionGatedRMS, operands: operands, payload: rms})
	return true
}

// foldIndexedGate reads the selected time rows at their point of use.
// The gate and shift can have different runtime row overrides.
func foldIndexedGate(context *rewriteContext, node, residual, branch, update, gate *tensor.Tensor) bool {
	compiled := context.compiled
	rows := func(t *tensor.Tensor) bool {
		return t.Op == tensor.OpGetRows && t.Inputs[0].Type == dtype.F32 && t.Shape.Equal(node.Shape) &&
			context.fusableIntermediate(t, 1) && compiled.fusions[t] == nil
	}
	if !rows(gate) || node.Attrs != nil || branch.Attrs != nil {
		return false
	}
	f := gatedBiasAddFusion{hasGate: true, gateRows: compiled.orderIndexes[gate]}
	operands := []*tensor.Tensor{residual, update}
	parts := []*tensor.Tensor{branch, gate}
	if context.fusableIntermediate(node, 1) && len(context.consumers[node]) == 1 {
		sum := context.consumers[node][0]
		if sum.Op == tensor.OpAdd && sum.Attrs == nil && sum.Inputs[0] == node && rows(sum.Inputs[1]) && compiled.fusions[sum] == nil {
			shift := sum.Inputs[1]
			f.hasBias, f.shiftRows = true, compiled.orderIndexes[shift]
			operands = append(operands, shift.Inputs[0])
			parts = append(parts, node, shift)
			node = sum
		}
	}
	compiled.setFusion(node, &compiledFusion{kind: compiledFusionGatedBiasAdd, operands: append(operands, gate.Inputs[0]), payload: f})
	skip(compiled, parts)
	return true
}

// applyGatedBiasAddRewrite folds residual + (projection + bias) * gate (with
// optional bias and/or optional gate) into one gated_bias_add_f32 kernel pass.
func applyGatedBiasAddRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		if node.Op != tensor.OpAdd || len(node.Inputs) != 2 || compiled.fusions[node] != nil || node.Shape.Rank < 2 {
			continue
		}
		if _, skipped := compiled.skipped[node]; skipped {
			continue
		}
		// Keep rounded BF16 chains for applyGatedAddRewrite / applyRoundedElementwiseRewrite.
		roundedConsumer := false
		for _, c := range context.consumers[node] {
			if c.Op == tensor.OpBF16Round {
				roundedConsumer = true
				break
			}
		}
		if roundedConsumer {
			continue
		}
		matched := false
		for _, order := range [2][2]int{{0, 1}, {1, 0}} {
			residual, branch := node.Inputs[order[0]], node.Inputs[order[1]]
			if !residual.Shape.Equal(node.Shape) || !branch.Shape.Equal(node.Shape) {
				continue
			}
			// Pattern 1: Add(residual, Multiply(Add(proj, bias), gate)) or Add(residual, Multiply(proj, gate))
			if branch.Op == tensor.OpMultiply && len(branch.Inputs) == 2 && context.fusableIntermediate(branch, 1) && compiled.fusions[branch] == nil {
				update, gate := branch.Inputs[0], branch.Inputs[1]
				if !update.Shape.Equal(node.Shape) {
					update, gate = gate, update
				}
				if update.Shape.Equal(node.Shape) && foldIndexedGate(context, node, residual, branch, update, gate) {
					matched = true
					break
				}
				if update.Shape.Equal(node.Shape) && modulationVectorFor(node, gate) {
					if foldGatedRMS(context, node, residual, branch, update, gate) {
						matched = true
						break
					}
					var proj, bias *tensor.Tensor
					parts := []*tensor.Tensor{branch}
					if update.Op == tensor.OpAdd && len(update.Inputs) == 2 && context.fusableIntermediate(update, 1) && compiled.fusions[update] == nil {
						p, b := update.Inputs[0], update.Inputs[1]
						if !p.Shape.Equal(node.Shape) {
							p, b = b, p
						}
						if p.Shape.Equal(node.Shape) && modulationVectorFor(node, b) {
							proj, bias = p, b
							parts = append(parts, update)
						}
					}
					if proj == nil {
						proj = update
					}
					operands := []*tensor.Tensor{residual, proj}
					if bias != nil {
						operands = append(operands, bias)
					}
					operands = append(operands, gate)
					compiled.setFusion(node, &compiledFusion{
						kind:     compiledFusionGatedBiasAdd,
						operands: operands,
						payload:  gatedBiasAddFusion{hasBias: bias != nil, hasGate: true},
					})
					skip(compiled, parts)
					matched = true
					break
				}
			}
			// Pattern 2: Add(residual, Add(proj, bias))
			if branch.Op == tensor.OpAdd && len(branch.Inputs) == 2 && context.fusableIntermediate(branch, 1) && compiled.fusions[branch] == nil {
				proj, bias := branch.Inputs[0], branch.Inputs[1]
				if !proj.Shape.Equal(node.Shape) {
					proj, bias = bias, proj
				}
				if proj.Shape.Equal(node.Shape) && modulationVectorFor(node, bias) {
					compiled.setFusion(node, &compiledFusion{
						kind:     compiledFusionGatedBiasAdd,
						operands: []*tensor.Tensor{residual, proj, bias},
						payload:  gatedBiasAddFusion{hasBias: true, hasGate: false},
					})
					skip(compiled, []*tensor.Tensor{branch})
					matched = true
					break
				}
			}
		}
		_ = matched
	}
}

// noStagingBetween reports whether no unskipped node strictly between producer
// and lastConsumer in compiled order overwrites blas.staging.
func (context *rewriteContext) noStagingBetween(producer, lastConsumer, consumerInput *tensor.Tensor) bool {
	compiled := context.compiled
	start := compiled.orderIndexes[producer]
	end := compiled.orderIndexes[lastConsumer]
	if end <= start {
		return false
	}
	for idx := start + 1; idx < end; idx++ {
		mid := context.order[idx]
		if mid.Op == tensor.OpInput {
			continue
		}
		if _, skipped := compiled.skipped[mid]; skipped {
			continue
		}
		if f := compiled.fusions[mid]; f != nil {
			switch f.kind {
			case compiledFusionBF16Linear, compiledFusionBF16GeluLinear:
				return false
			case compiledFusionLayerNormModulate:
				if f.layerNorm().emitBF16 {
					return false
				}
			case compiledFusionBF16Attention:
				if f.bf16Attention().emitBF16 {
					return false
				}
			}
		}
		if mid.Op == tensor.OpMulMat && mid.Inputs[1] != consumerInput {
			return false
		}
		if mid.Op == tensor.OpGatedDeltaNet || mid.Op == tensor.OpConv2D {
			return false
		}
	}
	return true
}

// applyBF16StageEmitRewrite redirects LayerNormModulate and flash BF16
// attention directly into BF16 tensor-core staging when every consumer is a
// BF16 tensor-core MulMat (or BF16GeluLinear) with no intervening staging
// overwrite, removing both the F32 arena buffer and every consumer's f32_to_bf16
// pack.
func applyBF16StageEmitRewrite(context *rewriteContext) {
	compiled := context.compiled
	for _, node := range context.order {
		descriptor := compiled.fusions[node]
		if descriptor == nil {
			continue
		}
		if _, retained := context.outputSet[node]; retained {
			continue
		}
		var targetNode *tensor.Tensor
		switch descriptor.kind {
		case compiledFusionLayerNormModulate:
			if node.Shape.Rank != 2 {
				continue
			}
			targetNode = node
		case compiledFusionBF16Attention:
			f := descriptor.bf16Attention()
			if !f.registers || f.native || f.int8 || f.causal || f.query.Shape.Dims[0] != uint64(attentionBF16Width) {
				continue
			}
			if node.Shape.Rank == 2 {
				targetNode = node
			} else if len(context.consumers[node]) == 1 {
				if reshape := context.consumers[node][0]; reshape.Op == tensor.OpReshape && reshape.Shape.Rank == 2 &&
					context.fusableIntermediate(reshape, 1) {
					targetNode = reshape
				}
			}
		default:
			continue
		}
		if targetNode == nil {
			continue
		}
		consumers := context.consumers[targetNode]
		if len(consumers) == 0 {
			continue
		}
		var lastConsumer *tensor.Tensor
		lastIndex := -1
		eligible := true
		for _, c := range consumers {
			// A skipped MulMat may have been absorbed into BF16GeluLinear.
			target := c
			if _, skipped := compiled.skipped[c]; skipped {
				if len(context.consumers[c]) != 1 {
					eligible = false
					break
				}
				found := false
				for parent, f := range compiled.fusions {
					if f.kind == compiledFusionBF16GeluLinear && f.bf16GeluLinear().projection == c {
						target = parent
						found = true
						break
					}
				}
				if !found {
					eligible = false
					break
				}
			} else if c.Op != tensor.OpMulMat || c.Inputs[1] != targetNode ||
				!tensorCoreMulMat(c) || c.Inputs[0].Type != dtype.BF16 ||
				c.Inputs[1].Shape.Dims[1] <= 1 || nativeDecodeSpanFits(bf16ScalarBytes(), uint32(c.Inputs[1].Shape.Dims[1])) {
				eligible = false
				break
			}
			if idx := compiled.orderIndexes[target]; idx > lastIndex {
				lastIndex = idx
				lastConsumer = target
			}
		}
		if !eligible || lastConsumer == nil || !context.noStagingBetween(node, lastConsumer, targetNode) {
			continue
		}
		if compiled.stagedOnly == nil {
			compiled.stagedOnly = make(map[*tensor.Tensor]struct{})
		}
		switch descriptor.kind {
		case compiledFusionLayerNormModulate:
			norm := descriptor.layerNorm()
			norm.emitBF16 = true
			descriptor.payload = norm
		case compiledFusionBF16Attention:
			attention := descriptor.bf16Attention()
			attention.emitBF16, attention.stagedTarget = true, targetNode
			descriptor.payload = attention
		}
		compiled.stagedOnly[node] = struct{}{}
		if targetNode != node {
			compiled.stagedOnly[targetNode] = struct{}{}
		}
	}
}

func (context *rewriteContext) compileDependencies() {
	for node, descriptor := range context.compiled.fusions {
		for _, operand := range descriptor.operands {
			if _, skipped := context.compiled.skipped[operand]; skipped {
				continue
			}
			if _, elided := context.compiled.elided[operand]; elided {
				continue
			}
			context.dependency[node] = append(context.dependency[node], operand)
		}
	}
}

func activatedGateKindFor(node *tensor.Tensor) (activatedGateKind, bool) {
	if node == nil || len(node.Inputs) != 1 {
		return 0, false
	}
	if _, native := node.Attrs.(tensor.NativeMathAttributes); native {
		return 0, false
	}
	switch node.Op {
	case tensor.OpSiLU:
		return activatedGateSiLU, true
	case tensor.OpSigmoid:
		return activatedGateSigmoid, true
	default:
		return 0, false
	}
}

// rmsWeightRows reports the rows of an F32 weight the normalization's rows
// take in turn: one row of its width, or [width, k] over a
// [width, k, tokens] normalization, row r taking weight row r mod k, as a
// gated hyper-connection mix weighs each of its streams.
func rmsWeightRows(normalization, weight *tensor.Tensor) (uint64, bool) {
	if normalization == nil || weight == nil || len(normalization.Inputs) != 1 || weight.Type != dtype.F32 {
		return 0, false
	}
	width := normalization.Shape.Dims[0]
	elements, err := weight.Shape.Elements()
	if err != nil || weight.Shape.Dims[0] != width {
		return 0, false
	}
	if elements == width {
		return 1, true
	}
	shape := normalization.Shape
	return weight.Shape.Dims[1], weight.Shape.Rank == tensor.PairedExtent && shape.Rank == tensor.TripleExtent &&
		weight.Shape.Dims[1] == shape.Dims[1] && weight.Shape.Dims[1] <= math.MaxUint32
}

// q8Source is the tensor whose Q8_0 input blocks serve node's: node, or the
// tensor its reshapes view, whose values they hold in the same order.
func q8Source(node *tensor.Tensor) *tensor.Tensor {
	for node != nil && node.Op == tensor.OpReshape && len(node.Inputs) == 1 {
		node = node.Inputs[0]
	}
	return node
}

// Realita reads the whole history as one table. Copy each contiguous
// BF16 input once into its final row range. Leave the gather untouched
// because its row numbers can change between executions.
func applyCacheRowsRewrite(c *rewriteContext) {
	isJoin := func(n *tensor.Tensor) bool {
		return n.Op == tensor.OpConcat && n.Type == dtype.BF16 && n.Shape.Rank == 2 &&
			n.Attrs.(tensor.ConcatAttributes).Axis == 1 && c.fusableIntermediate(n, 1) && c.compiled.fusions[n] == nil
	}
	for _, read := range c.order {
		if read.Op != tensor.OpGetRows || !isJoin(read.Inputs[0]) {
			continue
		}
		table := read.Inputs[0]
		var inputs, joins []*tensor.Tensor
		left := table
		for isJoin(left) && left.Inputs[1].Op == tensor.OpInput {
			joins = append(joins, left)
			inputs = append(inputs, left.Inputs[1])
			left = left.Inputs[0]
		}
		if len(joins) < 2 || left.Op != tensor.OpInput {
			continue
		}
		inputs = append(inputs, left)
		slices.Reverse(inputs)
		fusion := &compiledFusion{kind: compiledFusionCacheRows, operands: inputs}
		for _, part := range inputs {
			fusion.cacheCounts = append(fusion.cacheCounts, shapeCount32(part.Shape))
		}
		c.compiled.setFusion(table, fusion)
		if c.compiled.skipped == nil {
			c.compiled.skipped = make(map[*tensor.Tensor]struct{})
		}
		for _, join := range joins[1:] {
			c.compiled.skipped[join] = struct{}{}
		}
	}
}
