package latentimage

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"

	"overgo/internal/checked"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// The pinned MOSS _situ contract bounds gate and hidden magnitudes independently.
// These constants belong to that arithmetic and change only with its source contract.
const (
	refinementGateBound   = 4
	refinementHiddenBound = 25
)

type rotaryGraph struct {
	probe                                           *projectionNodes
	b                                               *tensor.Builder
	bind                                            tensor.WeightInputs
	storage                                         dtype.Type
	epsilon                                         float32
	width, heads, headWidth, sequence, intermediate uint64
	sine, cosine                                    *tensor.Tensor
	// valueScale scales each row's attention value in the joint blocks (a weighted prompt's rows), none for a graph
	// that weights nothing.
	valueScale *tensor.Tensor
	// eightBit computes the attention in 8 bits (tensor.AttentionAttributes.EightBit), from F32 heads with no storage
	// round before it.
	eightBit bool
	// registers keeps the BF16 attention's scores in registers (tensor.AttentionAttributes.ScoresInRegisters).
	registers bool
	// int8Attention are the joint layers whose attention is comfy_kitchen's int8 attention (tensor.AttentionAttributes.Int8), as the
	// transformer's file declares it (int8AttentionLayers); none for a file that declares none.
	int8Attention map[int]bool
	// attended is the last joint block's attention output (rotaryJointProgram.attention).
	attended *tensor.Tensor
	// int8 are the joint projections' weights the int8 ConvRot file holds so (convRotProjections), held as it stores them
	// and multiplied as comfy_kitchen's int8_linear does (dtype.I8ConvRot); any other is read as its file holds it.
	int8 map[string]bool
	// adapters patch the graph's projections and weights unmerged (mediaAdapter), each its tensors bound from its file
	// and scaled by a strength of its own fed each run, in the order a request names them; none for a graph without one.
	// A projection held in int8 that adapters patch by pairs alone is read with them merged in (merged) instead.
	adapters []graphAdapter
	// merged are the projections the graph reads with their adapters' pairs merged into their int8 weights, which a
	// program binds as the merge makes them (bindMerged), shared by the graph's copies.
	merged *[]mergedProjection
}

// mergedProjection is a joint projection the graph reads with its adapters' pairs merged into its int8 ConvRot weight,
// as ComfyUI merges a LoRA into one (moss-int8-adapters): the graph input the merge is bound to, named for the weight,
// and the pairs, each with the index of its adapter among the request's, in their order.
type mergedProjection struct {
	input *tensor.Tensor
	pairs []mergedPair
}

// mergedPair is one adapter's pair a merged projection takes, by the adapter's index among the request's.
type mergedPair struct {
	adapter int
	patch   lowRankPatch
}

// rotaryOptions are what a rotary program computes beside its weights: its attention in 8 bits, or in BF16 with its
// scores in registers, the joint layers whose attention is comfy_kitchen's int8 attention, its joint projections in int8
// as an int8 ConvRot file holds them, and its adapters, in the order a request names them.
type rotaryOptions struct {
	probe               *projectionProbe
	eightBit, registers bool
	int8                map[string]bool
	int8Attention       map[int]bool
	adapters            []*mediaAdapter
	// refinedText takes the text rows refined, an input a sampling binds once a branch (rotaryTextProgram), in place of
	// the text refiner in every pass, which reads no timestep and no latent (SQA-422).
	refinedText bool
}

// graphAdapter is one adapter a rotary graph applies: its patches, its tensors' inputs, bound from its file, the scalar
// fed each run as its strength, and the place its inputs' names carry (none for the first, adapterPlace and its number
// for each after it), since two files name the same projection's tensors alike.
type graphAdapter struct {
	adapter  *mediaAdapter
	inputs   tensor.WeightInputs
	strength *tensor.Tensor // nil for the fixed unit-strength H3 turbo adapter
	place    string
}

// adapterStrengthInput names the scalar fed each run as an adapter's strength, its place after it.
const adapterStrengthInput = "adapter_strength"

// adapterPlace opens an adapter's place in the name of each of its inputs after the first adapter's.
const adapterPlace = "@"

// use takes the options into the graph, binding each adapter's tensors into its bindings, and gives each adapter's
// strength input.
func (g *rotaryGraph) use(options rotaryOptions, bindings []tensor.WeightBindings) []*tensor.Tensor {
	g.eightBit, g.registers, g.int8, g.int8Attention = options.eightBit, options.registers, options.int8, options.int8Attention
	strengths := make([]*tensor.Tensor, len(options.adapters))
	for index, adapter := range options.adapters {
		place := ""
		if index > 0 {
			place = adapterPlace + strconv.Itoa(index)
		}
		strengths[index] = g.b.Input(adapterStrengthInput+place, dtype.F32, tensor.MustShape(tensor.SingletonExtent))
		g.adapters = append(g.adapters, graphAdapter{adapter: adapter, place: place, strength: strengths[index],
			inputs: tensor.WeightInputs{Builder: g.b, Bindings: &bindings[index], MatrixType: dtype.F32}})
	}
	return strengths
}

// patched adds to a weight or bias each adapter's full difference of it times its strength, where it has one.
func (g *rotaryGraph) patched(name string, weight *tensor.Tensor, dimensions ...uint64) *tensor.Tensor {
	for _, applied := range g.adapters {
		if diff, held := applied.adapter.diffs[name]; held {
			weight = g.b.Add(weight, g.b.Multiply(applied.input(diff, dimensions...), applied.strength))
		}
	}
	return weight
}

// input is the graph input of the adapter's tensor named name in its file, at the adapter's place, one for every
// projection that reads it (a fused pair's down).
func (a graphAdapter) input(name string, dimensions ...uint64) *tensor.Tensor {
	name += a.place
	if held := a.inputs.Bindings.Node(name); held != nil {
		return held
	}
	return a.inputs.Input(name, dimensions...)
}

// lowRank is the adapters' branches of a projection reading in values summed, each s * scale * (x down) up at F32, or
// none. A branch reading another width than a weight an adapter replaced at in is left out, as ComfyUI leaves a LoRA
// whose difference cannot take its weight's shape (comfy/weight_adapter/lora.py calculate_weight logs the error and
// keeps the weight): the SFT adapter's patch of the patch embedder reads the latent's 128 channels where moss-control,
// before it in the depth Turbo section's stack, widened the embedder to 384 (moss-eight-step).
func (g *rotaryGraph) lowRank(name string, x *tensor.Tensor, in, out uint64) *tensor.Tensor {
	var sum *tensor.Tensor
	for _, applied := range g.adapters {
		patch, held := applied.adapter.lowRank[name]
		if !held || patch.in != in && g.replacedWidth(name+".weight") == in {
			continue
		}
		// The projection owns both widths. Bind the stored factors against
		// those dimensions before a malformed adapter can change the graph.
		down := applied.input(patch.down, in, patch.rank)
		up := applied.input(patch.upInputName(), patch.rank, out)
		branch := g.b.MulMatWithCompute(up, g.b.MulMatWithCompute(down, x, tensor.MulMatComputeExact), tensor.MulMatComputeExact)
		if applied.strength != nil {
			branch = g.b.Multiply(g.b.Scale(branch, float32(patch.scale)), applied.strength)
		}
		if sum == nil {
			sum = branch
		} else {
			sum = g.b.Add(sum, branch)
		}
	}
	return sum
}

func newRotaryGraph(t TransformerSpec, epsilon float32, tokens int, storage dtype.Type, weights *tensor.WeightBindings) (*rotaryGraph, error) {
	if !checked.PositiveInts(t.Hidden, t.Heads, t.HeadDim, t.Intermediate, tokens) || t.Hidden%t.Heads != 0 || t.Hidden/t.Heads != t.HeadDim || t.HeadDim%tensor.PairedExtent != 0 || !checked.PositiveFinite32(epsilon) || (storage != dtype.F32 && storage != dtype.BF16) {
		return nil, errors.New("rotary graph: invalid geometry, epsilon or storage")
	}
	b := tensor.NewBuilder()
	setBuilderMatmulCompute(b, storage)
	return &rotaryGraph{b: b, bind: tensor.WeightInputs{Builder: b, Bindings: weights, MatrixType: storage}, merged: new([]mergedProjection), storage: storage, epsilon: epsilon, width: uint64(t.Hidden), heads: uint64(t.Heads), headWidth: uint64(t.HeadDim), sequence: uint64(tokens), intermediate: uint64(t.Intermediate)}, nil
}
func (g *rotaryGraph) round(x *tensor.Tensor) *tensor.Tensor {
	if g.storage == dtype.BF16 {
		return g.b.BF16RoundNative(x)
	}
	return x
}

// projection is a joint block's projection with no bias, which an int8 ConvRot file holds in int8: where the graph's
// int8 weights name it, its weight is held as the file holds it and multiplied as comfy_kitchen's int8_linear
// multiplies it (dtype.I8ConvRot, moss-int8), with the pairs of the adapters that patch it merged in as ComfyUI merges
// them (mergedProjection); where an adapter replaces it, or the file holds it otherwise, it is read as linear holds it.
// The int8 product's epilogue rounds each entry to BF16 (int8_convrot_product_bf16_f32), so the graph asks no rounding
// of it, which had been a kernel reading and writing the product for no change of a bit (moss-fusion/copies).
func (g *rotaryGraph) projection(name string, x *tensor.Tensor, in, out uint64) *tensor.Tensor {
	weight := name + ".weight"
	if !g.int8Projection(name) {
		return g.linear(name, x, in, out, false)
	}
	var pairs []mergedPair
	for index, applied := range g.adapters {
		if patch, patched := applied.adapter.lowRank[name]; patched {
			pairs = append(pairs, mergedPair{adapter: index, patch: patch})
		}
	}
	if len(pairs) == 0 {
		return g.b.MulMat(g.bind.InputOf(dtype.I8ConvRot, weight, in, out), x)
	}
	input := g.b.Input(weight, dtype.I8ConvRot, tensor.MustShape(in, out))
	*g.merged = append(*g.merged, mergedProjection{input: input, pairs: pairs})
	return g.b.MulMat(input, x)
}

// int8Projection says the projection of name multiplies in int8 (projection): the graph's int8 weights name it and no
// adapter replaces it.
func (g *rotaryGraph) int8Projection(name string) bool {
	weight := name + ".weight"
	return g.int8[weight] && !slices.ContainsFunc(g.adapters, func(applied graphAdapter) bool {
		_, replaced := applied.adapter.replaced[weight]
		return replaced
	})
}

// feedActivation is the SiTU a block's feed-down of name reads of its up-and-gate product fused: where the feed-down
// multiplies in int8 (int8Projection), as comfy_kitchen's int8 quantizer computes it (Builder.MOSSSituHalves), since
// ComfyUI's int8 linear takes it with its product (comfy.ops.linear_input_act); else MOSS's module's chain, each step
// rounded to BF16 (situ), as ComfyUI's module runs it over BF16 weights (moss-situ-prologue).
func (g *rotaryGraph) feedActivation(name string, fused *tensor.Tensor) *tensor.Tensor {
	if g.int8Projection(name) {
		return g.b.MOSSSituHalves(fused)
	}
	return g.situ(g.part(fused, tensor.FirstOffset, g.intermediate), g.part(fused, g.intermediate, g.intermediate))
}

func (g *rotaryGraph) linear(name string, x *tensor.Tensor, in, out uint64, bias bool) *tensor.Tensor {
	weight := g.weight(name+".weight", in, out)
	y := g.b.MulMat(weight, x)
	if branch := g.lowRank(name, x, in, out); branch != nil {
		y = g.b.Add(y, branch)
	}
	if bias {
		y = g.b.Add(y, g.round(g.patched(name+".bias", g.weight(name+".bias", out), out)))
	}
	y = g.round(y)
	if p := g.probe; p != nil && name == p.Site {
		if p.donorOutput != nil && y != nil {
			p.nativeOutput = y
			y = g.b.GetRows(g.b.Concat(y, p.donorOutput, 1), p.gather)
		} else if len(p.Activation) != 0 && y != nil {
			p.delta = g.b.Input(name+".delta", dtype.F32, y.Shape)
			y = g.round(g.b.Add(y, p.delta))
		}
		p.input, p.weight, p.output = x, weight, y
	}
	return y
}

// weight is the graph input of a weight or bias: the replacement of the adapter that names one, read from its file in
// the model's own storage, since it stands in the model's weight's place, else the model's. At most one adapter
// replaces a weight (replacedTwice).
func (g *rotaryGraph) weight(name string, dimensions ...uint64) *tensor.Tensor {
	if g.probe != nil && g.probe.donorOutput != nil {
		return g.bind.Bindings.Node(name)
	}
	for _, applied := range g.adapters {
		if replaced, held := applied.adapter.replaced[name]; held {
			stored := replaced.tensor + applied.place
			if node := applied.inputs.Bindings.Node(stored); node != nil {
				return node
			}
			return tensor.WeightInputs{Builder: g.b, Bindings: applied.inputs.Bindings, MatrixType: g.bind.MatrixType}.Input(stored, dimensions...)
		}
	}
	return g.bind.Input(name, dimensions...)
}

// replacedWidth is the width of the input a weight an adapter replaces reads, 0 where none replaces it.
func (g *rotaryGraph) replacedWidth(name string) uint64 {
	for _, applied := range g.adapters {
		if replaced, held := applied.adapter.replaced[name]; held && len(replaced.shape) == tensor.PairedExtent {
			return replaced.shape[1]
		}
	}
	return 0
}

// replacedTwice is a weight two of adapters replace, which no graph can read from both; empty where none is.
func replacedTwice(adapters []*mediaAdapter) string {
	replacing := map[string]bool{}
	for _, adapter := range adapters {
		for name := range adapter.replaced {
			if replacing[name] {
				return name
			}
			replacing[name] = true
		}
	}
	return ""
}

func (g *rotaryGraph) norm(name string, x *tensor.Tensor, channels uint64) *tensor.Tensor {
	weight := g.weight(name+".weight", channels)
	if patched := g.patched(name+".weight", weight, channels); patched != weight {
		weight = g.round(patched)
	}
	return g.round(g.b.Multiply(g.round(g.b.RMSNormNativeMean(x, g.epsilon)), weight))
}
func (g *rotaryGraph) part(x *tensor.Tensor, start, count uint64) *tensor.Tensor {
	dimensions := x.Shape.Slice()
	dimensions[0] = count
	return g.b.Reshape(g.b.GroupSlice(x, start, count, tensor.SingletonExtent, count), dimensions...)
}
func (g *rotaryGraph) rotaryInput(name string) *tensor.Tensor {
	x := g.b.Input(name, dtype.F32, tensor.MustShape(g.headWidth, g.sequence))
	rope := g.round(x)
	half := g.headWidth / tensor.PairedExtent
	sine := g.b.Reshape(g.part(rope, tensor.FirstOffset, half), half, tensor.SingletonExtent, g.sequence)
	cosine := g.b.Reshape(g.part(rope, half, half), half, tensor.SingletonExtent, g.sequence)
	g.sine = g.b.Concat(sine, sine, tensor.FirstOffset)
	g.cosine = g.b.Concat(cosine, cosine, tensor.FirstOffset)
	return x
}
func (g *rotaryGraph) rotate(x *tensor.Tensor) *tensor.Tensor {
	half := g.headWidth / tensor.PairedExtent
	a, c := g.part(x, tensor.FirstOffset, half), g.part(x, half, half)
	turned := g.b.Concat(g.b.Scale(c, -tensor.UnitScale), a, tensor.FirstOffset)
	return g.round(g.b.Add(g.round(g.b.Multiply(x, g.cosine)), g.round(g.b.Multiply(turned, g.sine))))
}

// attention is the heads' attention, comfy_kitchen's int8 attention where int8 says so and 8 bits are not asked for.
func (g *rotaryGraph) attention(q, k, v *tensor.Tensor, int8 bool) *tensor.Tensor {
	if g.eightBit {
		q, k = g.rotate(q), g.rotate(k)
	} else {
		q, k, v = g.round(g.rotate(q)), g.round(g.rotate(k)), g.round(v)
	}
	int8 = int8 && !g.eightBit
	options := tensor.AttentionOptions{Scale: float32(float64(tensor.UnitScale) / math.Sqrt(float64(g.headWidth))), EightBit: g.eightBit,
		ScoresInRegisters: g.registers && !g.eightBit && !int8, Int8: int8}
	return g.b.Reshape(g.round(g.b.AttentionWithOptions(q, k, v, options)), g.width, g.sequence)
}
func (g *rotaryGraph) situ(up, gate *tensor.Tensor) *tensor.Tensor {
	boundedGate := g.round(g.b.Scale(g.round(g.b.Tanh(g.round(g.b.Scale(gate, tensor.UnitScale/refinementGateBound)))), refinementGateBound))
	boundedHidden := g.round(g.b.Scale(g.round(g.b.Tanh(g.round(g.b.Scale(up, tensor.UnitScale/refinementHiddenBound)))), refinementHiddenBound))
	return g.round(g.b.Multiply(g.round(g.b.Multiply(boundedGate, g.round(g.b.Sigmoid(gate)))), boundedHidden))
}

// compileRotaryRefinementProgram compiles biased text projection and rotary SITU blocks.
// Inputs contain one unpadded sequence and its supplied sine/cosine coefficients.
// BF16 weights retain F32 activation storage with explicit source rounding boundaries.
func compileRotaryRefinementProgram(t TransformerSpec, epsilon float32, tokens int, storage dtype.Type) (*FusionProgram, error) {
	if !checked.PositiveInts(t.TextHidden, t.RefinerTextBlocks) {
		return nil, errors.New("rotary refinement: invalid text geometry")
	}
	t.TextLayers = tensor.SingletonExtent
	p := &FusionProgram{T: t, Eps: epsilon, TextSeq: tokens, MatmulType: storage}
	g, err := newRotaryGraph(t, epsilon, tokens, storage, &p.weightInputs)
	if err != nil {
		return nil, err
	}
	b := g.b
	p.InEncoder = b.Input("encoder_hidden", dtype.F32, tensor.MustShape(uint64(t.TextHidden), g.sequence))
	p.InRoPE = g.rotaryInput("text_rotary")
	p.Fused, p.RefinementOutputs = g.refine(t, p.InEncoder)
	if e := b.Err(); e != nil {
		return nil, fmt.Errorf("rotary refinement: %w", e)
	}
	return p, nil
}

// textRows is the denoiser's text rows, context refined over the text's rotary rows, which follow image's in the graph's
// sequence: the one construction the denoiser's pass and a sampling's text program (rotaryTextProgram) both make.
func (g *rotaryGraph) textRows(t TransformerSpec, context *tensor.Tensor, image, text uint64) *tensor.Tensor {
	b := g.b
	textGraph := *g
	textGraph.sequence = text
	textGraph.sine = b.FlatSlice(g.sine, image*g.headWidth, g.headWidth, tensor.SingletonExtent, text)
	textGraph.cosine = b.FlatSlice(g.cosine, image*g.headWidth, g.headWidth, tensor.SingletonExtent, text)
	refined, _ := textGraph.refine(t, context)
	return refined
}

// rotaryTextProgram is a branch's text refined once, as the denoiser's pass refines it, for a sampling whose passes take
// it refined (rotaryOptions.refinedText): MOSS's text refiner reads the prompt and the text's rotary rows alone, no
// timestep and no latent, and had run in each of a 50-step guided request's 100 passes (SQA-422). Its graph is the
// denoiser's up to the refinement, its adapters patching the refiner's weights as the pass patched them, so its rows are
// the pass's bit for bit.
type rotaryTextProgram struct {
	probe                 *projectionNodes
	context, rope, output *tensor.Tensor
	weightInputs          tensor.WeightBindings
	adapterInputs         []tensor.WeightBindings
	strengths             []*tensor.Tensor
	merged                []mergedProjection
}

// compileRotaryTextProgram compiles the text refinement of a denoiser for height by width patches and text rows of
// conditioning, under options as the denoiser takes them.
func compileRotaryTextProgram(t TransformerSpec, epsilon float32, height, width, text int, storage dtype.Type, options rotaryOptions) (*rotaryTextProgram, error) {
	if !checked.PositiveInts(height, width, text, t.TextHidden, t.RefinerTextBlocks) {
		return nil, errors.New("rotary text: invalid geometry")
	}
	image, ok := checked.MulInt(height, width)
	if !ok {
		return nil, errors.New("rotary text: spatial size overflows")
	}
	total, ok := checked.AddInt(image, text)
	if !ok {
		return nil, errors.New("rotary text: sequence size overflows")
	}
	p := &rotaryTextProgram{}
	g, err := newRotaryGraph(t, epsilon, total, storage, &p.weightInputs)
	if err != nil {
		return nil, err
	}
	if options.probe != nil {
		if len(options.adapters) != 0 || storage != dtype.BF16 {
			return nil, errors.New("rotary text: projection readback requires native BF16 weights without adapters")
		}
		p.probe = &projectionNodes{projectionProbe: options.probe}
		g.probe = p.probe
	}
	p.adapterInputs = make([]tensor.WeightBindings, len(options.adapters))
	p.strengths = g.use(options, p.adapterInputs)
	p.context = g.b.Input("context", dtype.F32, tensor.MustShape(uint64(t.TextHidden), uint64(text)))
	p.rope = g.rotaryInput("rotary")
	if p.probe != nil && len(p.probe.positions) > 0 {
		if err := p.probe.transferSource(g, t, p.context.Shape, image, text); err != nil {
			return nil, err
		}
	}
	p.output = g.textRows(t, p.context, uint64(image), uint64(text))
	p.merged = *g.merged
	if err := g.b.Err(); err != nil {
		return nil, fmt.Errorf("rotary text: %w", err)
	}
	if p.probe != nil {
		if err := p.probe.check(); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// RotaryTextProjection names the first linear map after the frozen text encoder.
const RotaryTextProjection = "text_embedder.proj"

func (g *rotaryGraph) refine(t TransformerSpec, input *tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor) {
	b := g.b
	hidden := g.linear(RotaryTextProjection, g.round(input), uint64(t.TextHidden), g.width, true)
	var outputs []*tensor.Tensor
	for index := range t.RefinerTextBlocks {
		prefix := fmt.Sprintf("text_embedder.blocks.%d.", index)
		qkv := g.linear(prefix+"qkv", g.norm(prefix+"norm1", hidden, g.width), g.width, tensor.TripleExtent*g.width, true)
		q := g.norm(prefix+"q_norm", b.Reshape(g.part(qkv, tensor.FirstOffset, g.width), g.headWidth, g.heads, g.sequence), g.headWidth)
		k := g.norm(prefix+"k_norm", b.Reshape(g.part(qkv, g.width, g.width), g.headWidth, g.heads, g.sequence), g.headWidth)
		v := b.Reshape(g.part(qkv, tensor.PairedExtent*g.width, g.width), g.headWidth, g.heads, g.sequence)
		hidden = g.round(b.Add(hidden, g.linear(prefix+"proj", g.attention(q, k, v, false), g.width, g.width, true)))
		y := g.norm(prefix+"norm2", hidden, g.width)
		up := g.linear(prefix+"ffn_up", y, g.width, g.intermediate, true)
		gate := g.linear(prefix+"ffn_gate", y, g.width, g.intermediate, true)
		hidden = g.round(b.Add(hidden, g.linear(prefix+"ffn_down", g.situ(up, gate), g.intermediate, g.width, true)))
		outputs = append(outputs, hidden)
	}
	return hidden, outputs
}
