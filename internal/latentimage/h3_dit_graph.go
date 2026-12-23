package latentimage

import (
	"fmt"
	"math"

	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

const (
	h3TextWidth = h3QwenWidth
	h3Hidden    = 5376
	h3Heads     = 56
	h3HeadWidth = 128
	h3Inner     = h3Heads * h3HeadWidth
	h3Feed      = 14336
	h3Layers    = 50
)

// h3Graph shares the refiner and DiT block construction. Only the DiT uses
// time modulation, partial rotary positions and ConvRot projections.
type h3Graph struct {
	rotaryGraph
	weights                                       tensor.WeightBindings
	text, latent, refs, time, heads, rope, output *tensor.Tensor
	unit                                          *tensor.Tensor
	// audio, sounds and audioOut are the audio stream of the audio-video model (compileH3AV): its target rows, the
	// reference rows pinned ahead of them and its velocity.
	audio, sounds, audioOut *tensor.Tensor
	mod                     []uint32
	// convRot multiplies a block's four projections in int8 as the checkpoint holds them, and attend8 attends in int8
	// where the checkpoint declares comfy_kitchen's attention.
	convRot, attend8 bool
	// measured takes the arithmetic recorded stage by stage from ComfyUI 892d255e7 running PRISM (ref2va-sample): its
	// mixed-precision loader holds every plain projection's weight and bias in BF16 whatever the file holds, torch's
	// rms_norm rounds a weighted norm once, and comfy_kitchen's fused kernel rounds a head's weighted norm before it
	// rotates it. The image graph keeps the arithmetic its kept draw was made with.
	measured bool
}

func newH3Graph(rows int, matrix dtype.Type) *h3Graph {
	g := &h3Graph{}
	g.b = tensor.NewBuilder()
	setBuilderMatmulCompute(g.b, matrix)
	g.bind = tensor.WeightInputs{Builder: g.b, Bindings: &g.weights, MatrixType: matrix}
	g.storage, g.epsilon, g.sequence = dtype.BF16, 1e-5, uint64(rows)
	return g
}

func compileH3Refiner(rows int) (*h3Graph, error) {
	return newH3Graph(rows, dtype.BF16).refiner()
}

func (g *h3Graph) refiner() (*h3Graph, error) {
	g.text = g.b.Input("hidden", dtype.F32, tensor.MustShape(h3TextWidth, g.sequence))
	var x *tensor.Tensor
	if g.measured {
		x = g.round(g.dense("condition_proj", g.round(g.text), h3Hidden))
	} else {
		x = g.linear("condition_proj", g.round(g.text), h3TextWidth, h3Hidden, true)
	}
	for i := range 2 {
		x = g.block(fmt.Sprintf("token_refiner.blocks.%d.", i), x)
	}
	g.output = g.norm("token_refiner.final_norm", x, h3Hidden)
	return g, g.b.Err()
}

func compileH3DiT(p h3Layout) (*h3Graph, error) {
	g := newH3Graph(len(p.mod), dtype.F32)
	g.convRot, g.attend8 = true, true
	b := g.b
	g.mod = p.mod
	target := uint64(p.target)
	g.text = b.Input("refined", dtype.F32, tensor.MustShape(h3Hidden, uint64(p.text)))
	g.latent = b.Input("latent", dtype.F32, tensor.MustShape(h3Features, target))
	// BaseModel casts the sampler input to BF16, but preserves FP32
	// conditioning latents inside the reference payload.
	images := g.round(g.latent)
	times := uint64(1)
	if len(p.refs) > 0 {
		g.refs = b.Input("references", dtype.F32, tensor.MustShape(h3Features, uint64(len(p.refs)/h3Features)))
		images = b.Concat(g.refs, images, 1)
		times++
	}
	g.time = b.Input("time", dtype.F32, tensor.MustShape(h3TimeWidth, times))
	g.heads = b.Input("heads", dtype.F32, tensor.MustShape(h3Bank))
	g.unit = b.FlatSlice(g.heads, 0, 1)
	g.rope = b.Input("rotation", dtype.F32, tensor.MustShape(96, 1, g.sequence))
	rotation := g.round(g.rope)
	g.sine, g.cosine = g.part(rotation, 0, 48), g.part(rotation, 48, 48)
	dense := flowDense(g.bind)
	x := b.Concat(g.text, g.round(dense("video_patch_proj", images, h3Hidden)), 1)
	for i := range h3Layers {
		x = g.block(fmt.Sprintf("blocks.%d.", i), x)
	}
	// Only the target rows and timestep reach the final layer. Its scale,
	// shift and head projections operate in F32.
	x = b.FlatSlice(x, (g.sequence-target)*h3Hidden, h3Hidden, target)
	x = g.norm("final_layer.norm", x, h3Hidden)
	m := dense("final_layer.adaln_proj.linear", b.FlatSlice(g.time, 0, h3TimeWidth, 1), 2*h3Hidden)
	shift, scale := b.FlatSlice(m, 0, h3Hidden), b.FlatSlice(m, h3Hidden, h3Hidden)
	x = b.Add(b.Multiply(x, b.Add(scale, g.unit)), shift)
	weight := g.bind.Input("final_layer.video_out.weight", h3Hidden, h3Features*h3Bank)
	bias := g.bind.Input("final_layer.video_out.bias", h3Features*h3Bank)
	v := b.Add(b.MulMat(g.blend(weight, h3Hidden, h3Features), x), g.blend(bias, h3Features))
	g.output = b.Scale(g.round(v), -1)
	return g, b.Err()
}

// blend forms one F32 projection from the base head and the selected deltas.
func (g *h3Graph) blend(bank *tensor.Tensor, shape ...uint64) *tensor.Tensor {
	b := g.b
	size := bank.Shape.Dims[0] * bank.Shape.Dims[1] / h3Bank
	result := b.FlatSlice(bank, 0, shape...)
	for i := uint64(1); i < g.heads.Shape.Dims[0]; i++ {
		delta := b.FlatSlice(bank, i*size, shape...)
		result = b.Add(result, b.Multiply(delta, b.FlatSlice(g.heads, i, 1)))
	}
	return result
}

// rotateHead pairs channels 0..47 with 48..95. The final 32 only see RMSNorm.
func (g *h3Graph) rotateHead(x *tensor.Tensor) *tensor.Tensor {
	b := g.b
	left, right := g.part(x, 0, 48), g.part(x, 48, 48)
	a := b.Add(b.Multiply(left, g.cosine), b.Scale(b.Multiply(right, g.sine), -1))
	c := b.Add(b.Multiply(left, g.sine), b.Multiply(right, g.cosine))
	return g.round(b.Concat(b.Concat(a, c, 0), g.part(x, 96, 32), 0))
}

func (g *h3Graph) block(prefix string, x *tensor.Tensor) *tensor.Tensor {
	b := g.b
	var mod *tensor.Tensor
	if g.time != nil {
		// Each timestep has three modality rows, each holding six vectors.
		m := g.dense(prefix+"adaln_proj.linear", g.time, 3*jointModulationFields*h3Hidden)
		mod = b.Reshape(g.round(m), jointModulationFields*h3Hidden, 3*g.time.Shape.RowCount())
	}
	field := func(i uint64) *tensor.Tensor {
		return b.GetRows(g.part(mod, i*h3Hidden, h3Hidden), g.mod)
	}
	before := func(name string, i uint64) *tensor.Tensor {
		h := g.norm(prefix+name, x, h3Hidden)
		if mod != nil {
			h = g.modulate(h, field(i), field(i+1), g.unit)
		}
		return h
	}
	after := func(delta *tensor.Tensor, i uint64) *tensor.Tensor {
		if mod != nil {
			delta = b.Multiply(delta, field(i))
		}
		return g.round(b.Add(x, delta))
	}
	project := func(name string, h *tensor.Tensor, in, out uint64) *tensor.Tensor {
		if !g.convRot {
			return g.linear(prefix+name, h, in, out, false)
		}
		return b.MulMat(g.bind.InputOf(dtype.I8ConvRot, prefix+name+".weight", in, out), h)
	}
	qkv := project("attn.qkv_proj", before("norm1", jointAttentionShift), h3Hidden, 3*h3Inner)
	heads := func(offset uint64) *tensor.Tensor {
		return b.GroupSlice(qkv, offset, h3HeadWidth, h3Heads, h3HeadWidth)
	}
	qk := func(name string, h *tensor.Tensor) *tensor.Tensor {
		if g.rope == nil {
			return g.norm(prefix+name, h, h3HeadWidth)
		}
		if g.measured {
			return g.rotateHead(g.norm(prefix+name, h, h3HeadWidth))
		}
		// The fused split-half kernel retains F32 normalized values until rotation.
		weight := g.bind.Input(prefix+name+".weight", h3HeadWidth)
		return g.rotateHead(b.Multiply(b.RMSNormNativeMean(h, g.epsilon), weight))
	}
	q, k, v := qk("attn.q_norm", heads(0)), qk("attn.k_norm", heads(h3Inner)), heads(2*h3Inner)
	if g.measured && !g.attend8 {
		// Three rounded heads fuse into the BF16 attention kernel, the nearest to torch's flash kernel.
		v = g.round(v)
	}
	attn := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(h3HeadWidth)), Int8: g.attend8})
	h := b.Reshape(g.round(attn), h3Inner, g.sequence)
	x = after(project("attn.out_proj", h, h3Inner, h3Hidden), jointAttentionGate)
	ff := project("mlp.fc1", before("norm2", jointFeedShift), h3Hidden, 2*h3Feed)
	gate, up := g.part(ff, 0, h3Feed), g.part(ff, h3Feed, h3Feed)
	h = g.round(b.Multiply(g.round(b.SiLU(gate)), up))
	return after(project("mlp.fc2", h, h3Feed, h3Hidden), jointFeedGate)
}

// dense is a plain projection and its bias over the graph's matrices.
func (g *h3Graph) dense(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
	if !g.measured {
		return flowDense(g.bind)(name, x, out)
	}
	weight := g.round(g.bind.Input(name+".weight", x.Shape.ContiguousExtent(), out))
	return g.b.Add(g.b.MulMat(weight, x), g.round(g.bind.Input(name+".bias", out)))
}

// norm is the rotary graph's weighted RMS norm.
func (g *h3Graph) norm(name string, x *tensor.Tensor, channels uint64) *tensor.Tensor {
	if !g.measured {
		return g.rotaryGraph.norm(name, x, channels)
	}
	return g.weighted(x, g.round(g.bind.Input(name+".weight", channels)))
}

// weighted is the measured RMS norm of x times weight.
func (g *h3Graph) weighted(x, weight *tensor.Tensor) *tensor.Tensor {
	return g.round(g.b.Multiply(g.b.RMSNormNativeMean(x, g.epsilon), weight))
}
