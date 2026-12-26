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
	// h3FeedRows is how many rows a block's feed-forward half takes at once.
	h3FeedRows = 12288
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
	// where the checkpoint declares comfy_kitchen's attention or the workflow sets it.
	convRot, attend8 bool
	// routed attends through routed key blocks where its Tau is set (compileH3AV).
	routed tensor.RoutedAttention
	stream *realitaAttention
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
	x := g.round(g.dense("condition_proj", g.round(g.text), h3Hidden))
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
	x := b.Concat(g.text, g.round(g.dense("video_patch_proj", images, h3Hidden)), 1)
	for i := range h3Layers {
		x = g.block(fmt.Sprintf("blocks.%d.", i), x)
	}
	// Only the target rows and timestep reach the final layer. Its scale,
	// shift and head projections operate in F32.
	x = b.FlatSlice(x, (g.sequence-target)*h3Hidden, h3Hidden, target)
	x = g.norm("final_layer.norm", x, h3Hidden)
	m := g.dense("final_layer.adaln_proj.linear", b.FlatSlice(g.time, 0, h3TimeWidth, 1), 2*h3Hidden)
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
	sin, cos := g.sine, g.cosine
	product := b.Multiply
	if g.stream != nil {
		// Realita rotates queries at the suffix of the keys' positions.
		if rows := x.Shape.Dims[2]; rows < sin.Shape.Dims[2] {
			start := (sin.Shape.Dims[2] - rows) * 48
			sin, cos = b.FlatSlice(sin, start, 48, 1, rows), b.FlatSlice(cos, start, 48, 1, rows)
		}
		product = func(a, b *tensor.Tensor) *tensor.Tensor { return g.round(g.b.Multiply(a, b)) }
	}
	left, right := g.part(x, 0, 48), g.part(x, 48, 48)
	a := b.Add(product(left, cos), b.Scale(product(right, sin), -1))
	c := b.Add(product(left, sin), product(right, cos))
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
	field := func(i uint64, rows []uint32) *tensor.Tensor {
		return b.GetRows(g.part(mod, i*h3Hidden, h3Hidden), rows)
	}
	weight := func(name string) *tensor.Tensor {
		return g.round(g.bind.Input(prefix+name+".weight", h3Hidden))
	}
	before := func(weight, x *tensor.Tensor, rows []uint32, i uint64) *tensor.Tensor {
		h := g.weighted(x, weight)
		if mod != nil {
			h = g.modulate(h, field(i, rows), field(i+1, rows), g.unit)
		}
		return h
	}
	after := func(x, delta *tensor.Tensor, rows []uint32, i uint64) *tensor.Tensor {
		if mod != nil {
			delta = b.Multiply(delta, field(i, rows))
		}
		return g.round(b.Add(x, delta))
	}
	// project binds a projection's weight once and returns its product, which a plain weight binds where it is taken.
	project := func(name string, in, out uint64) func(*tensor.Tensor) *tensor.Tensor {
		if !g.convRot {
			return func(h *tensor.Tensor) *tensor.Tensor { return g.linear(prefix+name, h, in, out, false) }
		}
		held := g.bind.InputOf(dtype.I8ConvRot, prefix+name+".weight", in, out)
		return func(h *tensor.Tensor) *tensor.Tensor { return b.MulMat(held, h) }
	}
	qkv := project("attn.qkv_proj", h3Hidden, 3*h3Inner)(before(weight("norm1"), x, g.mod, jointAttentionShift))
	heads := func(offset uint64) *tensor.Tensor {
		return b.GroupSlice(qkv, offset, h3HeadWidth, h3Heads, h3HeadWidth)
	}
	q := g.norm(prefix+"attn.q_norm", heads(0), h3HeadWidth)
	k := g.norm(prefix+"attn.k_norm", heads(h3Inner), h3HeadWidth)
	v := heads(2 * h3Inner)
	if g.stream != nil {
		k, v = g.stream.join(g, prefix, k, v)
	}
	if g.rope != nil {
		q, k = g.rotateHead(q), g.rotateHead(k)
	}
	if !g.attend8 {
		// Three rounded heads fuse into the BF16 attention kernel, the nearest to torch's flash kernel.
		v = g.round(v)
	}
	attn := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(h3HeadWidth)), Int8: g.attend8, Routed: g.routed})
	h := b.Reshape(g.round(attn), h3Inner, g.sequence)
	x = after(x, project("attn.out_proj", h3Inner, h3Hidden)(h), g.mod, jointAttentionGate)
	// The feed-forward half reads each row alone, and fc1's product holds 115 KB a row: an int8 ConvRot sequence takes
	// it h3FeedRows rows at a time, so what it holds at once is a run's and not the sequence's. Each product
	// quantizes a row by that row's own scale, so a run's rows come out bit for bit as the whole sequence's do.
	norm, fc1, fc2 := weight("norm2"), project("mlp.fc1", h3Hidden, 2*h3Feed), project("mlp.fc2", h3Feed, h3Hidden)
	feed := func(x *tensor.Tensor, rows []uint32) *tensor.Tensor {
		return after(x, fc2(g.gated(fc1(before(norm, x, rows, jointFeedShift)))), rows, jointFeedGate)
	}
	if !g.convRot || g.sequence <= h3FeedRows {
		return feed(x, g.mod)
	}
	var runs []*tensor.Tensor
	for start := uint64(0); start < g.sequence; start += h3FeedRows {
		count, rows := min(h3FeedRows, g.sequence-start), g.mod
		if rows != nil {
			rows = rows[start : start+count]
		}
		runs = append(runs, feed(b.FlatSlice(x, start*h3Hidden, h3Hidden, count), rows))
	}
	// Joined pairwise, a row is copied once for each halving of the runs.
	for len(runs) > 1 {
		joined := runs[:0:0]
		for i := 0; i+1 < len(runs); i += 2 {
			joined = append(joined, b.Concat(runs[i], runs[i+1], 1))
		}
		if len(runs)%2 == 1 {
			joined = append(joined, runs[len(runs)-1])
		}
		runs = joined
	}
	return runs[0]
}

// gated is SwiGLU's product of a feed-forward row's two halves, as the row's second projection reads it. ComfyUI
// 892d255e7 folds the activation into an int8 projection's quantizer, which takes the product as float32 makes it
// from the BF16 halves; before a plain projection the activated half and the product are each rounded to BF16.
func (g *h3Graph) gated(ff *tensor.Tensor) *tensor.Tensor {
	gate, up := g.part(ff, 0, h3Feed), g.part(ff, h3Feed, h3Feed)
	if g.convRot {
		return g.b.Multiply(g.b.SiLU(gate), up)
	}
	return g.round(g.b.Multiply(g.round(g.b.SiLU(gate)), up))
}

// dense is a plain projection and its bias as ComfyUI 892d255e7's mixed-precision loader holds them: in BF16 whatever
// the file holds, as a BF16 matrix already is.
func (g *h3Graph) dense(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
	weight := g.bind.Input(name+".weight", x.Shape.ContiguousExtent(), out)
	if weight.Type != dtype.BF16 {
		weight = g.round(weight)
	}
	return g.b.Add(g.b.MulMat(weight, x), g.round(g.bind.Input(name+".bias", out)))
}

// norm is a weighted RMS norm as torch's rms_norm rounds it, once, which is also how comfy_kitchen's fused kernel
// holds a head before it rotates it.
func (g *h3Graph) norm(name string, x *tensor.Tensor, channels uint64) *tensor.Tensor {
	return g.weighted(x, g.round(g.bind.Input(name+".weight", channels)))
}

// weighted is the RMS norm of x times weight, rounded once.
func (g *h3Graph) weighted(x, weight *tensor.Tensor) *tensor.Tensor {
	return g.round(g.b.Multiply(g.b.RMSNormNativeMean(x, g.epsilon), weight))
}
