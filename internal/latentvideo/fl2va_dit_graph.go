package latentvideo

import (
	"context"
	"fmt"
	"math"
	"slices"

	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/quant"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

const (
	fl2vaDiTTextWidth = 5120
	fl2vaDiTHidden    = 5376
	fl2vaDiTHeads     = 56
	fl2vaDiTHead      = 128
	fl2vaDiTInner     = fl2vaDiTHeads * fl2vaDiTHead
	fl2vaDiTFeed      = 14336
	fl2vaDiTLayers    = 50
	fl2vaDiTEpsilon   = 1e-5
)

type fl2vaGraph struct {
	b                                             *tensor.Builder
	weights                                       tensor.WeightBindings
	inputs                                        tensor.WeightInputs
	widen                                         map[*tensor.Tensor]dtype.Type
	turbo                                         latentimage.FlowProjections
	program                                       *graphruntime.ResidentProgram
	text, refined, refs, video, audio, time, rope *tensor.Tensor
	sin, cos, videoOut, audioOut                  *tensor.Tensor
	mod                                           []uint32
	rows                                          uint64
}

func newFL2VAGraph(c latentimage.FlowConditioning, rows int) *fl2vaGraph {
	g := &fl2vaGraph{b: tensor.NewBuilder(), rows: uint64(rows), widen: make(map[*tensor.Tensor]dtype.Type)}
	g.b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	g.inputs = tensor.WeightInputs{Builder: g.b, Bindings: &g.weights, MatrixType: dtype.F32}
	g.turbo = c.LoRA(g.inputs)
	return g
}

// wide matches the runner's F32 biases, RMS scales and curve projections.
// The large attention and MLP matrices stay in their native Q4_K storage.
func (g *fl2vaGraph) wide(name string, storage dtype.Type, shape ...uint64) *tensor.Tensor {
	w := g.inputs.Input(name, shape...)
	if storage != dtype.F32 {
		g.widen[w] = storage
	}
	return w
}

func (g *fl2vaGraph) dense(name string, x *tensor.Tensor, in, out uint64, storage dtype.Type) *tensor.Tensor {
	var w *tensor.Tensor
	if storage == dtype.BF16 {
		w = g.inputs.InputOf(storage, name+".weight", in, out)
	} else {
		w = g.wide(name+".weight", storage, in, out)
	}
	return g.b.Add(g.b.MulMat(w, x), g.wide(name+".bias", storage, out))
}

func (g *fl2vaGraph) validateWeights(file *gguf.File) error {
	if err := g.b.Err(); err != nil {
		return err
	}
	for _, node := range g.weights {
		storage, ok := g.widen[node]
		if !ok {
			storage = node.Type
		}
		info, ok := file.Tensor(node.Name)
		if !ok || info.Type != storage || !slices.Equal(info.Extents(), node.Shape.Slice()) {
			return fmt.Errorf("FL2VA: expected %s %s%v, got %s%v", node.Name, storage, node.Shape.Slice(), info.Type, info.Extents())
		}
	}
	return nil
}

func (g *fl2vaGraph) compile(file *gguf.File, label string, outputs ...*tensor.Tensor) (*fl2vaGraph, error) {
	if err := g.validateWeights(file); err != nil {
		return nil, err
	}
	var err error
	g.program, err = graphruntime.CompileResidentProgram(label, nil, outputs)
	return g, err
}

func (g *fl2vaGraph) bind(ctx context.Context, s *graphruntime.ResidentSession, path string, file *gguf.File) error {
	if err := bindFL2VAWeights(ctx, s, path, file, g.program, g.weights); err != nil {
		return err
	}
	return g.turbo.Bind(ctx, s, g.program)
}

func bindFL2VAWeights(ctx context.Context, s *graphruntime.ResidentSession, path string, file *gguf.File, program *graphruntime.ResidentProgram, weights tensor.WeightBindings) error {
	var raw []byte
	for _, node := range weights {
		if err := context.Cause(ctx); err != nil {
			return err
		}
		info, _ := file.Tensor(node.Name)
		raw = slices.Grow(raw[:0], int(info.Size))[:info.Size]
		if err := file.ReadTensorData(info, raw); err != nil {
			return err
		}
		if node.Type != info.Type {
			n, err := info.ElementCount()
			if err != nil {
				return err
			}
			data, err := quant.Dequantize(info.Type, raw, n)
			if err != nil {
				return err
			}
			if err := s.BindF32(ctx, program, path, node, data); err != nil {
				return err
			}
		} else if err := s.Bind(ctx, program, path, node.Name, node, func() ([]byte, error) { return raw, nil }); err != nil {
			return err
		}
	}
	return nil
}

// The pruned GGUF has no architecture tag. Verify consecutive block
// projections against the two stacks in the admitted turbo recipe.
func (g *fl2vaGraph) blocks(file *gguf.File, x *tensor.Tensor, prefix string, expected int) (*tensor.Tensor, error) {
	for i := 0; ; i++ {
		name := fmt.Sprintf("%s%d.", prefix, i)
		if _, ok := file.Tensor(name + "attn.qkv_proj.weight"); !ok {
			if i != expected {
				return nil, fmt.Errorf("FL2VA: found %d %s layers, expected %d", i, prefix, expected)
			}
			return x, nil
		}
		var err error
		x, err = g.block(name, x)
		if err != nil {
			return nil, err
		}
	}
}

func compileFL2VARefiner(file *gguf.File, c latentimage.FlowConditioning, rows int) (*fl2vaGraph, error) {
	g := newFL2VAGraph(c, rows)
	g.text = g.b.Input("hidden", dtype.F32, tensor.MustShape(fl2vaDiTTextWidth, g.rows))
	x := g.dense("condition_proj", g.text, fl2vaDiTTextWidth, fl2vaDiTHidden, dtype.BF16)
	x, err := g.blocks(file, x, "token_refiner.blocks.", 2)
	if err != nil {
		return nil, err
	}
	g.refined = g.b.WeightedRMSNorm(x, g.wide("token_refiner.final_norm.weight", dtype.BF16, fl2vaDiTHidden), fl2vaDiTEpsilon)
	return g.compile(file, "FL2VA text refiner", g.refined)
}

func compileFL2VADiT(file *gguf.File, c latentimage.FlowConditioning, p fl2vaLayout) (*fl2vaGraph, error) {
	g := newFL2VAGraph(c, len(p.mod))
	x, err := g.blocks(file, g.embed(p), "blocks.", fl2vaDiTLayers)
	if err != nil {
		return nil, err
	}
	g.final(x, p)
	return g.compile(file, "FL2VA DiT", g.videoOut, g.audioOut)
}

func (g *fl2vaGraph) embed(p fl2vaLayout) *tensor.Tensor {
	b := g.b
	g.mod = p.mod
	g.time = b.Input("time", dtype.F32, tensor.MustShape(fl2vaDiTTimeWidth, 3))
	g.rope = b.Input("rotation", dtype.F32, tensor.MustShape(96, g.rows))
	g.sin, g.cos = b.GroupSlice(g.rope, 0, 48, 1, 48), b.GroupSlice(g.rope, 48, 48, 1, 48)
	g.text = b.Input("refined", dtype.F32, tensor.MustShape(fl2vaDiTHidden, uint64(p.text)))
	g.video = b.Input("video", dtype.F32, tensor.MustShape(fl2vaDiTFeatures, uint64(p.video)))
	g.audio = b.Input("audio", dtype.F32, tensor.MustShape(uint64(p.audio), audioChannels))
	video := g.video
	if p.refs != 0 {
		g.refs = b.Input("keyframes", dtype.F32, tensor.MustShape(fl2vaDiTFeatures, uint64(p.refs)))
		video = b.Concat(g.refs, video, 1)
	}
	video = g.dense("video_patch_proj", video, fl2vaDiTFeatures, fl2vaDiTHidden, dtype.F32)
	audio := g.dense("audio_patch_proj", b.Transpose2D(g.audio), audioChannels, fl2vaDiTHidden, dtype.F32)
	x := g.text
	if p.refs != 0 {
		x = b.Concat(x, b.FlatSlice(video, 0, fl2vaDiTHidden, uint64(p.refs)), 1)
		video = b.FlatSlice(video, uint64(p.refs)*fl2vaDiTHidden, fl2vaDiTHidden, uint64(p.video))
	}
	return b.Concat(b.Concat(x, audio, 1), video, 1)
}

// final shares the normalization weights but selects a separate time
// row and output projection for each target. Keyframes have no output.
func (g *fl2vaGraph) final(x *tensor.Tensor, p fl2vaLayout) {
	b := g.b
	norm := g.wide("final_layer.norm.weight", dtype.BF16, fl2vaDiTHidden)
	m := g.dense("final_layer.adaln_proj.linear", g.time, fl2vaDiTTimeWidth, 2*fl2vaDiTHidden, dtype.F16)
	output := func(name string, start, count, clock, out uint64) *tensor.Tensor {
		h := b.WeightedRMSNorm(b.FlatSlice(x, start*fl2vaDiTHidden, fl2vaDiTHidden, count), norm, fl2vaDiTEpsilon)
		shift := b.FlatSlice(m, clock*2*fl2vaDiTHidden, fl2vaDiTHidden)
		scale := b.FlatSlice(m, (clock*2+1)*fl2vaDiTHidden, fl2vaDiTHidden)
		h = b.AdaptiveShiftScale(h, shift, scale)
		return b.Scale(g.dense("final_layer."+name, h, fl2vaDiTHidden, out, dtype.F32), -1)
	}
	g.videoOut = output("video_out", uint64(p.text+p.refs+p.audio), uint64(p.video), 0, fl2vaDiTFeatures)
	g.audioOut = b.Transpose2D(output("audio_out", uint64(p.text+p.refs), uint64(p.audio), 1, audioChannels))
}

// rotate applies split-half RoPE to the first 96 normalized channels.
// Each of the three axes contributes sixteen pairs. The tail passes through.
func (g *fl2vaGraph) rotate(x *tensor.Tensor) *tensor.Tensor {
	b := g.b
	part := func(start, count uint64) *tensor.Tensor {
		return b.Reshape(b.GroupSlice(x, start, count, 1, count), count, fl2vaDiTHeads, g.rows)
	}
	a, c := part(0, 48), part(48, 48)
	left := b.Add(b.Multiply(a, g.cos), b.Scale(b.Multiply(c, g.sin), -1))
	right := b.Add(b.Multiply(a, g.sin), b.Multiply(c, g.cos))
	return b.Concat(b.Concat(left, right, 0), part(96, 32), 0)
}

func (g *fl2vaGraph) block(prefix string, x *tensor.Tensor) (*tensor.Tensor, error) {
	b := g.b
	var mod *tensor.Tensor
	if g.time != nil {
		fields := uint64(media.PairedShiftScaleGateWidth(fl2vaDiTHidden))
		m := g.dense(prefix+"adaln_proj.linear", g.time, fl2vaDiTTimeWidth, 3*fields, dtype.F16)
		mod = b.Reshape(m, fields, 3*g.time.Shape.RowCount())
	}
	field := func(i int) *tensor.Tensor {
		table := b.GroupSlice(mod, uint64(i)*fl2vaDiTHidden, fl2vaDiTHidden, 1, fl2vaDiTHidden)
		return b.GetRows(b.Reshape(table, fl2vaDiTHidden, 3*g.time.Shape.RowCount()), g.mod)
	}
	before := func(name string, shift, scale int) *tensor.Tensor {
		h := b.WeightedRMSNorm(x, g.wide(prefix+name+".weight", dtype.BF16, fl2vaDiTHidden), fl2vaDiTEpsilon)
		if mod != nil {
			h = b.AdaptiveShiftScale(h, field(shift), field(scale))
		}
		return h
	}
	after := func(delta *tensor.Tensor, gate int) *tensor.Tensor {
		if mod != nil {
			delta = b.Multiply(delta, field(gate))
		}
		return b.Add(x, delta)
	}
	fields := media.PairedShiftFirstGateOffsets()
	qkv, err := g.turbo.Project(prefix+"attn.qkv_proj", before("norm1", fields.PreShift, fields.PreScale))
	if err != nil {
		return nil, err
	}
	head := func(offset uint64) *tensor.Tensor {
		return b.GroupSlice(qkv, offset, fl2vaDiTHead, fl2vaDiTHeads, fl2vaDiTHead)
	}
	qk := func(name string, h *tensor.Tensor) *tensor.Tensor {
		h = b.WeightedRMSNorm(h, g.wide(prefix+"attn."+name+"_norm.weight", dtype.BF16, fl2vaDiTHead), fl2vaDiTEpsilon)
		if g.rope != nil {
			h = g.rotate(h)
		}
		return h
	}
	q, k, v := qk("q", head(0)), qk("k", head(fl2vaDiTInner)), head(2*fl2vaDiTInner)
	// The noncausal flash kernel packs BF16 Q/K/V. Only the attention
	// operands round here, leaving the projected residual stream in F32.
	a := b.AttentionWithOptions(b.BF16Round(q), b.BF16Round(k), b.BF16Round(v), tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(fl2vaDiTHead)), ScoresInRegisters: true})
	h, err := g.turbo.Project(prefix+"attn.out_proj", b.Reshape(a, fl2vaDiTInner, g.rows))
	if err != nil {
		return nil, err
	}
	x = after(h, fields.PreGate)
	// Both feed-forward projections use the runner's power-of-two scale
	// to keep their inputs inside the half-precision product range.
	feed := func(name string, h *tensor.Tensor) (*tensor.Tensor, error) {
		y, err := g.turbo.Project(prefix+"mlp."+name, b.Scale(h, 1.0/128))
		if err != nil {
			return nil, err
		}
		return b.Scale(y, 128), nil
	}
	ff, err := feed("fc1", before("norm2", fields.PostShift, fields.PostScale))
	if err != nil {
		return nil, err
	}
	half := func(offset uint64) *tensor.Tensor {
		return b.Reshape(b.GroupSlice(ff, offset, fl2vaDiTFeed, 1, fl2vaDiTFeed), fl2vaDiTFeed, g.rows)
	}
	h, err = feed("fc2", b.SwiGLU(half(0), half(fl2vaDiTFeed)))
	if err != nil {
		return nil, err
	}
	return after(h, fields.PostGate), b.Err()
}
