package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/representation"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// The packed FLUX.2 Klein 4B transformer follows stable-diffusion.cpp
// 532d2c15c4, src/model/diffusion/flux.hpp and src/model/common/rope.hpp.
const (
	kleinStride       = 16
	kleinChannels     = 128
	kleinContextRows  = 512
	kleinContextWidth = 7680
	kleinHeads        = 24
	kleinHeadWidth    = 128
	kleinHidden       = kleinHeads * kleinHeadWidth
	kleinFeed         = 3 * kleinHidden
	kleinQKV          = 3 * kleinHidden
	kleinNormEpsilon  = 1e-6
	kleinTimeWidth    = 256
)

type kleinDenoiserProgram struct {
	text, latent, time, velocity *tensor.Tensor
	weights                      tensor.WeightBindings
}

// kleinRotary builds the four independent coordinate axes in text-first order.
func kleinRotary(b *tensor.Builder, gh, gw int, refs ...image.Point) func(*tensor.Tensor) *tensor.Tensor {
	grid := representation.AxisGridPositions(kleinContextRows, gh, gw)
	// FLUX.2 assigns each reference its own time coordinate, starting
	// at ten, and starts its spatial coordinates over at the origin.
	for i, ref := range refs {
		g := representation.AxisGridPositions(0, ref.Y, ref.X)
		for j := range g[0] {
			g[0][j] = uint32((i + 1) * 10)
		}
		for axis := range grid {
			grid[axis] = append(grid[axis], g[axis]...)
		}
	}
	textPositions := make([]uint32, len(grid[0]))
	for i := range kleinContextRows {
		textPositions[i] = uint32(i)
	}
	positions := append(grid[:], textPositions)
	return func(x *tensor.Tensor) *tensor.Tensor {
		return buildInterleavedRoPE(b, x, []uint64{32, 32, 32, 32}, positions, 2000)
	}
}

type flowProjection func(string, *tensor.Tensor, uint64) *tensor.Tensor

func flowDense(bind tensor.WeightInputs) flowProjection {
	b := bind.Builder
	return func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		w := bind.Input(name+".weight", x.Shape.ContiguousExtent(), out)
		return b.Add(b.MulMat(w, x), bind.Input(name+".bias", out))
	}
}

func fluxModulation(b *tensor.Builder, dense flowProjection, t *tensor.Tensor) func(string, int) []*tensor.Tensor {
	return func(name string, fields int) []*tensor.Tensor {
		m := dense(name, t, uint64(fields)*kleinHidden)
		parts := make([]*tensor.Tensor, fields)
		for i := range parts {
			parts[i] = b.FlatSlice(m, uint64(i)*kleinHidden, kleinHidden)
		}
		return parts
	}
}

type fluxBlock struct {
	bind   tensor.WeightInputs
	rotate func(*tensor.Tensor) *tensor.Tensor
	sage   bool
}

func (f fluxBlock) modulate(x *tensor.Tensor, mod []*tensor.Tensor) *tensor.Tensor {
	b := f.bind.Builder
	return b.AdaptiveShiftScale(b.LayerNorm(x, kleinNormEpsilon), mod[0], mod[1])
}

func (f fluxBlock) residual(x, delta *tensor.Tensor, mod []*tensor.Tensor) *tensor.Tensor {
	b := f.bind.Builder
	return b.Add(x, b.Multiply(delta, mod[2]))
}

// Q, K and V occupy consecutive full-width spans in each token row.
type fluxHeads struct{ q, k, v *tensor.Tensor }

func (f fluxBlock) qkv(name string, packed *tensor.Tensor) fluxHeads {
	b := f.bind.Builder
	bind := f.bind
	part := func(offset uint64) *tensor.Tensor {
		return b.GroupSlice(packed, offset, kleinHeadWidth, kleinHeads, kleinHeadWidth)
	}
	norm := func(x *tensor.Tensor, kind string) *tensor.Tensor {
		return b.WeightedRMSNorm(x, bind.Input(name+".norm."+kind+"_norm.scale", kleinHeadWidth), kleinNormEpsilon)
	}
	return fluxHeads{norm(part(0), "query"), norm(part(kleinHidden), "key"), part(2 * kleinHidden)}
}

func (f fluxBlock) attend(h fluxHeads) *tensor.Tensor {
	b := f.bind.Builder
	options := tensor.AttentionOptions{EightBit: f.sage, Scale: float32(1 / math.Sqrt(kleinHeadWidth))}
	return b.Reshape(b.AttentionWithOptions(f.rotate(h.q), f.rotate(h.k), h.v, options), kleinHidden, h.q.Shape.Dims[2])
}

func compileKleinDenoiser(width, height int, sage bool, refs ...image.Point) (*kleinDenoiserProgram, error) {
	// The widest activation is the joint QKV and gated feed-forward projection.
	// Its element count must fit the device's uint32 launch geometry.
	count, ok := checked.MulInt(width/kleinStride, height/kleinStride)
	if width <= 0 || height <= 0 || width%kleinStride != 0 || height%kleinStride != 0 ||
		!ok || count > math.MaxUint32/(kleinQKV+2*kleinFeed)-kleinContextRows {
		return nil, fmt.Errorf("klein denoiser: invalid packed image size %dx%d", width, height)
	}
	target := uint64(count)
	for _, ref := range refs {
		n, ok := checked.MulInt(ref.X, ref.Y)
		if !ok || ref.X <= 0 || ref.Y <= 0 || n > math.MaxUint32/(kleinQKV+2*kleinFeed)-kleinContextRows-count {
			return nil, errors.New("klein denoiser: invalid reference grid")
		}
		count += n
	}
	imageRows := uint64(count)
	p := &kleinDenoiserProgram{}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.Q8_0}
	p.text = b.Input("text", dtype.F32, tensor.MustShape(kleinContextWidth, kleinContextRows))
	p.latent = b.Input("latent", dtype.F32, tensor.MustShape(kleinChannels, imageRows))
	p.time = b.Input("time", dtype.F32, tensor.MustShape(kleinTimeWidth, 1))

	dense := func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		return b.MulMat(bind.InputOf(dtype.BF16, name+".weight", x.Shape.ContiguousExtent(), out), x)
	}
	project := func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		weight := bind.Input(name+".weight", x.Shape.ContiguousExtent(), out)
		// In the fast path the Q8_0 product stays half through its packed spans.
		if !sage {
			return b.MulMat(weight, x)
		}
		packed := b.Q8HalfProjection(weight, x)
		if out == kleinHidden {
			return b.Reshape(b.GroupSlice(packed, 0, out, 1, out), out, x.Shape.RowCount())
		}
		return packed
	}
	t := b.SiLU(dense("time_in.in_layer", p.time, kleinHidden))
	t = b.SiLU(dense("time_in.out_layer", t, kleinHidden))
	// All blocks in a stream share time modulation in shift, scale, gate order.
	modulation := fluxModulation(b, dense, t)
	block := fluxBlock{bind, kleinRotary(b, height/kleinStride, width/kleinStride, refs...), sage}
	feed := func(packed *tensor.Tensor, offset uint64) *tensor.Tensor {
		part := func(start uint64) *tensor.Tensor {
			return b.Reshape(b.GroupSlice(packed, start, kleinFeed, 1, kleinFeed), kleinFeed, packed.Shape.RowCount())
		}
		return b.SwiGLU(part(offset), part(offset+kleinFeed))
	}
	imagePart := func(x *tensor.Tensor) *tensor.Tensor {
		return b.FlatSlice(x, kleinContextRows*kleinHidden, kleinHidden, imageRows)
	}

	text := dense("txt_in", p.text, kleinHidden)
	image := dense("img_in", p.latent, kleinHidden)
	textMod := modulation("double_stream_modulation_txt.lin", 6)
	imageMod := modulation("double_stream_modulation_img.lin", 6)
	for i := range 5 {
		prefix := fmt.Sprintf("double_blocks.%d.", i)
		before := func(stream string, x *tensor.Tensor, mod []*tensor.Tensor) fluxHeads {
			name := prefix + stream + "_attn"
			return block.qkv(name, project(name+".qkv", block.modulate(x, mod), kleinQKV))
		}
		txt, img := before("txt", text, textMod), before("img", image, imageMod)
		joint := block.attend(fluxHeads{b.Concat(txt.q, img.q, 2), b.Concat(txt.k, img.k, 2), b.Concat(txt.v, img.v, 2)})
		after := func(stream string, x, attn *tensor.Tensor, mod []*tensor.Tensor) *tensor.Tensor {
			name := prefix + stream
			x = block.residual(x, project(name+"_attn.proj", attn, kleinHidden), mod)
			fused := project(name+"_mlp.0", block.modulate(x, mod[3:]), 2*kleinFeed)
			return block.residual(x, project(name+"_mlp.2", feed(fused, 0), kleinHidden), mod[3:])
		}
		text = after("txt", text, b.FlatSlice(joint, 0, kleinHidden, kleinContextRows), textMod)
		image = after("img", image, imagePart(joint), imageMod)
	}
	x := b.Concat(text, image, 1)
	mod := modulation("single_stream_modulation.lin", 3)
	for i := range 20 {
		name := fmt.Sprintf("single_blocks.%d", i)
		fused := project(name+".linear1", block.modulate(x, mod), kleinQKV+2*kleinFeed)
		attn := block.attend(block.qkv(name, fused))
		joined := b.Concat(attn, feed(fused, kleinQKV), 0)
		x = block.residual(x, project(name+".linear2", joined, kleinHidden), mod)
	}
	output := block.modulate(b.FlatSlice(x, kleinContextRows*kleinHidden, kleinHidden, target), modulation("final_layer.adaLN_modulation.1", 2))
	p.velocity = dense("final_layer.linear", output, kleinChannels)
	return p, b.Err()
}

// checkWeights verifies all projections and normalization scales before opening a device.
func (p *kleinDenoiserProgram) checkWeights(file *gguf.File) error {
	for _, node := range p.weights {
		storage := node.Type
		if storage == dtype.F32 {
			storage = dtype.BF16
		}
		info, ok := file.Tensor(node.Name)
		if !ok {
			return fmt.Errorf("klein denoiser: missing %s", node.Name)
		}
		size, err := node.Shape.Bytes(storage)
		if err != nil {
			return err
		}
		if info.Type != storage || !slices.Equal(info.Extents(), node.Shape.Slice()) || info.Size != size {
			return fmt.Errorf("klein denoiser: %s has %s %v (%d bytes), need %s %v (%d bytes)", node.Name, info.Type, info.Extents(), info.Size, storage, node.Shape.Slice(), size)
		}
	}
	return nil
}

// KleinDenoiser holds a resident velocity graph for one packed image geometry.
type KleinDenoiser struct {
	file          *gguf.File
	files         PackedFiles
	profile       Profile
	width, height int
	prompt        string
	tokens        []int32
	hidden        []float32
	references    []float32
	decoder       *residentSpatialDecoder
	session       *graphruntime.ResidentSession
	program       *graphruntime.ResidentProgram
	graph         *kleinDenoiserProgram
}

// NewKleinDenoiser checks the Klein 4B Q8_0 transformer once for repeated Euler steps.
func NewKleinDenoiser(ctx context.Context, files PackedFiles, profile Profile, width, height int, pictures ...image.Image) (_ *KleinDenoiser, err error) {
	if profile.Packed == nil || files.TextEncoder == "" || files.VAE == "" {
		return nil, errors.New("klein: missing packed profile or component")
	}
	ggufPath := files.Transformer
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	c, err := BindFlowConditioning(files, FlowInputs{Width: width, Height: height, Still: &profile, RefImages: pictures})
	if err != nil {
		return nil, err
	}
	p, err := compileKleinDenoiser(width, height, profile.Sage, c.Grids...)
	if err != nil {
		return nil, err
	}
	refs, err := c.Encode(ctx)
	if err != nil {
		return nil, err
	}
	file, err := gguf.Open(ggufPath)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, file.Close())
		}
	}()
	if err := p.checkWeights(file); err != nil {
		return nil, err
	}
	program, err := graphruntime.CompileResidentProgram("Klein denoiser", nil, []*tensor.Tensor{p.velocity})
	if err != nil {
		return nil, err
	}
	return &KleinDenoiser{references: refs, files: files, profile: profile, width: width, height: height, program: program, graph: p, file: file}, nil
}

// Place the checked weights on the first request alongside prompt encoding.
func (d *KleinDenoiser) bind(ctx context.Context) error {
	file := d.file
	if file == nil {
		return nil
	}
	if d.session == nil {
		session, err := graphruntime.NewResidentSession(0)
		if err != nil {
			return err
		}
		d.session = session
	}
	var buf weightBuffer
	for _, node := range d.graph.weights {
		info, _ := file.Tensor(node.Name)
		read := func() ([]byte, error) {
			raw := buf.reserve(info.Size)
			if err := file.ReadTensorData(info, raw); err != nil {
				return nil, err
			}
			if node.Type == dtype.F32 {
				return widenBF16(raw), nil
			}
			return raw, nil
		}
		if err := d.session.Bind(ctx, d.program, d.files.Transformer, node.Name, node, read); err != nil {
			return fmt.Errorf("klein denoiser: bind %s: %w", node.Name, err)
		}
	}

	d.file = nil
	return file.Close()
}

// Velocity predicts a token-major velocity from 512 text rows and packed image rows of 128 features.
func (d *KleinDenoiser) Velocity(ctx context.Context, text, latent []float32, sigma float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := d.graph
	if len(text) != kleinContextRows*kleinContextWidth || len(latent) != kleinChannels*int(p.velocity.Shape.RowCount()) {
		return nil, fmt.Errorf("klein denoiser: %d text and %d latent values, need %v and %v", len(text), len(latent), p.text.Shape.Slice(), p.velocity.Shape.Slice())
	}
	if err := d.bind(ctx); err != nil {
		return nil, err
	}
	time := media.SinusoidalProgram{Dimensions: kleinTimeWidth, FrequencyBase: 10000, InputScale: 1000}
	embedding, err := time.Encode32(float64(sigma))
	if err != nil {
		return nil, err
	}
	outputs, err := d.session.Execute(ctx, d.program, map[*tensor.Tensor]reference.Value{
		p.text:   {Shape: p.text.Shape, Data: text},
		p.latent: {Shape: p.latent.Shape, Data: append(latent, d.references...)},
		p.time:   {Shape: p.time.Shape, Data: embedding},
	})
	if err != nil {
		return nil, err
	}
	velocity := outputs[p.velocity].Data
	if len(velocity) != len(latent) || !checked.AllFinite32(velocity) {
		return nil, errors.New("klein denoiser: invalid velocity")
	}
	return velocity, nil
}

// Close releases the compiled graph and its resident transformer weights.
func (d *KleinDenoiser) Close(ctx context.Context) error {
	if d.file != nil {
		file := d.file
		d.file = nil
		return errors.Join(file.Close(), d.session.Close(ctx))
	}
	return d.session.Close(ctx)
}
