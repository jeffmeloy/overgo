package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/comfyquant"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// fluxDevProgram represents the packed FLUX.1-dev velocity graph.
// It follows stable-diffusion.cpp 532d2c15c4, src/model/diffusion/flux.hpp,
// src/model/common/rope.hpp and src/core/ggml_extend.cpp. It shares Klein's
// patch stride, head geometry, normalization epsilon and timestep width.
type fluxDevProgram struct {
	text, pooled, time, guidance *tensor.Tensor
	latent, ref, velocity        *tensor.Tensor
	weights                      tensor.WeightBindings
}

func fluxDevRotary(b *tensor.Builder, textRows, gh, gw int, ref image.Point) func(*tensor.Tensor) *tensor.Tensor {
	grid := representation.AxisGridPositions(textRows, gh, gw)
	if ref != (image.Point{}) {
		// Kontext restarts the spatial coordinates in image plane one.
		r := representation.AxisGridPositions(0, ref.Y, ref.X)
		for i := range r[0] {
			r[0][i] = 1
		}
		for axis := range grid {
			grid[axis] = append(grid[axis], r[axis]...)
		}
	}
	return func(x *tensor.Tensor) *tensor.Tensor {
		return buildInterleavedRoPE(b, x, []uint64{16, 56, 56}, grid[:], 10000)
	}
}

func compileFluxDevDenoiser(width, height, textRows int, ref image.Point, sage bool) (*fluxDevProgram, error) {
	const (
		channels = 64
		hidden   = kleinHidden
		feed     = 4 * hidden
	)
	gh, gw, err := media.PatchGrid(height, width, kleinStride)
	if err != nil {
		return nil, err
	}
	target, valid := checked.MulInt(gh, gw)
	refs, validRef := checked.MulInt(ref.X, ref.Y)
	total, fits := checked.AddInt(textRows, target, refs)
	// The fused single-stream projection is the widest uint32-indexed activation.
	if !valid || !validRef || refs == 0 && ref != (image.Point{}) || textRows < 1 || !fits || total > math.MaxUint32/(kleinQKV+feed) {
		return nil, fmt.Errorf("FLUX.1: invalid grid %dx%d, reference %v or text length %d", gw, gh, ref, textRows)
	}
	p := &fluxDevProgram{}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F8E4M3}
	input := func(name string, width, rows int) *tensor.Tensor {
		return b.Input(name, dtype.F32, tensor.MustShape(uint64(width), uint64(rows)))
	}
	p.text = input("text", 4096, textRows)
	p.pooled = input("pooled", 768, 1)
	p.time = input("time", kleinTimeWidth, 1)
	p.guidance = input("guidance", kleinTimeWidth, 1)
	p.latent = input("latent", channels, target)
	images := p.latent
	if refs > 0 {
		p.ref = input("reference", channels, refs)
		images = b.Concat(images, p.ref, 1)
	}

	linear := flowDense(bind)
	embed := func(name string, x *tensor.Tensor) *tensor.Tensor {
		return linear(name+".out_layer", b.SiLU(linear(name+".in_layer", x, hidden)), hidden)
	}
	vec := b.Add(embed("time_in", p.time), embed("guidance_in", p.guidance))
	vec = b.SiLU(b.Add(vec, embed("vector_in", p.pooled)))
	// Each block learns its own shift, scale and gate for each residual branch.
	modulation := fluxModulation(b, linear, vec)
	block := fluxBlock{bind, fluxDevRotary(b, textRows, gh, gw, ref), sage}
	txt := linear("txt_in", p.text, hidden)
	img := linear("img_in", images, hidden)
	imageOffset := uint64(textRows) * hidden
	for i := range 19 {
		prefix := fmt.Sprintf("double_blocks.%d.", i)
		before := func(stream string, x *tensor.Tensor) (fluxHeads, []*tensor.Tensor) {
			m := modulation(prefix+stream+"_mod.lin", 6)
			name := prefix + stream + "_attn"
			return block.qkv(name, linear(name+".qkv", block.modulate(x, m), kleinQKV)), m
		}
		t, textMod := before("txt", txt)
		v, imageMod := before("img", img)
		joint := block.attend(fluxHeads{b.Concat(t.q, v.q, 2), b.Concat(t.k, v.k, 2), b.Concat(t.v, v.v, 2)})
		after := func(stream string, x *tensor.Tensor, offset uint64, m []*tensor.Tensor) *tensor.Tensor {
			name := prefix + stream
			h := b.FlatSlice(joint, offset, hidden, x.Shape.RowCount())
			x = block.residual(x, linear(name+"_attn.proj", h, hidden), m)
			h = b.GELUTanhExact(linear(name+"_mlp.0", block.modulate(x, m[3:]), feed))
			return block.residual(x, linear(name+"_mlp.2", h, hidden), m[3:])
		}
		txt = after("txt", txt, 0, textMod)
		img = after("img", img, imageOffset, imageMod)
	}
	x := b.Concat(txt, img, 1)
	for i := range 38 {
		name := fmt.Sprintf("single_blocks.%d", i)
		m := modulation(name+".modulation.lin", 3)
		fused := linear(name+".linear1", block.modulate(x, m), kleinQKV+feed)
		attn := block.attend(block.qkv(name, fused))
		mlp := b.Reshape(b.GroupSlice(fused, kleinQKV, feed, 1, feed), feed, uint64(total))
		joined := b.Concat(attn, b.GELUTanhExact(mlp), 0)
		x = block.residual(x, linear(name+".linear2", joined, hidden), m)
	}
	// The final layer acts independently on each target row.
	x = b.FlatSlice(x, imageOffset, hidden, uint64(target))
	x = block.modulate(x, modulation("final_layer.adaLN_modulation.1", 2))
	p.velocity = linear("final_layer.linear", x, channels)
	return p, b.Err()
}

// checkWeights verifies matrix and vector shapes before opening a device.
func (p *fluxDevProgram) checkWeights(source *safetensors.Source) error {
	for _, node := range p.weights {
		info := source.Tensors[node.Name]
		shape := node.Shape.Slice()
		slices.Reverse(shape)
		// Krea stores its bias and QK norm vectors in F16, Kontext in BF16.
		valid := info.DType == "F16" || info.DType == "BF16"
		if node.Type == dtype.F8E4M3 {
			valid = info.DType == "F8_E4M3"
		}
		if !valid || !slices.Equal(info.Shape, shape) {
			return fmt.Errorf("FLUX.1: %s has %s %v, need %v for %s", node.Name, info.DType, info.Shape, shape, node.Type)
		}
	}
	return nil
}

type fluxDevDenoiser struct {
	session *graphruntime.ResidentSession
	program *graphruntime.ResidentProgram
	graph   *fluxDevProgram
}

func fluxDevEmbedding(value float32) ([]float32, error) {
	time := media.SinusoidalProgram{Dimensions: kleinTimeWidth, FrequencyBase: 10000, InputScale: 1000}
	return time.Encode32(float64(value))
}

func newFluxDevDenoiser(ctx context.Context, path string, width, height, textRows int, guidance float32, ref image.Point, sage bool) (_ *fluxDevDenoiser, err error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	guide, err := fluxDevEmbedding(guidance)
	if err != nil {
		return nil, err
	}
	p, err := compileFluxDevDenoiser(width, height, textRows, ref, sage)
	if err != nil {
		return nil, err
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer source.Close()
	if err := p.checkWeights(source); err != nil {
		return nil, err
	}
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, session.Close(ctx))
		}
	}()
	program, err := session.Compile(ctx, "FLUX.1 denoiser", nil, p.velocity)
	if err != nil {
		return nil, err
	}
	if err := session.BindF32(ctx, program, path, p.guidance, guide); err != nil {
		return nil, err
	}
	var buf weightBuffer
	for _, node := range p.weights {
		read := func() ([]byte, error) {
			if node.Type == dtype.F32 {
				return buf.read(source.Tensors[node.Name], node.Type)
			}
			size, err := node.Shape.Bytes(node.Type)
			if err != nil {
				return nil, err
			}
			raw := buf.reserve(size)
			return raw, comfyquant.ReadFP8(source, node.Name, raw)
		}
		if err := session.Bind(ctx, program, path, node.Name, node, read); err != nil {
			return nil, fmt.Errorf("FLUX.1: bind %s: %w", node.Name, err)
		}
	}
	return &fluxDevDenoiser{session: session, program: program, graph: p}, nil
}

func (d *fluxDevDenoiser) velocity(ctx context.Context, text, pooled, latent, ref []float32, sigma float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := d.graph
	if !(sigma >= 0 && sigma <= 1) || p.ref == nil && len(ref) != 0 {
		return nil, fmt.Errorf("FLUX.1: invalid sigma %g or unexpected reference length %d", sigma, len(ref))
	}
	time, err := fluxDevEmbedding(sigma)
	if err != nil {
		return nil, err
	}
	inputs := map[*tensor.Tensor]reference.Value{
		p.text:   {Shape: p.text.Shape, Data: text},
		p.pooled: {Shape: p.pooled.Shape, Data: pooled},
		p.time:   {Shape: p.time.Shape, Data: time},
		p.latent: {Shape: p.latent.Shape, Data: latent},
	}
	if p.ref != nil {
		inputs[p.ref] = reference.Value{Shape: p.ref.Shape, Data: ref}
	}
	for node, v := range inputs {
		if _, _, ok := v.MatrixExtents(); !ok {
			return nil, fmt.Errorf("FLUX.1: %s has %d values, need %v", node.Name, len(v.Data), node.Shape.Slice())
		}
	}
	outputs, err := d.session.Execute(ctx, d.program, inputs)
	if err != nil {
		return nil, err
	}
	velocity := outputs[p.velocity].Data
	if len(velocity) != len(latent) || !checked.AllFinite32(velocity) {
		return nil, errors.New("FLUX.1: invalid velocity")
	}
	return velocity, nil
}

// Close releases the transformer and the shared VAE session.
func (d *fluxDevDenoiser) Close(ctx context.Context) error { return d.session.Close(ctx) }
