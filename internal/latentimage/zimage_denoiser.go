package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Fantasi Z-Image Turbo follows stable-diffusion.cpp 532d2c15c4,
// src/model/diffusion/z_image.hpp and src/model/common/rope.hpp.
const (
	zImageStride    = 16
	zImageChannels  = 16
	zImagePatch     = 2
	zImageFeatures  = zImagePatch * zImagePatch * zImageChannels
	zImageTextWidth = 2560
	zImageTimeWidth = 256
	zImageHeads     = 30
	zImageHeadWidth = 128
	zImageHidden    = zImageHeads * zImageHeadWidth
	zImageFeed      = 10240
	zImageAlignment = 32
	zImageLayers    = 30
)

type zImageDenoiserProgram struct {
	text, latent, time, velocity *tensor.Tensor
	weights                      tensor.WeightBindings
	gh, gw                       int
	// Under a device budget the refiners produce joint and embedding once.
	// Each layer and the final projection consume them as device inputs.
	joint, embedding, rows, condition, layer *tensor.Tensor
	first, stride                            int
}

// zImageRotary shares the joint coordinates with both independent refiners.
// The caption ramp includes its pad tokens. Image padding has zero coordinates.
func zImageRotary(b *tensor.Builder, caption, gh, gw, image int) func(*tensor.Tensor, int) *tensor.Tensor {
	grid := representation.AxisGridPositions(caption, gh, gw)
	for i := range grid[0] {
		grid[0][i] = uint32(min(i, caption) + 1)
	}
	for axis := range grid {
		grid[axis] = append(grid[axis], make([]uint32, image-gh*gw)...)
	}
	return func(x *tensor.Tensor, first int) *tensor.Tensor {
		end := first + int(x.Shape.Dims[2])
		var positions [3][]uint32
		for axis := range grid {
			positions[axis] = grid[axis][first:end]
		}
		return buildInterleavedRoPE(b, x, []uint64{32, 48, 48}, positions[:], 256)
	}
}

func compileZImageDenoiser(width, height, textRows int, sage, split bool) (*zImageDenoiserProgram, error) {
	gh, gw, err := media.PatchGrid(height, width, zImageStride)
	if err != nil {
		return nil, err
	}
	count, ok := checked.MulInt(gh, gw)
	// The fused QKV is the widest device activation, indexed by uint32.
	const maxRows = math.MaxUint32 / (3 * zImageHidden)
	if !ok || count > maxRows || textRows < 1 || textRows > maxRows {
		return nil, fmt.Errorf("Z-Image: invalid grid %dx%d or caption length %d", gh, gw, textRows)
	}
	align := func(n int) int { return (n + zImageAlignment - 1) / zImageAlignment * zImageAlignment }
	caption, image := align(textRows), align(count)
	if caption+image > maxRows {
		return nil, errors.New("Z-Image: padded joint stream exceeds device indexing")
	}
	p := &zImageDenoiserProgram{gh: gh, gw: gw}
	b := tensor.NewBuilder()
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F32}
	p.text = b.Input("text", dtype.F32, tensor.MustShape(zImageTextWidth, uint64(textRows)))
	p.latent = b.Input("latent", dtype.F32, tensor.MustShape(zImageFeatures, uint64(count)))
	p.time = b.Input("time", dtype.F32, tensor.MustShape(zImageTimeWidth, 1))

	dense := flowDense(bind)
	project := func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		w := bind.InputOf(dtype.I8ConvRot, name+".weight", x.Shape.ContiguousExtent(), out)
		return b.MulMat(w, x)
	}
	norm := func(name string, x *tensor.Tensor, eps float32) *tensor.Tensor {
		return b.WeightedRMSNorm(x, bind.Input(name+".weight", x.Shape.ContiguousExtent()), eps)
	}
	pad := func(name string, x *tensor.Tensor, n int) *tensor.Tensor {
		if n == 0 {
			return x
		}
		token := bind.Input(name, zImageHidden, 1)
		return b.Concat(x, b.GetRows(token, make([]uint32, n)), 1)
	}
	modulate := func(x, scale *tensor.Tensor) *tensor.Tensor {
		return b.Add(x, b.Multiply(x, scale))
	}
	t := dense("t_embedder.mlp.2", b.SiLU(dense("t_embedder.mlp.0", p.time, 1024)), zImageTimeWidth)
	txt := pad("cap_pad_token", dense("cap_embedder.1", norm("cap_embedder.0", p.text, 1e-5), zImageHidden), caption-textRows)
	img := pad("x_pad_token", dense("x_embedder", p.latent, zImageHidden), image-count)
	rotate := zImageRotary(b, caption, gh, gw, image)

	block := func(name string, x *tensor.Tensor, first int, conditioned bool) *tensor.Tensor {
		rows := x.Shape.RowCount()
		var mods [4]*tensor.Tensor
		if conditioned {
			base := name + ".adaLN_modulation.0"
			m := b.Add(project(base, t, 4*zImageHidden), bind.Input(base+".bias", 4*zImageHidden))
			for i := range mods {
				mods[i] = b.FlatSlice(m, uint64(i)*zImageHidden, zImageHidden)
			}
		}
		before := func(stream string, scale *tensor.Tensor) *tensor.Tensor {
			h := norm(name+"."+stream+"_norm1", x, 1e-5)
			if scale != nil {
				h = modulate(h, scale)
			}
			return h
		}
		after := func(stream string, h, gate *tensor.Tensor) *tensor.Tensor {
			h = norm(name+"."+stream+"_norm2", h, 1e-5)
			if gate != nil {
				h = b.Multiply(h, b.Tanh(gate))
			}
			return b.Add(x, h)
		}

		attn := name + ".attention."
		qkv := project(attn+"qkv", before("attention", mods[0]), 3*zImageHidden)
		heads := func(offset uint64) *tensor.Tensor {
			return b.GroupSlice(qkv, offset, zImageHeadWidth, zImageHeads, zImageHeadWidth)
		}
		q := rotate(norm(attn+"q_norm", heads(0), 1e-6), first)
		k := rotate(norm(attn+"k_norm", heads(zImageHidden), 1e-6), first)
		h := b.AttentionWithOptions(q, k, heads(2*zImageHidden), tensor.AttentionOptions{EightBit: sage, Scale: float32(1 / math.Sqrt(zImageHeadWidth))})
		x = after("attention", project(attn+"out", b.Reshape(h, zImageHidden, rows), zImageHidden), mods[1])

		ff := name + ".feed_forward."
		h = before("ffn", mods[2])
		h = b.SwiGLU(project(ff+"w1", h, zImageFeed), project(ff+"w3", h, zImageFeed))
		return after("ffn", project(ff+"w2", h, zImageHidden), mods[3])
	}
	for i := range 2 {
		txt = block(fmt.Sprintf("context_refiner.%d", i), txt, 0, false)
	}
	for i := range 2 {
		img = block(fmt.Sprintf("noise_refiner.%d", i), img, caption, true)
	}
	x := b.Concat(txt, img, 1)
	if split {
		p.joint, p.embedding, p.first = x, t, len(p.weights)
		p.rows = b.Input("joint", x.Type, x.Shape)
		p.condition = b.Input("embedding", t.Type, t.Shape)
		x, t = p.rows, p.condition
	}
	for i := range zImageLayers {
		x = block(fmt.Sprintf("layers.%d", i), x, 0, true)
		if split {
			if i == 0 {
				p.layer, p.stride = x, len(p.weights)-p.first
			}
			x = p.rows
		}
	}
	// The final normalization and projection operate independently per row.
	x = b.FlatSlice(x, uint64(caption)*zImageHidden, zImageHidden, uint64(count))
	scale := dense("final_layer.adaLN_modulation.1", b.SiLU(t), zImageHidden)
	x = modulate(b.LayerNorm(x, 1e-6), scale)
	p.velocity = b.Scale(dense("final_layer.linear", x, zImageFeatures), -1)
	return p, b.Err()
}

// readers validates checkpoint shapes and quantization records before binding weights.
func (p *zImageDenoiserProgram) readers(source *safetensors.Source, cache map[string][]byte) ([]func() ([]byte, error), error) {
	var buf weightBuffer
	reads := make([]func() ([]byte, error), len(p.weights))
	for i, node := range p.weights {
		if node.Type == dtype.F32 {
			info := source.Tensors[node.Name]
			if info.DType != "F32" || node.Shape.Rank == 1 && (len(info.Shape) != 1 || info.Shape[0] != node.Shape.ContiguousExtent()) {
				return nil, fmt.Errorf("Z-Image: %s has %s %v, need F32 %v", node.Name, info.DType, info.Shape, node.Shape.Slice())
			}
		}
		// A staged server can keep the immutable upload bytes across placements.
		// Each retained weight needs its own buffer. Other paths share one.
		buffer := &buf
		if cache != nil {
			buffer = new(weightBuffer)
		}
		read, err := buffer.payload(source, node)
		if err != nil {
			return nil, fmt.Errorf("Z-Image: %s: %w", node.Name, err)
		}
		if cache == nil {
			reads[i] = read
			continue
		}
		reads[i] = func() ([]byte, error) {
			if payload, ok := cache[node.Name]; ok {
				return payload, nil
			}
			data, err := read()
			if err != nil {
				return nil, err
			}
			cache[node.Name] = data
			return data, nil
		}
	}
	return reads, nil
}

// ZImageDenoiser holds one Turbo transformer for a fixed image shape.
type ZImageDenoiser struct {
	keep          bool
	decoder       *residentSpatialDecoder
	session       *graphruntime.ResidentSession
	program       *graphruntime.ResidentProgram
	graph         *zImageDenoiserProgram
	refine, layer *graphruntime.ResidentProgram
	blocks        *graphruntime.BlockStreamer
	budget        uint64
	resident      map[string]tensor.InputBinding[driver.DevicePtr]
}

// resizeCaption rebuilds the full graph, including padding and rotary coordinates.
// The program keeps its allocation references even when an aligned caption omits
// cap_pad_token. A placement that never loaded that weight needs a fresh load.
func (d *ZImageDenoiser) resizeCaption(rows int, sage bool) (bool, error) {
	p, err := compileZImageDenoiser(d.graph.gw*zImageStride, d.graph.gh*zImageStride, rows, sage, false)
	if err != nil {
		return false, err
	}
	if d.resident == nil {
		held := make(map[string]tensor.InputBinding[driver.DevicePtr], len(d.graph.weights))
		for _, node := range d.graph.weights {
			slot, ok := d.program.Graph.InputSlot(node)
			if !ok || d.program.Inputs.Pointers[slot] == 0 {
				return false, nil
			}
			held[node.Name] = tensor.InputBinding[driver.DevicePtr]{Node: node, Value: d.program.Inputs.Pointers[slot]}
		}
		d.resident = held
	}
	indexed, err := executor.CompileIndexed(p.velocity)
	if err != nil {
		return false, err
	}
	for _, node := range p.weights {
		binding := d.resident[node.Name]
		if !tensor.Compatible(node, binding.Node) {
			return false, nil
		}
		if err := indexed.Inputs.Set(node, binding.Value); err != nil {
			return false, err
		}
	}
	d.graph, d.program.IndexedGraph = p, indexed
	return true, nil
}

// newZImageDenoiser loads Fantasi int8 ConvRot weights for one image and caption shape.
// On success the denoiser takes ownership of the supplied session.
func (s *turboSession) newZImageDenoiser(ctx context.Context, session *graphruntime.ResidentSession) (*ZImageDenoiser, error) {
	path, cache := s.files.Transformer, s.hostWeights
	split := false
	d := &ZImageDenoiser{session: session}
	if err := session.Do(ctx, func(state *device.State) error {
		info, err := state.Driver.DeviceInfo(0)
		d.budget = info.BudgetBytes
		if err != nil || d.budget == 0 {
			return err
		}
		split = true
		// The full HTTP stack peaked at 14,499,291,072 bytes on caption
		// changes (tiers/full.json, ef24c0b5). Reserve that entire footprint
		// after other users and only for the measured packed Sage geometry.
		if s.files.Tokenizer == "" && s.profile.Sage && s.width <= 1024 && s.height <= 1024 {
			free, _, err := state.Driver.MemInfo()
			split = free < 14<<30
			return err
		}
		return nil
	}); err != nil {
		return nil, err
	}
	p, err := compileZImageDenoiser(s.width, s.height, len(s.tokens), s.profile.Sage, split)
	if err != nil {
		return nil, err
	}
	source, err := safetensors.OpenFile(path)
	if err != nil {
		return nil, err
	}
	defer source.Close()
	if p.layer == nil {
		cache = nil
	}
	reads, err := p.readers(source, cache)
	if err != nil {
		return nil, err
	}
	d.graph = p
	var dynamic []*tensor.Tensor
	var layerInputs []*tensor.Tensor
	last := p.first + zImageLayers*p.stride
	if p.layer != nil {
		d.refine, err = session.Compile(ctx, "Z-Image refiners", nil, p.joint, p.embedding)
		if err != nil {
			return nil, err
		}
		dynamic = []*tensor.Tensor{p.rows, p.condition}
		layerInputs = append(dynamic, p.weights[p.first:p.first+p.stride]...)
		d.layer, err = session.Compile(ctx, "Z-Image joint layer", layerInputs, p.layer)
		if err != nil {
			return nil, err
		}
	}
	d.program, err = session.Compile(ctx, "Z-Image denoiser", dynamic, p.velocity)
	if err != nil {
		return nil, err
	}
	for i, node := range p.weights {
		program := d.program
		if i < p.first {
			program = d.refine
		} else if i < last {
			continue
		}
		if err := session.Bind(ctx, program, path, node.Name, node, reads[i]); err != nil {
			return nil, fmt.Errorf("Z-Image: bind %s: %w", node.Name, err)
		}
	}
	if p.layer != nil {
		// The refiners' joint and time embedding share a lease, held
		// alongside consecutive layer outputs while the stack runs.
		fixed, err := d.refine.Graph.RetainedPoolBytes(d.refine.Inputs, nil)
		if err != nil {
			return nil, err
		}
		rows, err := d.layer.Graph.RetainedPoolBytes(d.layer.Inputs, layerInputs)
		if err != nil {
			return nil, err
		}
		d.keep = cache != nil
		d.blocks, err = graphruntime.NewBlockStreamer(ctx, session, fixed+2*rows, p.weights[p.first:p.first+p.stride], zImageLayers, func(block, weight int) ([]byte, error) {
			return reads[p.first+block*p.stride+weight]()
		})
		if err != nil {
			return nil, err
		}
	}
	return d, nil
}

func (d *ZImageDenoiser) execute(ctx context.Context, inputs map[*tensor.Tensor]reference.Value) (_ map[*tensor.Tensor]reference.Value, err error) {
	if d.blocks == nil {
		return d.session.Execute(ctx, d.program, inputs)
	}
	p := d.graph
	fixed, err := d.session.Retain(ctx, d.refine, inputs, nil)
	if err != nil {
		return nil, err
	}
	var previous *executor.RetainedOutputs
	defer func() { err = errors.Join(err, previous.Release(ctx), fixed.Release(ctx)) }()
	joint, ok := fixed.Value(p.joint)
	embedding, valid := fixed.Value(p.embedding)
	if !ok || !valid {
		return nil, errors.New("Z-Image: missing refiner output")
	}
	ptrs := make([]driver.DevicePtr, 2+p.stride)
	ptrs[0], ptrs[1] = joint.Pointer, embedding.Pointer
	err = d.blocks.ForEachBlock(ctx, func(_ int, weights []driver.DevicePtr) error {
		copy(ptrs[2:], weights)
		next, runErr := d.session.Retain(ctx, d.layer, nil, ptrs)
		releaseErr := previous.Release(ctx)
		previous = next
		if err := errors.Join(runErr, releaseErr); err != nil {
			return err
		}
		rows, ok := next.Value(p.layer)
		if !ok {
			return errors.New("Z-Image: missing joint residual")
		}
		ptrs[0] = rows.Pointer
		return nil
	})
	if err != nil {
		return nil, err
	}
	return d.session.ExecuteDevice(ctx, d.program, nil, ptrs[:2])
}

// inputs implements DiT::patchify with patch_last=false and the reversed
// DiscreteFlowDenoiser timestep from src/pipeline/diffusion_engine.cpp.
func (p *zImageDenoiserProgram) inputs(text, latent []float32, sigma float32) (map[*tensor.Tensor]reference.Value, error) {
	if len(text) != zImageTextWidth*int(p.text.Shape.RowCount()) || !(sigma >= 0 && sigma <= 1) {
		return nil, fmt.Errorf("Z-Image: invalid caption length %d or sigma %g", len(text), sigma)
	}
	packed, _, _, err := media.PackPlanar(latent, zImageChannels, p.gh*zImagePatch, p.gw*zImagePatch, zImagePatch, media.PatchChannelsLast)
	if err != nil {
		return nil, err
	}
	time := media.SinusoidalProgram{Dimensions: zImageTimeWidth, FrequencyBase: 10000, InputScale: 1}
	embedding, err := time.Encode32(float64(1000 - float32(1000*sigma)))
	if err != nil {
		return nil, err
	}
	return map[*tensor.Tensor]reference.Value{
		p.text:   {Shape: p.text.Shape, Data: text},
		p.latent: {Shape: p.latent.Shape, Data: packed},
		p.time:   {Shape: p.time.Shape, Data: embedding},
	}, nil
}

// Velocity predicts signed flow velocity for a planar [16,H/8,W/8] latent and token-major caption.
func (d *ZImageDenoiser) Velocity(ctx context.Context, text, latent []float32, sigma float32) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	p := d.graph
	inputs, err := p.inputs(text, latent, sigma)
	if err != nil {
		return nil, err
	}
	out, err := d.execute(ctx, inputs)
	if err != nil {
		return nil, err
	}
	velocity := out[p.velocity].Data
	if !checked.AllFinite32(velocity) {
		return nil, errors.New("Z-Image: non-finite velocity")
	}
	return media.UnpackPlanar(velocity, zImageChannels, p.gh, p.gw, zImagePatch, media.PatchChannelsLast)
}

// Close releases the transformer and its session.
func (d *ZImageDenoiser) Close(ctx context.Context) error {
	return errors.Join(d.blocks.Close(), d.session.Close(ctx))
}
