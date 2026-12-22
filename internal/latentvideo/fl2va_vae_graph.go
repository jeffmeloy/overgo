package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// stable-diffusion.cpp 532d2c15 model/vae/minimax_h3_vae.hpp, original video
// decoder. The installed FP16 transformer has 36 blocks and 32 heads.
const (
	fl2vaDim       = 2048
	fl2vaHead      = 64
	fl2vaHeads     = fl2vaDim / fl2vaHead
	fl2vaVAELayers = 36
	fl2vaRegisters = 4
	fl2vaPairs     = 3 * 8
	fl2vaEpsilon   = 1e-5
)

type fl2vaVAEGraph struct {
	w, h                    int
	input, output, sin, cos *tensor.Tensor
	weights                 tensor.WeightBindings
}

// fl2vaVAERope centers time, height and width independently in the tile.
// The four register tokens and zero suffix have identity rotations.
func fl2vaVAERope(w, h int) (sin, cos []float32) {
	const pairs = fl2vaPairs / 3
	var omega [pairs]float32
	for i := range omega {
		omega[i] = 1 / float32(math.Pow(100, float64(i)/pairs))
	}
	position := func(i, n int) float32 {
		return (2*((float32(i)+0.5)/float32(n)) - 1) * (2 * math.Pi)
	}
	patches := w * h * fl2vaWindow
	sin = make([]float32, (patches+fl2vaRegisters+1)*fl2vaPairs)
	cos = make([]float32, len(sin))
	for i := range patches {
		coords := [3]float32{position(i/(w*h), fl2vaWindow), position(i/w%h, h), position(i%w, w)}
		for axis, pos := range coords {
			for j, freq := range omega {
				s, c := math.Sincos(float64(pos * freq))
				at := i*fl2vaPairs + axis*pairs + j
				sin[at], cos[at] = float32(s), float32(c)
			}
		}
	}
	for i := patches * fl2vaPairs; i < len(cos); i++ {
		cos[i] = 1
	}
	return sin, cos
}

// fl2vaVAEQKV splits within each head. Q and K normalize over 64 lanes,
// rotate the first 48 as two halves and retain the last 16 unchanged.
func fl2vaVAEQKV(b *tensor.Builder, qkv, sin, cos *tensor.Tensor) (q, k, v *tensor.Tensor) {
	component := func(i uint64) *tensor.Tensor {
		return b.GroupSlice(qkv, i*fl2vaHead, fl2vaHead, fl2vaHeads, 3*fl2vaHead)
	}
	rotate := func(x *tensor.Tensor) *tensor.Tensor {
		norm := b.RMSNorm(x, fl2vaEpsilon)
		part := func(start, size uint64) *tensor.Tensor {
			return b.Reshape(b.GroupSlice(norm, start, size, 1, size), size, fl2vaHeads, sin.Shape.Dims[2])
		}
		a, c := part(0, fl2vaPairs), part(fl2vaPairs, fl2vaPairs)
		left := b.Add(b.Multiply(a, cos), b.Scale(b.Multiply(c, sin), -1))
		right := b.Add(b.Multiply(a, sin), b.Multiply(c, cos))
		return b.Concat(b.Concat(left, right, 0), part(2*fl2vaPairs, fl2vaHead-2*fl2vaPairs), 0)
	}
	return rotate(component(0)), rotate(component(1)), component(2)
}

func (profile FL2VAProfile) decoderGraph(w, h int) (*fl2vaVAEGraph, error) {
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	p := &fl2vaVAEGraph{w: w, h: h}
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F16}
	dense := func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		weight := bind.Input(name+".weight", x.Shape.Dims[0], out)
		return b.Add(b.MulMat(weight, x), bind.Input(name+".bias", out))
	}
	patches := uint64(w * h * fl2vaWindow)
	tokens := patches + fl2vaRegisters + 1
	p.input = b.Input("latent", dtype.F32, tensor.MustShape(fl2vaChannels, patches))
	// The 1x1x1 post-quant convolution is a matrix at every voxel.
	x := dense("post_quant_conv", p.input, fl2vaChannels)
	x = dense("decoder.x_embedder", x, fl2vaDim)
	reg := bind.Input("decoder.register_tokens", fl2vaDim, fl2vaRegisters, 1)
	zero := b.Scale(b.FlatSlice(x, 0, fl2vaDim, 1), 0)
	x = b.Concat(b.Concat(x, b.Reshape(reg, fl2vaDim, fl2vaRegisters), 1), zero, 1)
	p.sin = b.Input("sin", dtype.F32, tensor.MustShape(fl2vaPairs, 1, tokens))
	p.cos = b.Input("cos", dtype.F32, p.sin.Shape)
	for layer := range fl2vaVAELayers {
		base := fmt.Sprintf("decoder.transformer_blocks.%d.", layer)
		y := b.WeightedRMSNorm(x, bind.Input(base+"norm1.weight", fl2vaDim), fl2vaEpsilon)
		q, k, v := fl2vaVAEQKV(b, dense(base+"attn.to_qkv", y, 3*fl2vaDim), p.sin, p.cos)
		attn := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: 1.0 / 8, NonCausalFlash: profile.FlashAttention})
		y = dense(base+"attn.to_out", b.Reshape(attn, fl2vaDim, tokens), fl2vaDim)
		x = b.Add(x, b.Multiply(y, bind.Input(base+"scale1", fl2vaDim)))
		y = b.WeightedRMSNorm(x, bind.Input(base+"norm2.weight", fl2vaDim), fl2vaEpsilon)
		ff := dense(base+"ff.w1", y, 8*fl2vaDim)
		half := func(offset uint64) *tensor.Tensor {
			return b.Reshape(b.GroupSlice(ff, offset, 4*fl2vaDim, 1, 4*fl2vaDim), 4*fl2vaDim, tokens)
		}
		y = dense(base+"ff.w2", b.Multiply(b.SiLUNative(half(0)), half(4*fl2vaDim)), fl2vaDim)
		x = b.Add(x, b.Multiply(y, bind.Input(base+"scale2", fl2vaDim)))
	}
	x = b.FlatSlice(x, 0, fl2vaDim, patches)
	x = b.AffineLayerNorm(x, bind.Input("decoder.norm_out.weight", fl2vaDim), bind.Input("decoder.norm_out.bias", fl2vaDim), fl2vaEpsilon)
	// Decoder constructs proj_out with Linear's force_f32 flag.
	bind.MatrixType = dtype.F32
	p.output = dense("decoder.proj_out", x, fl2vaPatchValues)
	return p, b.Err()
}

// pendingBytes validates every checkpoint slot before the first upload.
// The only weights larger than 512 KiB are whole 2 MiB pages. Smaller
// weights use resident placement's 256-byte alignment. The latent
// shares its upload bucket with one KV length word per attention layer.
func (p *fl2vaVAEGraph) pendingBytes(source *safetensors.Source) (uint64, error) {
	input, err := p.input.Shape.Bytes(p.input.Type)
	if err != nil {
		return 0, err
	}
	const alignment = 256
	attributes, _ := checked.Align(4*fl2vaVAELayers, alignment)
	total := uint64(1) << bits.Len64(input+attributes-1)
	for _, node := range append(slices.Clone(p.weights), p.sin, p.cos) {
		if node != p.sin && node != p.cos {
			shape := node.Shape.Slice()
			slices.Reverse(shape)
			if node.Name == "post_quant_conv.weight" {
				shape = append(shape, 1, 1, 1)
			}
			t := source.Tensors[node.Name]
			if t.DType != "F16" || !slices.Equal(t.Shape, shape) {
				return 0, fmt.Errorf("FL2VA video VAE: %s is %s %v, want F16 %v", node.Name, t.DType, t.Shape, shape)
			}
		}
		n, err := node.Shape.Bytes(node.Type)
		if err != nil {
			return 0, err
		}
		// Untiled RoPE can span device pages. Equal-sized sin and cos
		// bind last and neither fits in the other's slack.
		aligned, ok := graphruntime.ResidentCharge(n)
		if !ok {
			return 0, errors.New("FL2VA video VAE: input size overflow")
		}
		total += aligned
	}
	return total, nil
}

func (p *fl2vaVAEGraph) bind(ctx context.Context, s *graphruntime.ResidentSession, program *graphruntime.ResidentProgram, path string, source *safetensors.Source) error {
	var buffer []byte
	for _, node := range p.weights {
		err := s.Bind(ctx, program, path, node.Name, node, func() ([]byte, error) {
			t := source.Tensors[node.Name]
			if node.Type == dtype.F32 {
				data, err := safetensors.ReadF32(t)
				return driver.Bytes(data), err
			}
			if int64(cap(buffer)) < t.Size() {
				buffer = make([]byte, t.Size())
			}
			data := buffer[:t.Size()]
			_, err := t.ReadAt(data, 0)
			return data, err
		})
		if err != nil {
			return fmt.Errorf("FL2VA video VAE: %s: %w", node.Name, err)
		}
	}
	sin, cos := fl2vaVAERope(p.w, p.h)
	if err := s.BindF32(ctx, program, path, p.sin, sin); err != nil {
		return err
	}
	return s.BindF32(ctx, program, path, p.cos, cos)
}

// prepareFL2VAVAE measures the compiled arena and kernel staging before
// placing the weights. Shrink only the spatial tile, down to the original
// VAE's four-cell minimum. Every tile sees the same seven temporal tokens.
func (profile FL2VAProfile) prepareFL2VAVAE(ctx context.Context, s *graphruntime.ResidentSession, source *safetensors.Source, w, h int, budget uint64) (*fl2vaVAEGraph, *graphruntime.ResidentProgram, error) {
	var need, available uint64
	// vae.hpp get_tile_sizes at 532d2c15 clamps the minimum to the latent axis.
	side, minimum := max(w, h), max(w, h)
	if profile.TiledVAE {
		side, minimum = min(256/fl2vaStride, side), min(4, minimum)
	}
	for ; ; side-- {
		p, err := profile.decoderGraph(min(w, side), min(h, side))
		if err != nil {
			return nil, nil, err
		}
		need, err = p.pendingBytes(source)
		if err != nil {
			return nil, nil, err
		}
		if budget > 0 && need > budget {
			if side > minimum {
				continue
			}
			return nil, nil, fmt.Errorf("FL2VA video VAE inputs: %w", &executor.MemoryCapacityError{Required: need, Available: budget})
		}
		program, err := s.Compile(ctx, "FL2VA video VAE", nil, p.output)
		if err != nil {
			return nil, nil, err
		}
		err = s.Do(ctx, func(state *device.State) error {
			free, _, err := state.Driver.MemInfo()
			available = free
			return err
		})
		if err != nil {
			return nil, nil, err
		}
		if budget > 0 {
			stats, err := s.Stats()
			if err != nil {
				return nil, nil, err
			}
			available = min(available, budget-min(budget, stats.Device.CurrentBytes))
		}
		if need <= available {
			return p, program, nil
		}
		if side <= minimum {
			return nil, nil, fmt.Errorf("FL2VA video VAE after graph allocation: %w", &executor.MemoryCapacityError{Required: need, Available: available})
		}
		if err := s.ReleaseStageMemory(ctx); err != nil {
			return nil, nil, err
		}
	}
}
