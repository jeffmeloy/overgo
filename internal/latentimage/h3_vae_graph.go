package latentimage

import (
	"fmt"
	"math"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// h3VAEGraph holds one tile's program. All tiles of an image share its geometry.
type h3VAEGraph struct {
	input, output *tensor.Tensor
	weights       tensor.WeightBindings
	static        map[*tensor.Tensor][]float32
}

// h3VAEWeight reduces the encoder's causal convolution to the only nonzero
// temporal tap of a still. Shortcuts and the quantizer have one tap already.
func h3VAEWeight(source *safetensors.Source, node *tensor.Tensor, buf *weightBuffer) ([]byte, error) {
	if node.Shape.Rank != 4 || node.Name == "post_quant_conv.weight" {
		return fluxDevTextWeight(source, node, buf)
	}
	k, in, out := node.Shape.Dims[0], node.Shape.Dims[2], node.Shape.Dims[3]
	value := source.Tensors[node.Name]
	if value.DType != "F16" || !slices.Equal(value.Shape, []uint64{out, in, k, k, k}) {
		return nil, fmt.Errorf("expected F16 causal convolution [%d %d %d %d %d], got %s %v", out, in, k, k, k, value.DType, value.Shape)
	}
	data, err := safetensors.ReadF32(value)
	if err != nil {
		return nil, err
	}
	if k != 1 {
		data = sliceTemporalTap(data, int(out), int(in), [3]int{int(k), int(k), int(k)}, int(k)-1)
	}
	return driver.Bytes(data), nil
}

// h3ReflectRows gathers HWC pixels with reflected borders. Strided convolutions
// pad only the right and bottom, keeping the upper-left sampling origin.
func h3ReflectRows(w, h, stride int) []uint32 {
	before := 2 - stride
	mirror := func(i, n int) int {
		if i < 0 {
			return 1
		}
		if i == n {
			return n - 2
		}
		return i
	}
	rows := make([]uint32, 0, (w+before+1)*(h+before+1))
	for y := -before; y <= h; y++ {
		for x := -before; x <= w; x++ {
			rows = append(rows, uint32(mirror(y, h)*w+mirror(x, w)))
		}
	}
	return rows
}

func h3EncoderGraph(w, h int) (*h3VAEGraph, error) {
	b := tensor.NewBuilder()
	p := &h3VAEGraph{}
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights}
	p.input = b.Input("pixels", dtype.F32, tensor.MustShape(3, uint64(w*h)))
	norm := func(name string, x *tensor.Tensor) *tensor.Tensor {
		c := x.Shape.Dims[0]
		return b.SiLUNative(b.GroupNormNative(x, bind.Input(name+".weight", c), bind.Input(name+".bias", c), h3EncoderGroups, h3EncoderEps))
	}
	conv := func(name string, x *tensor.Tensor, out uint64, k, stride, _ int) *tensor.Tensor {
		in := x.Shape.Dims[0]
		weight := bind.Input(name+".weight", uint64(k), uint64(k), in, out)
		bias := bind.Input(name+".bias", out)
		if k == 1 {
			return b.Add(b.MulMat(b.Reshape(weight, in, out), x), bias)
		}
		padded := b.GetRows(x, h3ReflectRows(w, h, stride))
		img := b.Reshape(padded, in, uint64(w+3-stride), uint64(h+3-stride))
		y := b.Conv2D(img, weight, bias, uint32(stride), uint32(stride), 0, 0, 0, 0, false)
		w, h = w/stride, h/stride
		return b.Reshape(y, out, uint64(w*h))
	}
	p.output = b.Transpose2D(h3EncoderLayers(p.input, norm, conv, b.Add))
	return p, b.Err()
}

const (
	h3EncoderGroups = 32
	h3EncoderEps    = 1e-6
)

// The still graph and the causal video encoder have the same residual stack.
// Only levels 1 and 2 stride in time, which leaves a still at one frame.
func h3EncoderLayers[T any](input T, norm func(string, T) T, conv func(name string, x T, out uint64, kernel, spatial, temporal int) T, add func(T, T) T) T {
	levels := [...]uint64{128, 256, 256, 512, 512, 1024}
	in := levels[0]
	x := conv("encoder.conv_in", input, in, 3, 1, 1)
	for i, c := range levels {
		level := fmt.Sprintf("encoder.down.%d.", i)
		for j := range 2 {
			base := fmt.Sprintf("%sblock.%d.", level, j)
			y := conv(base+"conv1", norm(base+"norm1", x), c, 3, 1, 1)
			y = conv(base+"conv2", norm(base+"norm2", y), c, 3, 1, 1)
			if in != c {
				x = conv(base+"nin_shortcut", x, c, 1, 1, 1)
				in = c
			}
			x = add(x, y)
		}
		if i < 4 {
			temporal := 1
			if i == 1 || i == 2 {
				temporal = 2
			}
			x = conv(level+"downsample.conv", x, c, 3, 2, temporal)
		}
	}
	x = conv("encoder.conv_out", norm("encoder.norm_out", x), 2*h3VAEChannels, 3, 1, 1)
	return conv("quant_conv", x, 2*h3VAEChannels, 1, 1, 1)
}

const (
	h3VAEHeads      = 16
	h3VAEHead       = 64
	h3VAERotary     = h3VAEHead / 2
	h3VAERegisters  = 4
	h3VAEDecoderEps = 1e-5
)

// h3VAERope places the patch centers in [-1,1] along height then width.
// Each pair of sine and cosine vectors covers the first half of a head.
// The four register tokens and the zero suffix have zero coordinates.
func h3VAERope(w, h int) []float32 {
	const perAxis = h3VAERotary / 4
	data := make([]float32, (w*h+h3VAERegisters+1)*h3VAERotary)
	for i := range len(data) / h3VAERotary {
		var pos [2]float64
		if i < w*h {
			pos = [2]float64{float64(2*(i/w)+1)/float64(h) - 1, float64(2*(i%w)+1)/float64(w) - 1}
		}
		for axis, coord := range pos {
			for j := range perAxis {
				angle := 2 * math.Pi * coord * math.Pow(100, -float64(j)/perAxis)
				s, c := math.Sincos(angle)
				at := i*h3VAERotary + axis*perAxis + j
				data[at], data[at+h3VAERotary/2] = float32(s), float32(c)
			}
		}
	}
	return data
}

// h3VAEQKV splits the projection within each head and normalizes all 64
// channels of Q and K before rotating only the first 32.
func h3VAEQKV(rope *rotaryGraph, qkv *tensor.Tensor) (q, k, v *tensor.Tensor) {
	b := rope.b
	component := func(index uint64) *tensor.Tensor {
		return b.GroupSlice(qkv, index*h3VAEHead, h3VAEHead, h3VAEHeads, 3*h3VAEHead)
	}
	rotate := func(head *tensor.Tensor) *tensor.Tensor {
		vec := b.RMSNorm(head, h3VAEDecoderEps)
		rotated := rope.rotate(rope.part(vec, 0, h3VAERotary))
		return b.Concat(rotated, rope.part(vec, h3VAERotary, h3VAEHead-h3VAERotary), 0)
	}
	return rotate(component(0)), rotate(component(1)), component(2)
}

func (codec H3VAEOptions) decoderGraph(w, h int) (*h3VAEGraph, error) {
	const dim = h3VAEHead * h3VAEHeads
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeNativeTensorCore)
	p := &h3VAEGraph{}
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F16}
	dense := flowDense(bind)
	patches := uint64(w * h)
	tokens := patches + h3VAERegisters + 1
	p.input = b.Input("latent", dtype.F32, tensor.MustShape(h3VAEChannels, patches))
	post := bind.Input("post_quant_conv.weight", 1, 1, h3VAEChannels, h3VAEChannels)
	x := b.Add(b.MulMat(b.Reshape(post, h3VAEChannels, h3VAEChannels), p.input), bind.Input("post_quant_conv.bias", h3VAEChannels))
	x = dense("decoder.x_embedder", x, dim)
	regs := bind.Input("decoder.register_tokens", dim, h3VAERegisters, 1)
	zero := b.Input("zero", dtype.F32, tensor.MustShape(dim, 1))
	x = b.Concat(b.Concat(x, b.Reshape(regs, dim, h3VAERegisters), 1), zero, 1)
	rope := rotaryGraph{b: b, storage: dtype.F32, headWidth: h3VAERotary, sequence: tokens}
	table := rope.rotaryInput("decoder.rope")
	p.static = map[*tensor.Tensor][]float32{zero: make([]float32, dim), table: h3VAERope(w, h)}
	for i := range 24 {
		base := fmt.Sprintf("decoder.transformer_blocks.%d.", i)
		y := b.WeightedRMSNorm(x, bind.Input(base+"norm1.weight", dim), h3VAEDecoderEps)
		qkv := dense(base+"attn.to_qkv", y, 3*dim)
		q, k, v := h3VAEQKV(&rope, qkv)
		attn := b.AttentionWithOptions(q, k, v, tensor.AttentionOptions{Scale: 1.0 / 8, NonCausalFlash: codec.FlashAttention})
		y = dense(base+"attn.to_out", b.Reshape(attn, dim, tokens), dim)
		x = b.Add(x, b.Multiply(y, bind.Input(base+"scale1", dim)))
		y = b.WeightedRMSNorm(x, bind.Input(base+"norm2.weight", dim), h3VAEDecoderEps)
		ff := dense(base+"ff.w1", y, 8*dim)
		gate, up := rope.part(ff, 0, 4*dim), rope.part(ff, 4*dim, 4*dim)
		y = dense(base+"ff.w2", b.Multiply(b.SiLUNative(gate), up), dim)
		x = b.Add(x, b.Multiply(y, bind.Input(base+"scale2", dim)))
	}
	x = b.FlatSlice(x, 0, dim, patches)
	x = b.AffineLayerNorm(x, bind.Input("decoder.norm_out.weight", dim), bind.Input("decoder.norm_out.bias", dim), h3VAEDecoderEps)
	p.output = dense("decoder.proj_out", x, 3*h3VAEStride*h3VAEStride)
	return p, b.Err()
}
