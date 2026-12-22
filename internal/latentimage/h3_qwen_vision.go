package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"slices"

	"overgo/internal/media"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

const (
	h3VisionWidth = 1152
	h3VisionPatch = 3 * 2 * 16 * 16
)

type h3QwenVision struct {
	weights           tensor.WeightBindings
	patches, position *tensor.Tensor
	outputs           [4]*tensor.Tensor
}

// h3PatchGrid lists the four patches of each merged token consecutively.
func h3PatchGrid(span h3QwenSpan) (ys, xs []uint32) {
	count := span.width * span.height * 4
	ys, xs = make([]uint32, count), make([]uint32, count)
	for i := range ys {
		ys[i] = uint32(i/4/span.width*2 + i/2%2)
		xs[i] = uint32(i/4%span.width*2 + i%2)
	}
	return ys, xs
}

func h3QwenPatches(pic image.Image, span h3QwenSpan, table []float32) ([]float32, []float32, error) {
	size := pic.Bounds().Size()
	pixels, err := media.ScaleBilinearLikeComfyUI(pic, size.X, size.Y)
	if err != nil {
		return nil, nil, err
	}
	height, width := span.height*32, span.width*32
	if height != size.Y || width != size.X {
		pixels, err = media.BilinearLikeComfyUI(pixels, size.Y, size.X, 3, height, width)
		if err != nil {
			return nil, nil, err
		}
	}
	ys, xs := h3PatchGrid(span)
	patches := make([]float32, len(ys)*h3VisionPatch)
	position := make([]float32, len(ys)*h3VisionWidth)
	for i := range ys {
		y, x := int(ys[i]), int(xs[i])
		patch := patches[i*h3VisionPatch:]
		for dy := range 16 {
			for dx := range 16 {
				at := ((y*16+dy)*width + x*16 + dx) * 3
				for c := range 3 {
					v := pixels[at+c]*2 - 1
					// Conv3d reads [channel, frame, y, x] with the still repeated twice.
					offset := c*512 + dy*16 + dx
					patch[offset], patch[offset+256] = v, v
				}
			}
		}
		// ComfyUI interpolates the learned 48 x 48 table at its own BF16 precision.
		fy, fx := float32(y*47)/float32(span.height*2-1), float32(x*47)/float32(span.width*2-1)
		y0, x0 := int(fy), int(fx)
		dy, dx := fy-float32(y0), fx-float32(x0)
		row := position[i*h3VisionWidth : (i+1)*h3VisionWidth]
		for j, w := range [...]float32{(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx} {
			index := min(47, y0+j/2)*48 + min(47, x0+j%2)
			values := table[index*h3VisionWidth:]
			w = dtype.RoundBF16(w)
			for k := range row {
				row[k] = dtype.RoundBF16(row[k] + dtype.RoundBF16(values[k]*w))
			}
		}
	}
	return patches, position, nil
}

// h3VisionRoPE rotates the Y and X quarters against the matching quarters of the second half.
func h3VisionRoPE(b *tensor.Builder, x *tensor.Tensor, ys, xs []uint32) *tensor.Tensor {
	rows := uint64(len(ys))
	axis := func(offset uint64, positions []uint32) *tensor.Tensor {
		pair := b.Reshape(b.GroupSlice(x, offset, 18, 2, 36), 36, 16, rows)
		rotated := b.RoPEWithOptions(pair, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions, RotaryDimensions: 36, FrequencyBase: 10000, FrequencyScale: 1})
		return b.Reshape(rotated, 18, 2, 16*rows)
	}
	return b.Reshape(b.Concat(axis(0, ys), axis(18, xs), 0), 72, 16, rows)
}

func h3VisionGraph(span h3QwenSpan) (*h3QwenVision, error) {
	const width = h3VisionWidth
	g := &h3QwenVision{}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeExact)
	w := tensor.WeightInputs{Builder: b, Bindings: &g.weights, MatrixType: dtype.BF16}
	norm := func(x *tensor.Tensor, key string, size uint64) *tensor.Tensor {
		return b.AffineLayerNorm(x, w.Input(key+".weight", size), w.Input(key+".bias", size), 1e-6)
	}
	linear := flowDense(w)
	ys, xs := h3PatchGrid(span)
	rows := uint64(len(ys))
	g.patches = b.Input("patches", dtype.F32, tensor.MustShape(h3VisionPatch, rows))
	g.position = b.Input("position", dtype.F32, tensor.MustShape(width, rows))
	x := b.Add(linear("visual.patch_embed.proj", g.patches, width), g.position)
	merge := func(key string, postShuffle bool) *tensor.Tensor {
		const merged = width * 4
		var y *tensor.Tensor
		if postShuffle {
			y = norm(b.Reshape(x, merged, rows/4), key+".norm", merged)
		} else {
			y = b.Reshape(norm(x, key+".norm", width), merged, rows/4)
		}
		y = b.GELUErf(linear(key+".linear_fc1", y, merged))
		return linear(key+".linear_fc2", y, h3QwenWidth)
	}
	for layer := range 27 {
		key := fmt.Sprintf("visual.blocks.%d.", layer)
		n := norm(x, key+"norm1", width)
		qkv := linear(key+"attn.qkv", n, width*3)
		part := func(offset uint64) *tensor.Tensor { return b.GroupSlice(qkv, offset, 72, 16, 72) }
		q, k := h3VisionRoPE(b, part(0), ys, xs), h3VisionRoPE(b, part(width), ys, xs)
		attn := b.AttentionWithOptions(q, k, part(2*width), tensor.AttentionOptions{Scale: 1 / float32(math.Sqrt(72))})
		x = b.Add(x, linear(key+"attn.proj", b.Reshape(attn, width, rows), width))
		n = norm(x, key+"norm2", width)
		up := b.GELUTanhExact(linear(key+"mlp.linear_fc1", n, 4304))
		x = b.Add(x, linear(key+"mlp.linear_fc2", up, width))
		if i := slices.Index([]int{8, 16, 24}, layer); i >= 0 {
			g.outputs[i+1] = merge(fmt.Sprintf("visual.deepstack_merger_list.%d", i), true)
		}
	}
	g.outputs[0] = merge("visual.merger", false)
	return g, b.Err()
}

func (s *h3QwenStream) vision(ctx context.Context, pic image.Image, span h3QwenSpan, embedding []float32, deep *[3][]float32) (err error) {
	weight := s.source.Tensors["visual.pos_embed.weight"]
	if weight.DType != "BF16" || !slices.Equal(weight.Shape, []uint64{2304, h3VisionWidth}) {
		return errors.New("H3: invalid vision position table")
	}
	table, err := safetensors.ReadF32(weight)
	if err != nil {
		return err
	}
	pixels, positions, err := h3QwenPatches(pic, span, table)
	if err != nil {
		return err
	}
	g, err := h3VisionGraph(span)
	if err != nil {
		return err
	}
	program, err := s.bind(ctx, g.weights, nil, g.outputs[:]...)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, s.session.Release(ctx, program), s.session.ReleaseStageMemory(ctx)) }()
	results, err := s.session.Execute(ctx, program, map[*tensor.Tensor]reference.Value{
		g.patches:  {Shape: g.patches.Shape, Data: pixels},
		g.position: {Shape: g.position.Shape, Data: positions},
	})
	if err != nil {
		return err
	}
	start := span.start * h3QwenWidth
	copy(embedding[start:], results[g.outputs[0]].Data)
	for i := range deep {
		if deep[i] == nil {
			deep[i] = make([]float32, len(embedding))
		}
		copy(deep[i][start:], results[g.outputs[i+1]].Data)
	}
	return nil
}
