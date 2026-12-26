package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"slices"

	"overgo/internal/graphruntime"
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

type h3VisionSpec struct {
	prefix                      string
	width, intermediate, output uint64
	layers                      int
	// taps are the blocks, in increasing order, whose rows DeepStack merges into the decoder's first layers.
	taps []int
	ggml bool
}

var h3ImageVision = h3VisionSpec{"visual.", h3VisionWidth, 4304, h3QwenWidth, 27, []int{8, 16, 24}, false}
var h3VideoVision = h3VisionSpec{"model.visual.", 1024, 4096, 2560, 24, []int{5, 11, 17}, true}

// h3DonorVision is Qwen3.5-4B's tower, the Plato's Key donor's: the 4B keyframe tower's geometry without DeepStack.
var h3DonorVision = h3VisionSpec{"model.visual.", 1024, 4096, 2560, 24, nil, true}

type h3QwenVision struct {
	weights           tensor.WeightBindings
	patches, position *tensor.Tensor
	// outputs are the merger's rows, then each tap's DeepStack rows.
	outputs []*tensor.Tensor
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

func (span h3QwenSpan) pixels(pic image.Image) ([]float32, error) {
	size := pic.Bounds().Size()
	pixels, err := media.ScaleBilinearLikeComfyUI(pic, size.X, size.Y)
	if err != nil {
		return nil, err
	}
	height, width := span.height*32, span.width*32
	if height != size.Y || width != size.X {
		return media.BilinearLikeComfyUI(pixels, size.Y, size.X, 3, height, width)
	}
	return pixels, nil
}

func (v h3VisionSpec) patches(span h3QwenSpan, table []float32) ([]float32, []float32, error) {
	first, err := span.pixels(span.first)
	if err != nil {
		return nil, nil, err
	}
	second := first
	if span.second != nil {
		second, err = span.pixels(span.second)
		if err != nil {
			return nil, nil, err
		}
	}
	width := span.width * 32
	ys, xs := h3PatchGrid(span)
	patches := make([]float32, len(ys)*h3VisionPatch)
	channels := int(v.width)
	position := make([]float32, len(ys)*channels)
	for i := range ys {
		y, x := int(ys[i]), int(xs[i])
		patch := patches[i*h3VisionPatch:]
		for dy := range 16 {
			for dx := range 16 {
				at := ((y*16+dy)*width + x*16 + dx) * 3
				for c := range 3 {
					// Conv3d reads [channel, frame, y, x].
					offset := c*512 + dy*16 + dx
					patch[offset] = first[at+c]*2 - 1
					patch[offset+256] = second[at+c]*2 - 1
				}
			}
		}
		// GGML computes interpolation weights in double and sums in F32.
		// ComfyUI rounds both the weights and intermediate sums to BF16.
		y0, x0, weights := h3PositionWeights[float32](y, x, span)
		if v.ggml {
			y0, x0, weights = h3PositionWeights[float64](y, x, span)
		}
		row := position[i*channels : (i+1)*channels]
		for j, w := range weights {
			index := min(47, y0+j/2)*48 + min(47, x0+j%2)
			values := table[index*channels:]
			if v.ggml {
				for k := range row {
					row[k] += values[k] * w
				}
				continue
			}
			w = dtype.RoundBF16(w)
			for k := range row {
				row[k] = dtype.RoundBF16(row[k] + dtype.RoundBF16(values[k]*w))
			}
		}
	}
	return patches, position, nil
}

func h3PositionWeights[T float32 | float64](y, x int, span h3QwenSpan) (int, int, [4]float32) {
	fy, fx := T(y*47)/T(span.height*2-1), T(x*47)/T(span.width*2-1)
	y0, x0 := int(fy), int(fx)
	dy, dx := fy-T(y0), fx-T(x0)
	return y0, x0, [4]float32{float32((1 - dy) * (1 - dx)), float32((1 - dy) * dx), float32(dy * (1 - dx)), float32(dy * dx)}
}

// h3VisionRoPE rotates the Y and X quarters against the matching quarters of the second half.
func h3VisionRoPE(b *tensor.Builder, x *tensor.Tensor, ys, xs []uint32) *tensor.Tensor {
	rows := uint64(len(ys))
	quarter := x.Shape.Dims[0] / 4
	axis := func(offset uint64, positions []uint32) *tensor.Tensor {
		pair := b.Reshape(b.GroupSlice(x, offset, quarter, 2, 2*quarter), 2*quarter, 16, rows)
		rotated := b.RoPEWithOptions(pair, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions, RotaryDimensions: uint32(2 * quarter), FrequencyBase: 10000, FrequencyScale: 1})
		return b.Reshape(rotated, quarter, 2, 16*rows)
	}
	return b.Reshape(b.Concat(axis(0, ys), axis(quarter, xs), 0), 4*quarter, 16, rows)
}

// graph builds the tower for one grid. A projection adapters names adds its LoRA's scale·Up(Down·x) in F32.
func (v h3VisionSpec) graph(span h3QwenSpan, adapters map[string]encoderAdapter) (*h3QwenVision, error) {
	width, head := v.width, v.width/16
	g := &h3QwenVision{}
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeExact)
	w := tensor.WeightInputs{Builder: b, Bindings: &g.weights, MatrixType: dtype.BF16}
	norm := func(x *tensor.Tensor, key string, size uint64) *tensor.Tensor {
		return b.AffineLayerNorm(x, w.Input(key+".weight", size), w.Input(key+".bias", size), 1e-6)
	}
	dense := flowDense(w)
	linear := func(name string, x *tensor.Tensor, out uint64) *tensor.Tensor {
		y := dense(name, x, out)
		adapter, held := adapters[name+".weight"]
		if !held {
			return y
		}
		down := w.InputOf(dtype.BF16, adapter.down, adapter.downShape.Dims[:2]...)
		up := w.InputOf(dtype.BF16, adapter.up, adapter.upShape.Dims[:2]...)
		return b.Add(y, b.Scale(b.MulMat(up, b.MulMat(down, x)), adapter.scale))
	}
	ys, xs := h3PatchGrid(span)
	rows := uint64(len(ys))
	g.patches = b.Input("patches", dtype.F32, tensor.MustShape(h3VisionPatch, rows))
	g.position = b.Input("position", dtype.F32, tensor.MustShape(width, rows))
	x := b.Add(linear(v.prefix+"patch_embed.proj", g.patches, width), g.position)
	merge := func(key string, postShuffle bool) *tensor.Tensor {
		merged := width * 4
		var y *tensor.Tensor
		if postShuffle {
			y = norm(b.Reshape(x, merged, rows/4), key+".norm", merged)
		} else {
			y = b.Reshape(norm(x, key+".norm", width), merged, rows/4)
		}
		y = b.GELUErf(linear(key+".linear_fc1", y, merged))
		return linear(key+".linear_fc2", y, v.output)
	}
	for layer := range v.layers {
		key := fmt.Sprintf("%sblocks.%d.", v.prefix, layer)
		n := norm(x, key+"norm1", width)
		qkv := linear(key+"attn.qkv", n, width*3)
		part := func(offset uint64) *tensor.Tensor { return b.GroupSlice(qkv, offset, head, 16, head) }
		q, k := h3VisionRoPE(b, part(0), ys, xs), h3VisionRoPE(b, part(width), ys, xs)
		attn := b.AttentionWithOptions(q, k, part(2*width), tensor.AttentionOptions{Scale: 1 / float32(math.Sqrt(float64(head)))})
		x = b.Add(x, linear(key+"attn.proj", b.Reshape(attn, width, rows), width))
		n = norm(x, key+"norm2", width)
		up := b.GELUTanhExact(linear(key+"mlp.linear_fc1", n, v.intermediate))
		x = b.Add(x, linear(key+"mlp.linear_fc2", up, width))
		if i := slices.Index(v.taps, layer); i >= 0 {
			g.outputs = append(g.outputs, merge(fmt.Sprintf("%sdeepstack_merger_list.%d", v.prefix, i), true))
		}
	}
	g.outputs = slices.Insert(g.outputs, 0, merge(v.prefix+"merger", false))
	return g, b.Err()
}

// A grid fixes the patch positions and attention geometry. Bind the
// tower once for adjacent pictures or frame pairs on that grid, keeping
// attention independent and scattering each result to its own prompt span.
func (s *h3QwenStream) vision(ctx context.Context, spans []h3QwenSpan, embedding []float32, deep *[3][]float32, v h3VisionSpec) error {
	for len(spans) > 0 {
		n := 1
		for n < len(spans) && spans[n].height == spans[0].height && spans[n].width == spans[0].width {
			n++
		}
		if err := s.visionGrid(ctx, spans[:n], embedding, deep, v); err != nil {
			return err
		}
		spans = spans[n:]
	}
	return nil
}

func (s *h3QwenStream) visionGrid(ctx context.Context, spans []h3QwenSpan, embedding []float32, deep *[3][]float32, v h3VisionSpec) (err error) {
	weight := s.source.Tensors[v.prefix+"pos_embed.weight"]
	if weight.DType != "BF16" || !slices.Equal(weight.Shape, []uint64{2304, v.width}) {
		return errors.New("H3: invalid vision position table")
	}
	table, err := safetensors.ReadF32(weight)
	if err != nil {
		return err
	}
	g, err := v.graph(spans[0], s.adapters)
	if err != nil {
		return err
	}
	program, err := s.bind(ctx, g.weights, nil, g.outputs...)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, s.session.Release(program), s.session.ReleaseStageMemory()) }()
	for _, span := range spans {
		pixels, positions, err := v.patches(span, table)
		if err != nil {
			return err
		}
		results, err := s.session.Execute(ctx, program, map[*tensor.Tensor]reference.Value{
			g.patches:  {Shape: g.patches.Shape, Data: pixels},
			g.position: {Shape: g.position.Shape, Data: positions},
		})
		if err != nil {
			return err
		}
		start := span.start * int(v.output)
		copy(embedding[start:], results[g.outputs[0]].Data)
		for i, output := range g.outputs[1:] {
			if deep[i] == nil {
				deep[i] = make([]float32, len(embedding))
			}
			copy(deep[i][start:], results[output].Data)
		}
	}
	return nil
}

// KeyframeVision inserts the 4B tower's patch and three DeepStack outputs into the expanded prompt.
func (p *H3QwenPrompt) KeyframeVision(ctx context.Context, session *graphruntime.ResidentSession, source *safetensors.Source, path string, pictures []image.Image, embedding []float32) (deep [3][]float32, err error) {
	if len(pictures) != len(p.images) || len(embedding) != len(p.IDs)*int(h3VideoVision.output) {
		return deep, errors.New("H3: keyframes and embedding do not match the prompt")
	}
	stream := h3QwenStream{session: session, source: source, path: path}
	spans := slices.Clone(p.images)
	for i, pic := range pictures {
		spans[i].first, spans[i].second = pic, nil
	}
	err = stream.vision(ctx, spans, embedding, &deep, h3VideoVision)
	return deep, err
}
