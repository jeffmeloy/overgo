package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/corepool"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/quant"
	"overgo/internal/roundoff"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

const (
	vsrHidden    = 1792
	vsrHead      = 64
	vsrTimeWidth = 512
	vsrTheta     = 10000
	vsrNoise     = 0.7
	vsrGGUF      = "Kandinsky-6.0-VSR-2.0-distilled2steps-Q8_0.gguf"
)

type VSRDenoiser struct {
	vsrStage
	time  *tensor.Tensor
	noise editNoiseStream
	rows  int
}

// NewVSRDenoiser loads the two-step 5932d053 transformer for a window.
// NABLA always includes its 11x7x7 sliding window of 8x8 spatial blocks.
// On a 2x4x4 block grid even the opposite corners are neighbors. Attention
// is therefore dense, and the common permutation of Q,K,V cancels at merge.
func NewVSRDenoiser(ctx context.Context, root string, shape media.MP4Shape, scale float64) (*VSRDenoiser, error) {
	plan, err := planVSR(shape, scale)
	if err != nil {
		return nil, err
	}
	grid := plan.tile.Div(vsrSnap)
	frames := 1 + (shape.Frames-1)/vsrTemporal
	if grid != image.Pt(32, 32) || frames > 2 {
		return nil, errors.New("video SR requires a square tile and at most two latent frames")
	}
	stream, err := newEditNoiseStream(0, 0)
	if err != nil {
		return nil, err
	}
	d := &VSRDenoiser{noise: stream, rows: grid.X * grid.Y * frames}
	d.graph = &vsrGraph{}
	if err := d.build(grid); err != nil {
		return nil, err
	}
	p := d.graph
	p.session, err = graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	p.program, err = p.session.Compile(ctx, "video SR transformer", []*tensor.Tensor{p.input, d.time}, p.output)
	if err == nil {
		err = d.bind(ctx, filepath.Join(root, vsrGGUF))
	}
	if err != nil {
		return nil, errors.Join(err, d.Close())
	}
	return d, nil
}

func (d *VSRDenoiser) build(size image.Point) error {
	p := d.graph
	b := tensor.NewBuilder()
	b.SetMulMatCompute(tensor.MulMatComputeBF16TensorCore)
	bind := tensor.WeightInputs{Builder: b, Bindings: &p.weights, MatrixType: dtype.F32}
	dense := func(name string, x *tensor.Tensor, width uint64) *tensor.Tensor {
		if b.Err() != nil {
			return nil
		}
		w := bind.Input(name+".weight", x.Shape.Dims[0], width)
		compute := tensor.MulMatComputeBF16TensorCore
		if w.Type == dtype.F32 {
			compute = tensor.MulMatComputeExact
		}
		return b.Add(b.MulMatWithCompute(w, x, compute), bind.Input(name+".bias", width))
	}
	rows := uint64(d.rows)
	d.time = b.Input("timestep", dtype.F32, tensor.MustShape(vsrHidden, 1))
	t := dense("time_embeddings.timestep_embedder.linear_1", d.time, vsrTimeWidth)
	t = dense("time_embeddings.timestep_embedder.linear_2", b.SiLU(t), vsrTimeWidth)
	t = b.Add(t, bind.Input("pooled_bias", vsrTimeWidth))
	finalTime := b.SiLU(t)
	round := b.BF16Round
	t = round(b.SiLU(round(t)))
	finalMod := dense("out_layer.modulation.out_layer", finalTime, 2*vsrHidden)
	bind.MatrixType = dtype.BF16
	p.input = b.Input("noisy", dtype.F32, tensor.MustShape(vsrChannels, rows))
	zeros := b.Scale(p.input, 0)
	input := b.Concat(b.Concat(p.input, zeros, 0), b.FlatSlice(zeros, 0, 1, rows), 0)
	x := round(dense("visual_embeddings.in_layer", input, vsrHidden))
	if b.Err() != nil {
		return b.Err()
	}
	var positions [3][]uint32
	for i := range d.rows {
		for axis, v := range [3]int{i / (size.X * size.Y), i / size.X % size.Y, i % size.X} {
			positions[axis] = append(positions[axis], uint32(v))
		}
	}
	rotate := func(y *tensor.Tensor) *tensor.Tensor {
		var joined *tensor.Tensor
		var offset uint64
		for axis, width := range [...]uint64{16, 24, 24} {
			part := b.Reshape(b.GroupSlice(y, offset, width, 1, width), width, vsrHidden/vsrHead, rows)
			scale := float32(.5)
			if axis == 0 {
				scale = 1
			}
			part = b.RoPEWithOptions(part, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: positions[axis], RotaryDimensions: uint32(width), FrequencyBase: vsrTheta, FrequencyScale: scale})
			if joined == nil {
				joined = part
			} else {
				joined = b.Concat(joined, part, 0)
			}
			offset += width
		}
		return round(joined)
	}
	field := func(m *tensor.Tensor, i uint64) *tensor.Tensor { return b.FlatSlice(m, i*vsrHidden, vsrHidden) }
	modulate := func(x, m *tensor.Tensor, i uint64) *tensor.Tensor {
		return round(b.AdaptiveShiftScale(b.LayerNorm(x, 1e-5), field(m, i), field(m, i+1)))
	}
	for i := range 32 {
		name := fmt.Sprintf("visual_transformer_blocks.%d.", i)
		m := round(dense(name+"visual_modulation.out_layer", t, 6*vsrHidden))
		h := modulate(x, m, 0)
		attn := name + "self_attention."
		heads := func(part string) *tensor.Tensor {
			y := round(dense(attn+"to_"+part, h, vsrHidden))
			y = b.Reshape(y, vsrHead, vsrHidden/vsrHead, rows)
			if part == "value" {
				return y
			}
			y = round(b.WeightedRMSNorm(y, bind.Input(attn+part+"_norm.weight", vsrHead), roundoff.F32Epsilon))
			return rotate(y)
		}
		a := b.AttentionWithOptions(heads("query"), heads("key"), heads("value"), tensor.AttentionOptions{Scale: float32(1 / math.Sqrt(vsrHead))})
		a = round(dense(attn+"out_layer", b.Reshape(round(a), vsrHidden, rows), vsrHidden))
		x = round(b.Add(x, b.Multiply(a, field(m, 2))))
		ff := name + "feed_forward.net."
		h = round(b.MulMat(bind.Input(ff+"0.proj.weight", vsrHidden, 4*vsrHidden), modulate(x, m, 3)))
		h = round(b.MulMat(bind.Input(ff+"2.weight", 4*vsrHidden, vsrHidden), round(b.GELUErf(h))))
		x = round(b.Add(x, b.Multiply(h, field(m, 5))))
	}
	p.output = round(dense("out_layer.out_layer", modulate(x, finalMod, 0), vsrChannels*vsrGrid))
	return b.Err()
}

// Match the 7bbb6024 loader's BF16 projections. Expand each Q8_0
// matrix once during upload and reuse its storage for all evaluations.
// Time, pooled bias and the final modulation stay in float32.
func (d *VSRDenoiser) bind(ctx context.Context, path string) (err error) {
	src, err := gguf.Open(dataroot.ReadPath(path))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, src.Close()) }()
	p := d.graph
	var buf []byte
	var decoded []float32
	var packed []uint16
	for _, node := range p.weights {
		info, ok := src.Tensor(node.Name)
		kind := dtype.F32
		if strings.HasPrefix(node.Name, "visual_transformer_blocks.") && node.Type == dtype.BF16 {
			kind = dtype.Q8_0
		}
		if !ok || !slices.Equal(info.Extents(), node.Shape.Slice()) || info.Type != kind {
			return fmt.Errorf("incompatible video SR transformer weight %s", node.Name)
		}
		err = p.session.Bind(ctx, p.program, path, node.Name, node, func() ([]byte, error) {
			if uint64(cap(buf)) < info.Size {
				buf = make([]byte, info.Size)
			}
			buf = buf[:info.Size]
			if err := src.ReadTensorData(info, buf); err != nil {
				return nil, err
			}
			n := 1
			for _, dim := range info.Extents() {
				n *= int(dim)
			}
			if cap(decoded) < n {
				decoded = make([]float32, n)
			}
			decoded = decoded[:n]
			if err := quant.DequantizeInto(info.Type, buf, decoded); err != nil {
				return nil, err
			}
			if node.Type == dtype.F32 {
				if strings.HasPrefix(node.Name, "visual_") || strings.HasPrefix(node.Name, "out_layer.out_layer.") {
					dtype.RoundBF16Slice(decoded)
				}
				return driver.Bytes(decoded), nil
			}
			if cap(packed) < n {
				packed = make([]uint16, n)
			}
			packed = packed[:n]
			corepool.Cores.Split(n, min(n, corepool.Cores.Size()), func(start, end int) {
				for i := start; i < end; i++ {
					packed[i] = dtype.Float32ToBF16(decoded[i])
				}
			})
			return driver.Bytes(packed), nil
		})
		if err != nil {
			return fmt.Errorf("video SR transformer %s: %w", node.Name, err)
		}
	}
	return nil
}

// Initial mixes independent Philox subsequences into each upscaled tile.
// A fixed tile size makes the offset a function of the tile index, so
// retrying a tile never advances hidden random state.
func (d *VSRDenoiser) Initial(tile []float32, seed uint64, index int) ([]float32, error) {
	if d.graph == nil || index < 0 || len(tile) != d.rows*vsrChannels {
		return nil, errors.New("wrong video SR latent tile size")
	}
	plan, advance, err := d.noise.plan(len(tile))
	if err != nil {
		return nil, err
	}
	if uint64(index) > math.MaxUint64/advance {
		return nil, errors.New("video SR noise offset overflow")
	}
	plan.Seed, plan.Offset = seed, uint64(index)*advance
	x := make([]float32, len(tile))
	if err := sampling.FillCounterNormalNoise(x, plan); err != nil {
		return nil, err
	}
	gain := float32(math.Sqrt(1 - vsrNoise*vsrNoise))
	round := dtype.RoundBF16
	for i, v := range tile {
		x[i] = round(round(gain*v) + round(vsrNoise*round(x[i])))
	}
	return x, nil
}

// Predict evaluates one knot of the two-step velocity grid.
func (d *VSRDenoiser) Predict(ctx context.Context, time float32, x []float32) ([]float32, error) {
	if d.graph == nil || len(x) != d.rows*vsrChannels {
		return nil, errors.New("video SR transformer requires an open program and one matching tile")
	}
	t, err := (media.SinusoidalProgram{Dimensions: vsrHidden, FrequencyBase: vsrTheta, InputScale: 1}).Encode32(float64(time))
	if err != nil {
		return nil, err
	}
	p := d.graph
	values, err := p.session.Execute(ctx, p.program, map[*tensor.Tensor]reference.Value{p.input: {Shape: p.input.Shape, Data: x}, d.time: {Shape: d.time.Shape, Data: t}})
	if err != nil {
		return nil, err
	}
	return values[p.output].Data, nil
}
