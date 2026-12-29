package latentmusic

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/jsonfile"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

type codecConfig struct {
	Class     string `json:"_class_name"`
	Channels  int    `json:"decoder_channels"`
	Latent    int    `json:"decoder_input_channels"`
	Audio     int    `json:"audio_channels"`
	Rate      int    `json:"sampling_rate"`
	Multiples []int  `json:"channel_multiples"`
	Ratios    []int  `json:"downsampling_ratios"`
}

var dilations = [...]int{1, 3, 9} // OobleckResidualUnit sequence in diffusers
const convRadius = 3              // centered seven-tap input, output and residual convolutions

// halo projects both output margins backwards through each upsampling stage.
// A transposed kernel spans two strides, cropped by half a stride on each side.
func (c codecConfig) halo() int {
	radius := convRadius
	for _, stride := range c.Ratios {
		for _, d := range dilations {
			radius += d * convRadius
		}
		radius = (radius + stride/2 + stride - 1) / stride
	}
	return radius + convRadius
}

type audioDecoder struct {
	ctx     context.Context
	session *graphruntime.ResidentSession
	cfg     codecConfig
	source  *safetensors.Source
	weights map[string][]float32
	err     error
}

func (d *audioDecoder) read(name string, dims ...uint64) []float32 {
	if d.err != nil {
		return nil
	}
	if d.err = d.ctx.Err(); d.err != nil {
		return nil
	}
	t := d.source.Tensors["decoder."+name]
	if !slices.Equal(t.Shape, dims) || t.DType != "BF16" {
		d.err = fmt.Errorf("Oobleck %s: expected BF16 %v, got %s %v", name, dims, t.DType, t.Shape)
		return nil
	}
	if v, ok := d.weights[name]; ok {
		return v
	}
	v, e := safetensors.ReadF32(t)
	d.err = e
	if e == nil {
		d.weights[name] = v
	}
	return v
}

func (d *audioDecoder) snake(x []float32, name string, width int, save bool) []float32 {
	a := d.read(name+".alpha", 1, uint64(width), 1)
	b := d.read(name+".beta", 1, uint64(width), 1)
	if d.err != nil {
		return nil
	}
	scale, inv := make([]float32, width), make([]float32, width)
	for i := range scale {
		scale[i] = float32(math.Exp(float64(a[i])))
		inv[i] = 1 / (float32(math.Exp(float64(b[i]))) + 1e-9) // Snake1d stabilizer
	}
	y := x
	if save {
		y = make([]float32, len(x))
	}
	hostmath.ParallelRangeF64(len(x)/width, width, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			start := row * width
			for ch, v := range x[start : start+width] {
				s := float32(math.Sin(float64(scale[ch] * v)))
				y[start+ch] = v + inv[ch]*(s*s)
			}
		}
	})
	return y
}

// A normal kernel is [out,in,tap]. The transposed kernel is [in,out,tap]
// with each phase split over adjacent input ticks. Fold weight_norm on
// dimension zero before rearranging the taps for the shared CUDA products.
func (d *audioDecoder) kernel(name string, in, out, taps, stride int) []float32 {
	if d.err != nil {
		return nil
	}
	if w := d.weights[name]; w != nil {
		return w
	}
	rows, cols := out, in
	if stride > 1 {
		rows, cols = in, out
	}
	g := d.read(name+".weight_g", uint64(rows), 1, 1)
	v := d.read(name+".weight_v", uint64(rows), uint64(cols), uint64(taps))
	if d.err != nil {
		return nil
	}
	packed := make([]float32, len(v))
	hostmath.ParallelRangeF64(rows, cols*taps, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := v[i*cols*taps:][:cols*taps]
			var ss float64
			for _, a := range row {
				ss += float64(a) * float64(a)
			}
			factor := g[i] / float32(math.Sqrt(ss))
			for j, a := range row {
				col, k := j/taps, j%taps
				dst := (k*out+i)*in + col
				if stride > 1 {
					dst = ((1-k/stride)*stride*out+k%stride*out+col)*in + i
				}
				packed[dst] = factor * a
			}
		}
	})
	delete(d.weights, name+".weight_v")
	if !checked.AllFinite32(packed) {
		d.err = fmt.Errorf("invalid Oobleck kernel %s", name)
		return nil
	}
	d.weights[name] = packed
	return packed
}

func (d *audioDecoder) conv(x []float32, name string, in, out, taps, spacing, stride int) []float32 {
	w := d.kernel(name, in, out, taps, stride)
	var bias []float32
	if name != "conv2" {
		bias = d.read(name+".bias", uint64(out))
	}
	if d.err != nil {
		return nil
	}
	n := len(x) / in
	pad, rows := taps/2*spacing, n
	if stride > 1 {
		pad, rows, taps = 1, n+1, 2
	}
	if pad > 0 {
		padded := make([]float32, (n+2*pad)*in)
		copy(padded[pad*in:], x)
		x = padded
	}
	y, e := d.products(x, w, in, out*stride, taps, rows, spacing)
	if e != nil {
		d.err = fmt.Errorf("Oobleck %s: %w", name, e)
		return nil
	}
	if stride > 1 {
		y = y[stride/2*out:][:n*stride*out]
	}
	if bias != nil {
		hostmath.ParallelRangeF64(len(y)/out, out, func(lo, hi int) {
			for row := lo; row < hi; row++ {
				for ch, v := range bias {
					y[row*out+ch] += v
				}
			}
		})
	}
	return y
}

// Keep time as rows and channels contiguous. Offset each tap by its
// dilation before projecting it, avoiding a full im2col expansion.
func (d *audioDecoder) products(x, w []float32, in, out, taps, n, dilation int) (v []float32, err error) {
	b := tensor.NewBuilder()
	input := b.Input("activation", dtype.F32, tensor.MustShape(uint64(in), uint64(len(x)/in)))
	feeds := map[*tensor.Tensor]reference.Value{input: {Shape: input.Shape, Data: x}}
	nodes := []*tensor.Tensor{input}
	var y *tensor.Tensor
	for j := range taps {
		a := input
		if taps > 1 {
			a = b.FlatSlice(input, uint64(j*dilation*in), uint64(in), uint64(n))
		}
		weight := b.Input(fmt.Sprintf("tap.%d", j), dtype.F32, tensor.MustShape(uint64(in), uint64(out)))
		nodes = append(nodes, weight)
		feeds[weight] = reference.Value{Shape: weight.Shape, Data: w[j*in*out:][:in*out]}
		z := b.MulMatWithCompute(weight, a, tensor.MulMatComputeExact)
		if j == 0 {
			y = z
		} else {
			y = b.Add(y, z)
		}
	}
	if err = b.Err(); err != nil {
		return nil, err
	}
	prog, err := d.session.Compile(d.ctx, "Oobleck", nodes, y)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, d.session.Release(prog)) }()
	got, err := d.session.Execute(d.ctx, prog, feeds)
	if err != nil {
		return nil, err
	}
	return got[y].Data, nil
}

func (d *audioDecoder) block(x []float32) []float32 {
	c := d.cfg
	in := c.Channels * c.Multiples[len(c.Multiples)-1]
	x = d.conv(x, "conv1", c.Latent, in, 7, 1, 1)
	for i := range c.Ratios {
		stage := fmt.Sprintf("block.%d.", i)
		at := len(c.Ratios) - 1 - i
		stride := c.Ratios[at]
		out := c.Channels
		if at > 0 {
			out *= c.Multiples[at-1]
		}
		x = d.snake(x, stage+"snake1", in, false)
		x = d.conv(x, stage+"conv_t1", in, out, 2*stride, 1, stride)
		for j, dilation := range dilations {
			r := fmt.Sprintf("%sres_unit%d.", stage, j+1)
			y := d.snake(x, r+"snake1", out, true)
			y = d.conv(y, r+"conv1", out, out, 7, dilation, 1)
			y = d.snake(y, r+"snake2", out, false)
			y = d.conv(y, r+"conv2", out, out, 1, 1, 1)
			if d.err != nil {
				return nil
			}
			for k, v := range y {
				x[k] += v
			}
		}
		in = out
	}
	x = d.snake(x, "snake1", in, false)
	return d.conv(x, "conv2", in, c.Audio, 7, 1, 1)
}

// Decode the [frame,channel] latents into two planar channels, preserving
// every sample in each chunk's interior and discarding its context.
func decodeStereo(ctx context.Context, s *graphruntime.ResidentSession, dir string, latent []float32, chunk int) (pcm []float32, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	var c codecConfig
	if err = jsonfile.Decode(filepath.Join(dir, "config.json"), &c); err != nil {
		return nil, err
	}
	hop, ok := checked.ProductInt(c.Ratios...)
	if c.Class != "AutoencoderOobleck" || c.Audio != 2 || c.Rate != 48000 || c.Latent <= 0 || c.Channels <= 0 || !ok || hop != c.Rate/25 ||
		len(c.Multiples) != len(c.Ratios) || len(c.Ratios) == 0 || len(latent) == 0 || len(latent)%c.Latent != 0 || chunk <= 0 {
		return nil, errors.New("invalid Oobleck decoder layout")
	}
	for i, r := range c.Ratios {
		if r <= 0 || r%2 != 0 || c.Multiples[i] <= 0 {
			return nil, errors.New("invalid Oobleck upsampling stage")
		}
	}
	source, err := safetensors.OpenSource(dir)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, source.Close()) }()
	d := audioDecoder{ctx: ctx, session: s, cfg: c, source: source, weights: map[string][]float32{}}
	frames := len(latent) / c.Latent
	samples, ok := checked.ProductInt(c.Audio, frames, hop)
	if !ok {
		return nil, errors.New("Oobleck sample count overflow")
	}
	pcm = make([]float32, samples)
	margin := c.halo()
	for first := 0; first < frames; {
		end := first + min(chunk, frames-first)
		lo, hi := max(0, first-margin), min(frames, end+margin)
		y := d.block(latent[lo*c.Latent : hi*c.Latent])
		if d.err != nil {
			return nil, d.err
		}
		if !checked.AllFinite32(y) {
			return nil, errors.New("non-finite Oobleck output")
		}
		for i := first * hop; i < end*hop; i++ {
			pcm[i], pcm[frames*hop+i] = y[2*(i-lo*hop)], y[2*(i-lo*hop)+1]
		}
		first = end
	}
	return pcm, nil
}
