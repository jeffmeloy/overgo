package latentimage

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// Each entry is one frame of contiguous pixel rows [height*width, channels].
// Keeping frames separate also makes the residual stack a causal graph: the
// executor can release earlier frames as their final three-tap windows pass.
type h3Frames []*tensor.Tensor

type h3VideoBuilder struct {
	*tensor.Builder
	bind tensor.WeightInputs
	w, h int
}

func (b *h3VideoBuilder) norm(name string, x h3Frames) h3Frames {
	c := x[0].Shape.Dims[0]
	weight, bias := b.bind.Input(name+".weight", c), b.bind.Input(name+".bias", c)
	y := make(h3Frames, len(x))
	for i, frame := range x {
		y[i] = b.SiLU(b.GroupNormNative(frame, weight, bias, h3EncoderGroups, h3EncoderEps))
	}
	return y
}

func (b *h3VideoBuilder) conv(name string, x h3Frames, out uint64, kernel, spatial, temporal int) h3Frames {
	in, k := x[0].Shape.Dims[0], uint64(kernel)
	bias := b.bind.Input(name+".bias", out)
	y := make(h3Frames, (len(x)-1)/temporal+1)
	if kernel == 1 {
		matrix := b.Reshape(b.bind.Input(name+".weight", k, k, in, out), in, out)
		for i, frame := range x {
			y[i] = b.Add(b.MulMat(matrix, frame), bias)
		}
		return y
	}

	// Keep the three spatial reductions separate. A single F32 dot across
	// all 27 taps and 1024 channels loses precision. Each frame needs
	// reflection only once, and missing history contributes nothing.
	rows := h3ReflectRows(b.w, b.h, spatial)
	pw, ph := uint64(b.w+3-spatial), uint64(b.h+3-spatial)
	b.w, b.h = b.w/spatial, b.h/spatial
	planes := make(h3Frames, len(x))
	for i, frame := range x {
		planes[i] = b.Reshape(b.GetRows(frame, rows), in, pw, ph)
	}
	taps := make(h3Frames, kernel)
	// The tail has only two frames at the deepest levels.
	for j := max(0, kernel-1-(len(y)-1)*temporal); j < kernel; j++ {
		taps[j] = b.bind.Input(fmt.Sprintf("%s.weight/%d", name, j), k, k, in, out)
	}
	for i := range y {
		t := i * temporal
		var z *tensor.Tensor
		for j := max(0, kernel-1-t); j < kernel; j++ {
			// Pair the current frame with the bias, and the history
			// taps with one another. No path has three successive adds.
			var offset *tensor.Tensor
			if j == kernel-1 {
				offset = bias
			}
			part := b.Conv2D(planes[t+j+1-kernel], taps[j], offset, uint32(spatial), uint32(spatial), 0, 0, 0, 0, false)
			if z == nil {
				z = part
			} else {
				z = b.Add(z, part)
			}
		}
		y[i] = b.Reshape(z, out, uint64(b.w*b.h))
	}
	return y
}

func h3VideoEncoderGraph(frames, h, w int) (*h3VAEGraph, error) {
	p := &h3VAEGraph{}
	b := h3VideoBuilder{Builder: tensor.NewBuilder(), w: w, h: h}
	b.bind = tensor.WeightInputs{Builder: b.Builder, Bindings: &p.weights}
	plane := uint64(w * h)
	p.input = b.Input("pixels", dtype.F32, tensor.MustShape(plane*uint64(frames), 3))
	pixels := b.Transpose2D(p.input)
	x := make(h3Frames, frames)
	for i := range x {
		x[i] = b.FlatSlice(pixels, uint64(i)*plane*3, 3, plane)
	}
	y := h3EncoderLayers(x, b.norm, b.conv, func(x, y h3Frames) h3Frames {
		for i := range x {
			x[i] = b.Add(x[i], y[i])
		}
		return x
	})
	z := y[0]
	for _, frame := range y[1:] {
		z = b.Concat(z, frame, 1)
	}
	// Return only the posterior mean, in the host's planar [C,T,H,W] order.
	mean := b.GroupSlice(z, 0, h3VAEChannels, 1, 2*h3VAEChannels)
	p.output = b.Transpose2D(b.Reshape(mean, h3VAEChannels, uint64(len(y)*b.w*b.h)))
	return p, b.Err()
}

func (e *h3VideoEncoder) deviceWeight(node *tensor.Tensor) ([]float32, error) {
	shape := node.Shape.Slice()
	slices.Reverse(shape)
	name, mark, split := strings.Cut(node.Name, "/")
	if len(shape) == 4 {
		k := shape[3]
		shape = []uint64{shape[0], shape[1], k, k, k}
	}
	data := e.read(name, shape...)
	if e.err != nil || !split {
		return data, e.err
	}
	// Bind each tap once across both graphs. Release the host copy
	// after splitting the last tap of this layer.
	tap, err := strconv.Atoi(mark)
	if err != nil {
		return nil, err
	}
	if tap == 2 {
		delete(e.weights, name)
	}
	return sliceTemporalTap(data, int(shape[0]), int(shape[1]), [3]int{3, 3, 3}, tap), nil
}

// The two graphs share weights. Each can keep distinct input and output
// leases, and a table of reflected row indices. RetainedPoolBytes charges
// the table in a power-of-two bucket, covering its resident page charge.
func h3VideoPendingBytes(p *h3VAEGraph, program *graphruntime.ResidentProgram, includeWeights bool) (uint64, error) {
	need, err := program.Graph.RetainedPoolBytes(program.Inputs, p.weights)
	if err != nil || !includeWeights {
		return need, err
	}
	for _, node := range p.weights {
		size, err := node.Shape.Bytes(node.Type)
		if err != nil {
			return 0, err
		}
		charge, ok := graphruntime.ResidentCharge(size)
		if !ok {
			return 0, errors.New("H3 VAE: weight size overflow")
		}
		need += charge
	}
	return need, nil
}

func (e *h3VideoEncoder) deviceChunks(path string, pixels []float32, frames, h, w int) (_ []float32, err error) {
	session, err := graphruntime.NewResidentSession(0)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, session.Close()) }()

	// Prepare the largest graph first. The two programs share the same
	// arena, convolution workspace and resident weights.
	type chunk struct {
		*h3VAEGraph
		program *graphruntime.ResidentProgram
	}
	chunks := make(map[int]chunk)
	lengths := []int{h3RunFrames, h3HeadFrames}
	if frames <= h3RunFrames {
		lengths = lengths[1:]
	}
	var need uint64
	for _, n := range lengths {
		p, err := h3VideoEncoderGraph(n, min(h, h3VAETile)*h3VAEStride, min(w, h3VAETile)*h3VAEStride)
		if err != nil {
			return nil, err
		}
		program, err := session.Compile(e.ctx, "H3 video encoder", nil, p.output)
		if err != nil {
			return nil, err
		}
		pending, err := h3VideoPendingBytes(p, program, len(chunks) == 0)
		if err != nil {
			return nil, err
		}
		need += pending
		chunks[n] = chunk{p, program}
	}
	err = session.Do(e.ctx, func(state *device.State) error {
		free, _, err := state.Driver.MemInfo()
		if err == nil && need > free {
			return &executor.MemoryCapacityError{Required: need, Available: free}
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	for _, n := range lengths {
		p := chunks[n]
		// Reflection indices are fixed for every tile of this length.
		err := p.program.Inputs.BindStaticAttributes(func(words []uint32) (driver.DevicePtr, error) {
			node := &tensor.Tensor{Type: dtype.I32, Shape: tensor.MustShape(uint64(len(words)))}
			return session.Keep(e.ctx, "H3 video reflection", fmt.Sprint(n), node, func() ([]byte, error) {
				return driver.Bytes(words), nil
			})
		})
		if err != nil {
			return nil, err
		}
		for _, node := range p.weights {
			err := session.Bind(e.ctx, p.program, path, node.Name, node, func() ([]byte, error) {
				data, err := e.deviceWeight(node)
				return driver.Bytes(data), err
			})
			if err != nil {
				return nil, err
			}
		}
	}
	return h3VideoChunks(pixels, frames, h, w, func(tile h3Volume) ([]float32, error) {
		p := chunks[tile.t]
		result, err := session.Retain(e.ctx, p.program, map[*tensor.Tensor]reference.Value{
			p.input: {Shape: p.input.Shape, Data: tile.data},
		}, nil)
		if err != nil {
			return nil, err
		}
		value, err := result.CopyToHost(e.ctx, p.output)
		return value.Data, errors.Join(err, result.Release())
	})
}
