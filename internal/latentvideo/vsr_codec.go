package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"

	"math"
	"overgo/internal/media"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// K-VAE in the 5932d053 release has two residual blocks at each
// encoder level. Time is halved after levels one and two. Spatial
// pooling combines adjacent columns and folds row parity into channels.
func (b *vsrLayers) down(name string, x *tensor.Tensor, temporal bool) *tensor.Tensor {
	width := x.Shape.Dims[0] * 2
	spatial := b.strided(name+".spatial_conv", x, width, 1, 3, 1, 2)
	var halves [2][]uint32
	for t := range b.frames {
		for y := 0; y < b.size.Y; y += 2 {
			for j := 0; j < b.size.X; j += 2 {
				for col := range halves {
					index := uint32((t*b.size.Y+y)*b.size.X + j + col)
					halves[col] = append(halves[col], index, index+uint32(b.size.X))
				}
			}
		}
	}
	b.size = b.size.Div(2)
	average := func(x *tensor.Tensor, rows [2][]uint32) *tensor.Tensor {
		return b.BF16Round(b.Scale(b.Add(b.GetRows(x, rows[0]), b.GetRows(x, rows[1])), .5))
	}
	// Each gathered pair is [top channels | bottom channels]. Pixel
	// unshuffle needs [channel 0 top, channel 0 bottom, channel 1 top,...].
	pooled := b.Reshape(average(x, halves), width, spatial.Shape.Dims[1])
	order := make([]uint32, width)
	for i := range order {
		order[i] = uint32(i/2 + i%2*(len(order)/2))
	}
	pooled = b.Transpose2D(b.GetRows(b.Transpose2D(pooled), order))
	x = b.BF16Round(b.Add(spatial, pooled))
	if temporal {
		var pairs [2][]uint32
		area := b.size.X * b.size.Y
		for t := 0; t < b.frames; t += 2 {
			for i := range area {
				pairs[0] = append(pairs[0], uint32(max(0, t-1)*area+i))
				pairs[1] = append(pairs[1], uint32(t*area+i))
			}
		}
		pooled = average(x, pairs)
		y := b.conv(name+".temporal_conv.0.conv", x, width, 2, 1)
		y = b.strided(name+".temporal_conv.1.conv", y, width, 2, 1, 2, 1)
		x = b.BF16Round(b.Add(pooled, y))
		b.frames = (b.frames + 1) / 2
	}
	return b.conv(name+".linear", x, width, 1, 1)
}

func (b *vsrLayers) codecBlock(name string, x *tensor.Tensor, width uint64) *tensor.Tensor {
	y := b.activate(name+".norm1", x)
	y = b.conv(name+".conv1.conv", y, width, 3, 3)
	y = b.activate(name+".norm2", y)
	y = b.conv(name+".conv2.conv", y, width, 3, 3)
	if x.Shape.Dims[0] != width {
		x = b.conv(name+".nin_shortcut", x, width, 1, 1)
	}
	return b.BF16Round(b.Add(x, y))
}

func compileVSREncoder(size image.Point, frames int) (*vsrGraph, error) {
	b := newVSRLayers(size, frames, true)
	p := b.graph
	p.input = b.Input("pixels", dtype.F32, tensor.MustShape(media.RGBChannels, uint64(size.X*size.Y*frames)))
	widths := [...]uint64{16, 128, 256, 512, 1024}
	x := b.conv("encoder.conv_in.conv", p.input, widths[0], 3, 3)
	for level, width := range widths {
		name := fmt.Sprintf("encoder.down.%d", level)
		x = b.codecBlock(name+".block.0", x, width)
		x = b.codecBlock(name+".block.1", x, width)
		if level < len(widths)-1 {
			x = b.down(name+".downsample", x, level == 1 || level == 2)
		}
	}
	x = b.codecBlock("encoder.mid.block_1", x, widths[len(widths)-1])
	x = b.codecBlock("encoder.mid.block_2", x, widths[len(widths)-1])
	x = b.activate("encoder.norm_out", x)
	x = b.conv("encoder.conv_out.conv", x, 2*vsrChannels, 3, 3)
	// Sampling uses the posterior mean. Do not download log variance.
	p.output = b.Transpose2D(b.Reshape(b.GroupSlice(x, 0, vsrChannels, 1, vsrChannels), vsrChannels, x.Shape.Dims[1]))
	return p, b.Err()
}

// VSRCodec owns independent, shape-bound encoder and decoder programs.
// Weights survive adjacent tiles. No frame data carries across calls.
type VSRCodec struct{ encoder, decoder vsrStage }

func (c *VSRCodec) Close() error { return errors.Join(c.encoder.Close(), c.decoder.Close()) }

// Encode takes interleaved RGB bytes on the original pixel grid.
func (c *VSRCodec) Encode(ctx context.Context, root string, shape media.MP4Shape, scale float64, rgb []byte) ([]float32, error) {
	layout, err := planVSR(shape, scale)
	if err != nil {
		return nil, err
	}
	frameSize := shape.Width * shape.Height * media.RGBChannels
	if len(rgb)%frameSize != 0 || len(rgb)/frameSize != shape.Frames {
		return nil, errors.New("video SR source differs from its frame grid")
	}
	size := layout.input
	// The first level after spatial pooling has 128 channels on a
	// quarter grid. It is the largest feature plane in this encoder.
	if shape.Frames > 1+vsrTemporal || size.X*size.Y > math.MaxInt32/(128/4)/shape.Frames {
		return nil, errors.New("video SR encoder window exceeds the compiled feature grid")
	}
	pixels := make([]float32, 0, shape.Frames*size.X*size.Y*media.RGBChannels)
	row := make([]float32, frameSize)
	for t := range shape.Frames {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		for i, v := range rgb[t*frameSize:][:frameSize] {
			row[i] = float32(v)/255*2 - 1
		}
		frame := row
		if size != image.Pt(shape.Width, shape.Height) {
			frame, err = media.BilinearLikeComfyUI(row, shape.Height, shape.Width, media.RGBChannels, size.Y, size.X)
			if err != nil {
				return nil, err
			}
		}
		for _, v := range frame {
			signed := dtype.RoundBF16(dtype.RoundBF16(v) + 1)
			pixels = append(pixels, dtype.RoundBF16(dtype.RoundBF16(signed*(127.5/128))-1))
		}
	}
	key := vsrKey{root: root, size: size, frames: shape.Frames}
	if err := c.encoder.prepare(ctx, key, "vae", func() (*vsrGraph, error) { return compileVSREncoder(size, shape.Frames) }); err != nil {
		return nil, err
	}
	return c.encoder.run(ctx, pixels)
}

func (b *vsrLayers) temporal(name string, x *tensor.Tensor) *tensor.Tensor {
	// Keep the causal first frame. Each subsequent latent frame serves
	// two successive output frames, including the conditioning input.
	area := b.size.X * b.size.Y
	b.frames = 2*b.frames - 1
	rows := make([]uint32, area*b.frames)
	for i := range rows {
		rows[i] = uint32(((i/area+1)/2)*area + i%area)
	}
	x, b.cond = b.GetRows(x, rows), b.GetRows(b.cond, rows)
	y := b.conv(name+".temporal_conv.conv", x, x.Shape.Dims[0], 3, 1)
	return b.BF16Round(b.Add(x, y))
}

func compileVSRDecoder(size image.Point, frames int) (*vsrGraph, error) {
	b := newVSRLayers(size, frames, true)
	p := b.graph
	p.input = b.Input("sample", dtype.F32, tensor.MustShape(vsrChannels, uint64(size.X*size.Y*frames)))
	// Bound gathered patches by the largest full-resolution activation
	// (the last spatial upsample), independent of the kernel's tap count.
	b.patchLimit = min(b.patchLimit, size.X*size.Y*vsrSnap*vsrSnap*((frames-1)*vsrTemporal+1)*vsrPixelWidth)
	b.cond = p.input
	widths := [...]uint64{16, vsrPixelWidth, vsrFinalWidth, vsrMidWidth, vsrBaseWidth}
	x := b.conv("decoder.conv_in.conv", p.input, vsrBaseWidth, 3, 3)
	x = b.codecBlock("decoder.mid.block_1", x, vsrBaseWidth)
	x = b.codecBlock("decoder.mid.block_2", x, vsrBaseWidth)
	for level := len(widths) - 1; level >= 0; level-- {
		name := fmt.Sprintf("decoder.up.%d", level)
		for block := range 3 {
			x = b.codecBlock(fmt.Sprintf("%s.block.%d", name, block), x, widths[level])
		}
		if level == 0 {
			break
		}
		if level == 3 || level == 2 {
			x = b.temporal(name+".upsample", x)
		}
		x = b.spatial(name+".upsample", x, true)
	}
	x = b.activate("decoder.norm_out", x)
	p.output = b.Transpose2D(b.conv("decoder.conv_out.conv", x, media.RGBChannels, 3, 3))
	return p, b.Err()
}

// Decode reconstructs a single channels-last PiFlow sample into
// channel-first RGB for BlendVSR. The input sample remains immutable.
func (c *VSRCodec) Decode(ctx context.Context, root string, shape media.MP4Shape, scale float64, sample []float32) ([]float32, error) {
	layout, err := planVSR(shape, scale)
	if err != nil {
		return nil, err
	}
	size := layout.tile.Div(vsrSnap)
	frames := 1 + (shape.Frames-1)/vsrTemporal
	if shape.Frames > 1+vsrTemporal || len(sample) != frames*size.X*size.Y*vsrChannels {
		return nil, errors.New("video SR sample differs from its tile grid")
	}
	data := make([]float32, len(sample))
	for i, v := range sample {
		data[i] = dtype.RoundBF16(v / vsrLatentScale)
	}
	key := vsrKey{root: root, size: size, frames: frames}
	if err := c.decoder.prepare(ctx, key, "vae", func() (*vsrGraph, error) { return compileVSRDecoder(size, frames) }); err != nil {
		return nil, err
	}
	return c.decoder.run(ctx, data)
}
