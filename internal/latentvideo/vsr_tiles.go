package latentvideo

import (
	"context"
	"errors"
	"image"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/media"
)

// Diffusers 0.42.0 Kandinsky6SRPipeline, with the released 5932d053
// transformer tile sizes in width, height order. VAE strides, training
// clock and minimum overlap are fixed by this route.
const (
	vsrSnap     = 16
	vsrTemporal = 4
	vsrFPS      = 24
	vsrOverlap  = 0.2
)

type vsrLayout struct {
	input, output, tile image.Point
	factor, frames      int
	origins             []image.Point
}

// Layout is for a single uninterrupted window. At 9/4 scale the encoder
// receives a bilinear 9/8 resize rounded to its own grid before the 2x bank.
func planVSR(shape media.MP4Shape, scale float64) (vsrLayout, error) {
	var p vsrLayout
	if shape.FPS != vsrFPS || shape.Frames < 1 || (shape.Frames-1)%vsrTemporal != 0 {
		return p, errors.New("video SR requires a 24 fps window of 1 + 4k frames")
	}
	if shape.Width < 1 || shape.Height < 1 || shape.Width > artifact.MaxContentBytes/shape.Height {
		return p, errors.New("video SR has invalid source dimensions")
	}
	p.input, p.frames = image.Pt(shape.Width, shape.Height), shape.Frames
	switch scale {
	case 2, 4:
		p.factor = int(scale)
	case 2.25:
		p.factor = 2
		resize := func(n int) int { return vsrSnap * int(math.RoundToEven(float64(n)*1.125/vsrSnap)) }
		p.input = image.Pt(resize(shape.Width), resize(shape.Height))
	default:
		return p, errors.New("video SR supports 2x, 2.25x and 4x")
	}
	p.output = p.input.Mul(p.factor)
	if p.input.X%vsrSnap != 0 || p.input.Y%vsrSnap != 0 || p.input.X == 0 || p.input.Y == 0 || p.output.X > artifact.MaxContentBytes/float32Bytes/p.output.Y {
		return p, errors.New("video SR requires a complete 16-pixel latent grid within the output size limit")
	}
	aspect := func(size image.Point) float64 { return float64(size.X) / float64(size.Y) }
	ratio, best := aspect(p.input), math.Inf(1)
	for _, size := range []image.Point{{X: 512, Y: 512}, {X: 768, Y: 512}, {X: 512, Y: 768}} {
		if gap := math.Abs(aspect(size) - ratio); gap < best {
			best, p.tile = gap, size
		}
	}
	side := p.tile.Div(p.factor)
	if p.input.X < side.X || p.input.Y < side.Y {
		return p, errors.New("video SR source is smaller than its trained tile")
	}
	positions := func(length, tile int) []int {
		span := (length - tile) / vsrSnap
		stride := max(1, int(float64(tile)*(1-vsrOverlap)/vsrSnap))
		gaps := (span + stride - 1) / stride
		points := make([]int, gaps+1)
		for i := range gaps {
			points[i+1] = vsrSnap * int(math.RoundToEven(float64((i+1)*span)/float64(gaps)))
		}
		return points
	}
	lefts := positions(p.input.X, side.X)
	for _, y := range positions(p.input.Y, side.Y) {
		for _, x := range lefts {
			p.origins = append(p.origins, image.Pt(x, y))
		}
	}
	return p, nil
}

// BlendVSR reconstructs one window from the decoded tiles of the input.
// The callback receives a rectangle on the encoder's resized pixel grid.
func BlendVSR(ctx context.Context, shape media.MP4Shape, scale float64, decode func(image.Rectangle) ([]float32, error), sink VideoFrameSink) error {
	p, err := planVSR(shape, scale)
	if err != nil {
		return err
	}
	return p.blend(ctx, decode, sink)
}

// Blend decoder outputs in [-1,1] using the periodic Hann window without
// its endpoints, then return planar RGB frames in [0,1]. One weight plane
// serves all frames and channels. Tile buffers can be reused immediately.
func (p vsrLayout) blend(ctx context.Context, decode func(image.Rectangle) ([]float32, error), sink VideoFrameSink) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	window := func(n int) []float32 {
		w := make([]float32, n)
		for i := range w {
			v := math.Sin(math.Pi * float64(i+1) / float64(n+2))
			w[i] = float32(v * v)
		}
		return w
	}
	frames, pixels := p.frames, p.output.X*p.output.Y
	if pixels <= 0 || frames <= 0 || frames > math.MaxInt/float32Bytes/media.RGBChannels/pixels {
		return errors.New("invalid video SR window")
	}
	weights := make([]float32, pixels)
	sum := make([]float32, frames*media.RGBChannels*pixels)
	wx, wy := window(p.tile.X), window(p.tile.Y)
	area := p.tile.X * p.tile.Y
	for _, origin := range p.origins {
		if err := ctx.Err(); err != nil {
			return err
		}
		tile, err := decode(image.Rectangle{Min: origin, Max: origin.Add(p.tile.Div(p.factor))})
		if err != nil {
			return err
		}
		if len(tile) != frames*media.RGBChannels*area {
			return errors.New("video SR decoder changed tile dimensions")
		}
		at := origin.Mul(p.factor)
		for y, vertical := range wy {
			if err := ctx.Err(); err != nil {
				return err
			}
			row := (at.Y+y)*p.output.X + at.X
			for x, horizontal := range wx {
				weights[row+x] += vertical * horizontal
			}
			for c := range media.RGBChannels {
				for t := range frames {
					src := tile[(c*frames+t)*area+y*p.tile.X:][:p.tile.X]
					dst := sum[(t*media.RGBChannels+c)*pixels+row:][:p.tile.X]
					for x, raw := range src {
						if !checked.Finite32(raw) {
							return errors.New("video SR decoder produced an invalid pixel")
						}
						unit := min(1, max(-1, (raw+1)*(128/127.5)-1))
						dst[x] += vertical * wx[x] * unit
					}
				}
			}
		}
	}
	for i := range frames {
		if err := ctx.Err(); err != nil {
			return err
		}
		frame := sum[i*media.RGBChannels*pixels:][:media.RGBChannels*pixels]
		for c := range media.RGBChannels {
			for j, w := range weights {
				v := frame[c*pixels+j] / w
				if !checked.Finite32(v) {
					return errors.New("video SR produced an invalid frame")
				}
				frame[c*pixels+j] = min(1, max(0, v/2+.5))
			}
		}
		if err := sink(i, frame, p.output.Y, p.output.X); err != nil {
			return err
		}
	}
	return nil
}
