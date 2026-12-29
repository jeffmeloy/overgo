package latentvideo

import (
	"context"
	"errors"
	"fmt"
	"image"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
)

// Each call processes one shot window. Seed 42 and the ordering of the
// tiles follow the pinned 7bbb6024 CUDA comparison.
const vsrWindow = 1 + vsrTemporal

func (c *VSRCodec) window(ctx context.Context, root string, shape media.MP4Shape, scale float64, rgb []byte, up *VSRUpscaler, d *VSRDenoiser, sink VideoFrameSink) error {
	plan, err := planVSR(shape, scale)
	if err != nil {
		return err
	}
	// The denoiser outlives all three sequential stages. Share its
	// workspace, releasing each stage's own program on shape changes.
	for _, stage := range []*vsrStage{&c.encoder, &c.decoder, &up.vsrStage} {
		if stage.shared != d.graph.session {
			if err := stage.Close(); err != nil {
				return err
			}
			stage.shared = d.graph.session
		}
	}
	mean, err := c.Encode(ctx, root, shape, scale, rgb)
	if err != nil {
		return err
	}
	// Retain only the small upscaled samples while collecting the tile
	// inputs. Decoded RGB tiles are consumed immediately by the blend.
	tiles := make([][]float32, 0, len(plan.origins))
	err = up.Upscale(ctx, root, shape, scale, mean, func(x []float32) error {
		initial, err := d.Initial(x, 42, len(tiles))
		if err == nil {
			tiles = append(tiles, initial)
		}
		return err
	})
	if err != nil {
		return err
	}
	if len(tiles) != len(plan.origins) {
		return errors.New("incomplete video SR tile grid")
	}
	return plan.blend(ctx, func(_ image.Rectangle) ([]float32, error) {
		x := tiles[0]
		tiles = tiles[1:]
		sample, err := WalkVSR(ctx, x, func(time float32, values []float32) ([]float32, error) { return d.Predict(ctx, time, values) })
		if err != nil {
			return nil, err
		}
		return c.Decode(ctx, root, shape, scale, sample)
	}, sink)
}

func vsrCuts(text string, frames int) ([]int, error) {
	if text == "" {
		return nil, nil
	}
	var cuts []int
	last := 0
	for part := range strings.SplitSeq(text, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil {
			return nil, fmt.Errorf("invalid shot cut frame: %w", err)
		}
		if n <= last || n >= frames {
			return nil, fmt.Errorf("enter increasing cut frames between 1 and %d", frames-1)
		}
		cuts = append(cuts, n)
		last = n
	}
	return cuts, nil
}

type storedVSR struct {
	root  string
	model artifact.ID
	scale float64
	cuts  string
}

func newStoredVSR(ctx context.Context, e media.ClipEnhancement, fps int) (*storedVSR, error) {
	if fps != vsrFPS || e.VideoSR != 2 && e.VideoSR != 2.25 && e.VideoSR != 4 {
		return nil, errors.New("choose 24 fps and a scale of 2×, 2.25× or 4× for Kandinsky VSR")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return nil, err
	}
	root := roots.ResolveModelPath("Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF")
	inv, err := modelartifact.FromHFPathContext(ctx, root, nil)
	if err != nil {
		return nil, fmt.Errorf("install the Kandinsky 6.0 VSR 2.0 Q8_0 release with VAE and latent upscaler: %w", err)
	}
	if inv.Manifest.ID.String() != "model:sha256:3ffb7559b33f9718d41a29eedef25ed969e92589b012bc2b12fda7ab65d1f593" {
		return nil, errors.New("install the verified two-step 5932d053 Q8_0 bundle for Kandinsky VSR")
	}
	return &storedVSR{root, inv.Manifest.ID, e.VideoSR, e.Cuts}, nil
}

func (s *storedVSR) record(codec string) *media.Finish {
	return &media.Finish{Method: "kandinsky-vsr-2.0-window5-v1", Scale: s.scale, Runtime: []artifact.ID{s.model}, Encoder: codec}
}

func (s *storedVSR) outputSize(shape media.MP4Shape) (image.Point, error) {
	side := 256
	if s.scale == 4 {
		side = 128
	}
	if shape.Width != side || shape.Height != side {
		return image.Point{}, fmt.Errorf("for Kandinsky VSR %g× choose %d×%d input", s.scale, side, side)
	}
	shape.Frames = vsrWindow
	layout, err := planVSR(shape, s.scale)
	return layout.output, err
}

// Align a preview to the same shot-relative windows as the complete export.
// A shared endpoint needs both neighbors even for a one-frame preview.
func vsrRange(from, to, total int, cuts []int) (int, int) {
	first, tail, last := 0, 0, total
	for _, cut := range cuts {
		if cut >= to {
			last = cut
			break
		}
		tail = cut
		if cut <= from {
			first = cut
		}
	}
	start := first + max(0, (from-first-1)/vsrTemporal)*vsrTemporal
	return start, min(last, tail+(1+(to-1-tail)/vsrTemporal)*vsrTemporal+1)
}

func (s *storedVSR) stream(ctx context.Context, ffmpeg, dir string, shape media.MP4Shape, from, to int, sink VideoFrameSink) (err error) {
	cuts, err := vsrCuts(s.cuts, shape.Frames)
	if err != nil {
		return err
	}
	start, end := vsrRange(from, to, shape.Frames, cuts)
	window := shape
	window.Frames = vsrWindow
	dit, err := NewVSRDenoiser(ctx, s.root, window, s.scale)
	if err != nil {
		return err
	}
	var codec VSRCodec
	var up VSRUpscaler
	defer func() { err = errors.Join(err, codec.Close(), up.Close(), dit.Close()) }()
	stride := shape.Width * shape.Height * media.RGBChannels
	rgb := make([]byte, vsrWindow*stride)
	var held []float32
	used := 0
	return streamStoredClip(ctx, ffmpeg, dir, shape, start, end, func(i int, raw []byte) error {
		copy(rgb[used*stride:], raw)
		used++
		next := start + i + 1
		_, cut := slices.BinarySearch(cuts, next)
		final := cut || next == end
		if used < vsrWindow && !final {
			return nil
		}
		// Repeat only the last real frame of this shot. The valid prefix
		// masks padded outputs and the shared endpoint is emitted once.
		for n := used; n < vsrWindow; n++ {
			copy(rgb[n*stride:], raw)
		}
		err := codec.window(ctx, s.root, window, s.scale, rgb, &up, dit, func(j int, frame []float32, h, w int) error {
			if j >= used {
				return nil
			}
			if j == 0 && held != nil {
				for k, v := range held {
					frame[k] = (frame[k] + v) / 2
				}
				held = nil
			}
			if !final && j == vsrWindow-1 {
				held = slices.Clone(frame)
				return nil
			}
			index := next - used + j
			if index < from || index >= to {
				return nil
			}
			return sink(index-from, frame, h, w)
		})
		if final {
			used = 0
			held = nil
		} else {
			copy(rgb, raw)
			used = 1
		}
		return err
	})
}
