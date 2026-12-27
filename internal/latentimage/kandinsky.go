package latentimage

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/discovery"
	"overgo/internal/graphruntime"
	"overgo/internal/hostmath"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/vitencoder"
)

// ImageSR 2.0 pipeline.py, f8119222. These are indices into the timesteps
// baked into the original x1 model at 0bbbd2f4, shared across all scales.
func imageSRStep(scale, level int) (int, float32, error) {
	rows, ok := map[int][9]int{
		1: {0, 2, 4, 5, 6, 7, 8, 9, 10},
		2: {7, 8, 10, 11, 12, 14, 17, 20, 22},
		4: {13, 15, 16, 18, 19, 21, 23, 24, 25},
	}[scale]
	if !ok || level < 0 || level >= len(rows) {
		return 0, 0, errors.New("image SR requires scale 1, 2 or 4 and creativity 0 to 8")
	}
	steps := [srSteps]float32{.005, .01, .015, .02, .025, .035, .05, .07, .086, .1, .118, .134, .15, .17, .18, .1885, .207, .21, .2255, .244, .27, .278, .3, .312, .346, .38}
	return rows[level], steps[rows[level]], nil
}

type imageSRSession struct {
	*graphruntime.ResidentSession
	graph   *imageSRGraph
	encoder *PictureEncoder
	decoder *residentSpatialDecoder
}

// Keep one graph for successive pictures. Changing its baked timestep
// evicts it before loading another copy of the same weights.
var imageSRDirector = sync.OnceValues(func() (*capabilityruntime.ModelSessionDirector[struct{}, *imageSRSession, struct{}], error) {
	return capabilityruntime.NewComponentSessionDirector[*imageSRSession]("image-sr", fmt.Sprintf("cuda:%d", device.DefaultOrdinal()), 1)
})

// Rebuild the manifest on every request, reusing only file digests whose
// source versions still match. A warm request otherwise hashes 4.4 GB.
var imageSRFiles = sync.OnceValue(discovery.NewMemo)

// KandinskyImageSR applies a deterministic one-step flow to each tile. Only
// the measured transformer, VAE and companion configs may use this recipe.
func KandinskyImageSR(ctx context.Context, root string, source image.Image, scale, level int) (_ []byte, err error) {
	row, t, err := imageSRStep(scale, level)
	if err != nil {
		return nil, err
	}
	planes, err := media.OpaqueStill(ctx, source, scale)
	if err != nil {
		return nil, err
	}
	inv, err := modelartifact.FromHFPathContext(ctx, root, imageSRFiles().Identify)
	if err != nil {
		return nil, fmt.Errorf("image SR: install Kandinsky-ImageSR-2.0-GGUF Q8_0 with its VAE: %w", err)
	}
	if inv.Manifest.ID.String() != "model:sha256:af551e89536d914848cbc4ef8768a8fe5d61e85c80859dcbe536fae831dca53a" {
		return nil, errors.New("image SR requires the verified ImageSR 2.0 x1 Q8_0 release and its original FLUX VAE")
	}
	director, err := imageSRDirector()
	if err != nil {
		return nil, err
	}
	profile, err := artifact.IdentifyBytes(artifact.KindProfile, fmt.Appendf(nil, "overgo/imagesr/row/%d", row))
	if err != nil {
		return nil, err
	}
	component := modelrecipe.ComponentSession{Model: inv.Manifest.ID, Identity: profile, Session: recipe.SessionRequest}
	lease, err := director.LeaseComponent(ctx, component, func(ctx context.Context) (*imageSRSession, error) {
		return openImageSR(ctx, root, row)
	})
	if err != nil {
		return nil, err
	}
	defer func() {
		err = errors.Join(err, lease.Release())
		if err != nil {
			_, releaseErr := capabilityruntime.ReleaseIdleSessions(ctx)
			err = errors.Join(err, releaseErr)
		}
	}()
	return lease.Model().draw(ctx, planes, source.Bounds().Size(), scale, t)
}

func openImageSR(ctx context.Context, root string, row int) (_ *imageSRSession, err error) {
	if _, err := capabilityruntime.ReleaseIdleSessions(ctx); err != nil {
		return nil, err
	}
	graph, err := compileImageSR(row)
	if err != nil {
		return nil, err
	}
	session, err := graphruntime.NewResidentSession(device.DefaultOrdinal())
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, session.Close())
		}
	}()
	if err := graph.bind(ctx, session, filepath.Join(root, "Kandinsky-ImageSR-2.0-x1-Q8_0.gguf")); err != nil {
		return nil, err
	}
	path := filepath.Join(root, "vae", "diffusion_pytorch_model.safetensors")
	encoder, err := loadFluxEncoder(path, zImageVAE())
	if err != nil {
		return nil, err
	}
	enc, err := bindPictureEncoder(ctx, session, encoder, srTile, srTile)
	if err != nil {
		return nil, err
	}
	decoder, err := loadFluxDecoder(path, zImageVAE())
	if err != nil {
		return nil, err
	}
	dec, err := bindSpatialDecoder(ctx, session, decoder, srSide, srSide)
	if err != nil {
		return nil, err
	}
	return &imageSRSession{session, graph, enc, dec}, nil
}

func (s *imageSRSession) draw(ctx context.Context, planes []float32, size image.Point, scale int, t float32) ([]byte, error) {
	graph := s.graph
	return imageSRTiles(ctx, planes, size, scale, func(rgb []float32) ([]float32, error) {
		moments, err := s.encoder.encode(ctx, rgb)
		if err != nil {
			return nil, err
		}
		// Gaussian mode only. ImageSR omits the usual FLUX shift in both directions.
		const area = srSide * srSide
		lq := make([]float32, zImageChannels*area)
		for i := range area {
			for c := range zImageChannels {
				lq[c*area+i] = moments[i*2*zImageChannels+c] * zImageVAEScale
			}
		}
		patches, _, _, err := media.PackPlanar(lq, zImageChannels, srSide, srSide, 2, media.PatchChannelsLast)
		if err != nil {
			return nil, err
		}
		out, err := s.Execute(ctx, graph.program, map[*tensor.Tensor]reference.Value{graph.input: {Shape: graph.input.Shape, Data: patches}})
		if err != nil {
			return nil, err
		}
		// Kandinsky5OutLayer writes all four patch samples of each channel together.
		velocity, err := media.UnpackPlanar(out[graph.prediction].Data, zImageChannels, srGrid, srGrid, 2, media.PatchChannelsFirst)
		if err != nil {
			return nil, err
		}
		for i, v := range velocity {
			lq[i] = (lq[i] - t*v) / zImageVAEScale
		}
		if !checked.AllFinite32(lq) {
			return nil, errors.New("image SR produced a non-finite latent")
		}
		return s.decoder.decodePixels(ctx, hostmath.Transpose2D(lq, zImageChannels, area))
	})
}

// Follow tiling.py at f8119222. The last tile is flush with the edge even
// when that gives it more overlap than the usual quarter. Flatten the
// outer half of the periodic Hann window wherever no neighbor contributes.
func imageSRTiles(ctx context.Context, planes []float32, size image.Point, scale int, infer func([]float32) ([]float32, error)) ([]byte, error) {
	side := srTile / scale
	positions := func(n int) []int {
		var starts []int
		for i := 0; i < n-side; i += side * 3 / 4 {
			starts = append(starts, i)
		}
		return append(starts, max(0, n-side))
	}
	window := func(first, last bool) [srTile]float32 {
		var weights [srTile]float32
		for i := range weights {
			weights[i] = 1
			if !(first && i < srTile/2 || last && i >= srTile/2) {
				weights[i] = float32(.5 - .5*math.Cos(2*math.Pi*float64(i)/srTile))
			}
		}
		return weights
	}
	width, height := size.X*scale, size.Y*scale
	xs, ys := positions(size.X), positions(size.Y)
	sums := make([][media.RGBChannels + 1]float32, width*height)
	tile := make([]float32, media.RGBChannels*side*side)
	for iy, top := range ys {
		wy := window(iy == 0, iy == len(ys)-1)
		for ix, left := range xs {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			wx := window(ix == 0, ix == len(xs)-1)
			for c := range media.RGBChannels {
				for y := range side {
					src := (c*size.Y+min(top+y, size.Y-1))*size.X + left
					line := tile[(c*side+y)*side:][:side]
					n := copy(line, planes[src:src+min(side, size.X-left)])
					for i := n; i < side; i++ {
						line[i] = line[n-1]
					}
				}
			}
			pixels := tile
			if scale != 1 {
				var err error
				pixels, err = vitencoder.InterpolateBicubic(tile, media.RGBChannels, side, side, srTile, srTile)
				if err != nil {
					return nil, err
				}
			}
			for i, v := range pixels {
				pixels[i] = 2*min(max(v, 0), 1) - 1
			}
			result, err := infer(hostmath.Transpose2D(pixels, media.RGBChannels, srTile*srTile))
			if err != nil {
				return nil, err
			}
			for y := range min(srTile, height-top*scale) {
				for x := range min(srTile, width-left*scale) {
					weight := wx[x] * wy[y]
					acc := &sums[(top*scale+y)*width+left*scale+x]
					for c := range media.RGBChannels {
						acc[c] += weight * result[(y*srTile+x)*media.RGBChannels+c]
					}
					acc[media.RGBChannels] += weight
				}
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	rgb := make([]byte, media.RGBChannels*len(sums))
	for i, v := range sums {
		for c := range media.RGBChannels {
			unit := v[c] / v[media.RGBChannels]
			if !checked.Finite32(unit) {
				return nil, errors.New("image SR produced an invalid pixel")
			}
			rgb[i*media.RGBChannels+c] = byte(min(max(unit*255, 0), 255))
		}
	}
	return media.EncodeOwnedRGB8PNG(rgb, height, width)
}
