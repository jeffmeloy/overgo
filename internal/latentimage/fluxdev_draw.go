package latentimage

import (
	"context"
	"errors"
	"image"
	"math"
	"slices"

	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
)

type fluxDevSession struct {
	files         PackedFiles
	profile       Profile
	width, height int
	grid          image.Point
	fluxMoments
	prompt       string
	tokens       []int32
	pooled, text []float32
	denoiser     *fluxDevDenoiser
	decoder      *residentSpatialDecoder
}

func newFluxDevSession(ctx context.Context, files PackedFiles, p Profile, width, height int, pictures []image.Image) (FlowSession, error) {
	if width <= 0 || height <= 0 || width > 4096 || height > 4096 || width%kleinStride != 0 || height%kleinStride != 0 || len(pictures) > 1 || p.FluxDev.Kontext != (len(pictures) == 1) {
		return nil, errors.New("FLUX.1: invalid canvas or reference count")
	}
	s := &fluxDevSession{files: files, profile: p, width: width, height: height}
	if len(pictures) == 1 {
		if pictures[0] == nil || pictures[0].Bounds().Empty() {
			return nil, errors.New("FLUX.1: empty reference")
		}
		s.grid = fluxReferenceGrid(width, height, pictures[0].Bounds().Size())
		moments, err := encodeFluxPictures(ctx, files.VAE, zImageVAE(), pictures, []image.Point{s.grid})
		if err != nil {
			return nil, err
		}
		size := s.grid.Mul(kleinStride)
		if err := s.setMoments(moments, size.X, size.Y); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// Close releases both graphs in the shared resident session.
func (s *fluxDevSession) Close(ctx context.Context) error {
	if s.denoiser == nil {
		return nil
	}
	d := s.denoiser
	s.denoiser, s.decoder = nil, nil
	return d.Close(ctx)
}

func (s *fluxDevSession) condition(ctx context.Context, prompt string) error {
	if s.text != nil && s.prompt == prompt {
		return nil
	}
	defer processmeasure.Stage(ctx, "encode prompt")()
	clip, t5, err := fluxDevTokens(s.files.CLIPMerges, s.files.Tokenizer, prompt)
	if err != nil {
		return err
	}
	pooled, text, err := fluxDevText(ctx, s.files.CLIP, s.files.TextEncoder, clip, t5)
	if err != nil {
		return err
	}
	if len(text) != len(s.text) {
		if err := s.Close(ctx); err != nil {
			return err
		}
	}
	s.prompt, s.tokens, s.pooled, s.text = prompt, slices.Concat(clip, t5), pooled, text
	return nil
}

// Draw uses the Simple scheduler and FLUX flow shift from denoiser.hpp
// at 532d2c15c4. The reference posterior and target noise both start
// at the request seed, on independent planar grids.
func (s *fluxDevSession) Draw(ctx context.Context, r Request) (out FlowDraw, err error) {
	p := s.profile
	if r.Denoise != 0 || r.Width != s.width || r.Height != s.height || r.Steps != p.Sampling.DefaultSteps || r.Seed < 0 {
		return out, errors.New("FLUX.1: request differs from recipe")
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if err := s.condition(ctx, r.Prompt); err != nil {
		return out, err
	}
	if s.denoiser == nil {
		end := processmeasure.Stage(ctx, "load transformer")
		s.denoiser, err = newFluxDevDenoiser(ctx, s.files.Transformer, s.width, s.height, len(s.text)/4096, p.FluxDev.Guidance, s.grid, p.Sage)
		end()
		if err != nil {
			return out, err
		}
	}
	out.Tokens = slices.Clone(s.tokens)
	out.Hidden = slices.Concat(s.text, s.pooled)
	noise := func(values []float32) error {
		return sampling.FillCounterNormalNoise(values, sampling.CounterNoisePlan{Seed: uint64(r.Seed), Grid: len(values), Block: 1, Unroll: 4})
	}
	pack := func(values []float32, w, h int) ([]float32, error) {
		x, _, _, err := media.PackPlanar(values, zImageChannels, h/zImageVAEStride, w/zImageVAEStride, zImagePatch, media.PatchChannelsFirst)
		return x, err
	}
	var ref []float32
	if s.mean != nil {
		sample := make([]float32, len(s.mean))
		if err := noise(sample); err != nil {
			return out, err
		}
		for i, n := range sample {
			sample[i] = (s.mean[i] + s.std[i]*n - zImageVAEShift) * zImageVAEScale
		}
		size := s.grid.Mul(kleinStride)
		ref, err = pack(sample, size.X, size.Y)
		if err != nil {
			return out, err
		}
	}
	out.Noise = make([]float32, zImageChannels*(s.width/zImageVAEStride)*(s.height/zImageVAEStride))
	if err := noise(out.Noise); err != nil {
		return out, err
	}
	out.Latent, err = pack(out.Noise, s.width, s.height)
	if err != nil {
		return out, err
	}
	train := float32(p.Sampling.TrainTimesteps)
	stride := train / float32(r.Steps)
	shift := float32(math.Exp(float64(p.FluxDev.Shift)))
	out.Sigmas = make([]float32, r.Steps+1)
	for i := range r.Steps {
		t := (train - float32(int(float32(i)*stride))) / train
		out.Sigmas[i] = shift / (shift + (1/t - 1))
	}
	err = out.integrate(ctx, func(ctx context.Context, hidden, latent []float32, sigma float32) ([]float32, error) {
		return s.denoiser.velocity(ctx, hidden[:len(s.text)], hidden[len(s.text):], latent, ref, sigma)
	})
	if err != nil {
		return out, err
	}
	planar, err := media.UnpackPlanar(out.Latent, zImageChannels, s.height/kleinStride, s.width/kleinStride, zImagePatch, media.PatchChannelsFirst)
	if err != nil {
		return out, err
	}
	out.PNG, err = decodeFlux1(ctx, s.denoiser.session, &s.decoder, s.files.VAE, s.width, s.height, planar)
	return out, err
}
