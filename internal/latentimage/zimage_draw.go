package latentimage

import (
	"context"
	"errors"
	"image"
	"slices"

	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
)

// FlowSession holds one admitted fileset and reuses its graphs across draws.
type FlowSession interface {
	Draw(context.Context, Request) (FlowDraw, error)
	Close(context.Context) error
}

type turboSession struct {
	files         PackedFiles
	profile       Profile
	width, height int
	prompt        string
	tokens        []int32
	hidden        []float32
	denoiser      *ZImageDenoiser
}

// NewFlowSession fixes the device geometry before processing prompts.
func NewFlowSession(ctx context.Context, files PackedFiles, p Profile, width, height int, pictures ...image.Image) (FlowSession, error) {
	if err := p.validateIdentity(); err != nil {
		return nil, err
	}
	if p.Turbo == nil {
		return NewKleinDenoiser(ctx, files, p, width, height, pictures...)
	}
	if len(pictures) != 0 {
		return nil, errors.New("Z-Image: reference images require Klein")
	}
	if width <= 0 || height <= 0 || width%zImageStride != 0 || height%zImageStride != 0 {
		return nil, errors.New("Z-Image: invalid image size")
	}
	return &turboSession{files: files, profile: p, width: width, height: height}, nil
}

// Close releases the resident transformer and decoder.
func (s *turboSession) Close(ctx context.Context) error {
	if s.denoiser == nil {
		return nil
	}
	d := s.denoiser
	s.denoiser = nil
	return d.Close(ctx)
}

// Draw samples one image and reuses conditioning for an unchanged prompt.
func (s *turboSession) Draw(ctx context.Context, r Request) (out FlowDraw, err error) {
	p := s.profile
	if r.Width != s.width || r.Height != s.height || r.Steps != p.Sampling.DefaultSteps || r.Seed < 0 {
		return out, errors.New("Z-Image: request differs from recipe")
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	if s.hidden == nil || s.prompt != r.Prompt {
		end := processmeasure.Stage(ctx, "encode prompt")
		tokens, hidden, err := ZImageEncode(ctx, s.files.TextEncoder, r.Prompt)
		end()
		if err != nil {
			return out, err
		}
		if len(tokens) != len(s.tokens) {
			if err := s.Close(ctx); err != nil {
				return out, err
			}
		}
		s.prompt, s.tokens, s.hidden = r.Prompt, tokens, hidden
	}
	if s.denoiser == nil {
		end := processmeasure.Stage(ctx, "load transformer")
		s.denoiser, err = NewZImageDenoiser(ctx, s.files.Transformer, s.width, s.height, len(s.tokens), p.Sage)
		end()
		if err != nil {
			return out, err
		}
	}
	out.Tokens, out.Hidden = slices.Clone(s.tokens), slices.Clone(s.hidden)
	out.Noise = make([]float32, zImageChannels*(s.width/8)*(s.height/8))
	if err := sampling.FillCounterNormalNoise(out.Noise, sampling.CounterNoisePlan{Seed: uint64(r.Seed), Grid: len(out.Noise), Block: 1, Unroll: 4}); err != nil {
		return out, err
	}
	out.Latent = slices.Clone(out.Noise)
	// DiscreteScheduler and DiscreteFlowDenoiser at 532d2c15c4 include both training endpoints.
	out.Sigmas = make([]float32, r.Steps+1)
	last := float32(p.Sampling.TrainTimesteps - 1)
	step := last / float32(r.Steps-1)
	for i := range r.Steps {
		t := (last - step*float32(i) + 1) / float32(p.Sampling.TrainTimesteps)
		out.Sigmas[i] = p.Turbo.Shift * t / (1 + (p.Turbo.Shift-1)*t)
	}
	if err := out.integrate(ctx, s.denoiser.Velocity); err != nil {
		return out, err
	}
	out.PNG, err = s.denoiser.decode(ctx, s.files.VAE, s.width, s.height, out.Latent)
	return out, err
}
