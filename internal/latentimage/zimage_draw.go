package latentimage

import (
	"context"
	"errors"
	"image"
	"slices"

	"overgo/internal/graphruntime"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
)

// FlowSession holds one admitted fileset and reuses its graphs across draws.
type FlowSession interface {
	Draw(context.Context, Request) (FlowDraw, error)
	Close(context.Context) error
}

// ZImageInitStrength is Fantasi's denoising strength for a prepared init_image.
const ZImageInitStrength = 0.7

type turboSession struct {
	files         PackedFiles
	profile       Profile
	width, height int
	strength      float64
	fluxMoments
	prompt   string
	tokens   []int32
	hidden   []float32
	denoiser *ZImageDenoiser
}

// NewFlowSession fixes the geometry and encodes any FLUX references or one Turbo init image.
func NewFlowSession(ctx context.Context, files PackedFiles, p Profile, width, height int, pictures ...image.Image) (FlowSession, error) {
	if err := p.validateIdentity(); err != nil {
		return nil, err
	}
	if p.FluxDev != nil {
		return newFluxDevSession(ctx, files, p, width, height, pictures)
	}
	if p.Turbo == nil {
		return NewKleinDenoiser(ctx, files, p, width, height, pictures...)
	}
	if (p.Classes.Scheduler == "Simple") != (files.Tokenizer != "") || files.Tokenizer != "" && len(pictures) != 0 {
		return nil, errors.New("Z-Image: BookStudio requires the mixed encoder and a text-only request")
	}
	if width <= 0 || height <= 0 || width%zImageStride != 0 || height%zImageStride != 0 {
		return nil, errors.New("Z-Image: invalid image size")
	}
	s := &turboSession{files: files, profile: p, width: width, height: height}
	if len(pictures) != 0 {
		if len(pictures) != 1 || pictures[0] == nil {
			return nil, errors.New("Z-Image: expected one init image matching the canvas")
		}
		c, err := BindFlowConditioning(files, FlowInputs{Width: width, Height: height, Still: &p, InitImage: pictures[0]})
		if err != nil {
			return nil, err
		}
		s.strength = c.Strength
		moments, err := c.Encode(ctx)
		if err != nil {
			return nil, err
		}
		if err := s.setMoments(moments, width, height); err != nil {
			return nil, err
		}
	}
	return s, nil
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
func (s *turboSession) Draw(ctx context.Context, r Request) (FlowDraw, error) {
	return drawFlow(ctx, s, r)
}
func (s *turboSession) prepareFlow(ctx context.Context, r Request) (out flowStages, err error) {

	p := s.profile
	if r.Denoise != s.strength || r.Width != s.width || r.Height != s.height || r.Steps != p.Sampling.DefaultSteps || r.Seed < 0 {
		return out, errors.New("Z-Image: request differs from recipe")
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	// A staged draw gives the transformer's memory to decode. Its next
	// draw can reuse the prompt, but needs a new weight placement.
	if s.denoiser != nil && s.denoiser.blocks != nil {
		if err := s.Close(ctx); err != nil {
			return out, err
		}
	}
	var session *graphruntime.ResidentSession
	defer func() {
		if err != nil && session != nil {
			err = errors.Join(err, session.Close(ctx))
		}
	}()
	if s.hidden == nil || s.prompt != r.Prompt {
		// Use one worker and one allocation and transfer ledger for all
		// three stages of a cold draw. A warm resident graph is sealed.
		if s.denoiser == nil {
			session, err = graphruntime.NewResidentSession(0)
			if err != nil {
				return out, err
			}
		}
		c := zImageConditioning(r.Prompt)
		c.session = session
		end := processmeasure.Stage(ctx, "encode prompt")
		var tokens []int32
		var hidden []float32
		if s.files.Tokenizer == "" {
			tokens, hidden, err = c.encode(ctx, s.files.TextEncoder)
		} else {
			tokens, hidden, err = c.zImageMixedEncode(ctx, s.files.TextEncoder, s.files.Tokenizer)
		}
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
		if session == nil {
			session, err = graphruntime.NewResidentSession(0)
			if err != nil {
				return out, err
			}
		}
		end := processmeasure.Stage(ctx, "load transformer")
		s.denoiser, err = NewZImageDenoiser(ctx, session, s.files.Transformer, s.width, s.height, len(s.tokens), p.Sage)
		end()
		if err != nil {
			return out, err
		}
	}
	out.Tokens, out.Hidden = slices.Clone(s.tokens), slices.Clone(s.hidden)
	out.Noise = make([]float32, zImageChannels*(s.width/zImageVAEStride)*(s.height/zImageVAEStride))
	sampling.FillPlanarNormalNoise(out.Noise, uint64(r.Seed))
	s.initialize(&out.FlowDraw)
	out.predict, out.resident = s.denoiser.Velocity, s.denoiser.session
	out.decode = func(ctx context.Context, latent []float32) ([]byte, error) {
		return s.denoiser.decode(ctx, s.files.VAE, s.width, s.height, latent)
	}
	return out, nil
}

func (s *turboSession) initialize(out *FlowDraw) {
	p := s.profile
	steps := p.Sampling.DefaultSteps
	// At 532d2c15c4 DiscreteScheduler includes both training endpoints.
	// SimpleScheduler instead walks back by floor(i * train / steps).
	out.Sigmas = make([]float32, steps+1)
	last := float32(p.Sampling.TrainTimesteps - 1)
	step := last / float32(steps-1)
	for i := range steps {
		offset := step * float32(i)
		if p.Classes.Scheduler == "Simple" {
			offset = float32(i * p.Sampling.TrainTimesteps / steps)
		}
		t := (last - offset + 1) / float32(p.Sampling.TrainTimesteps)
		out.Sigmas[i] = p.Turbo.Shift * t / (1 + (p.Turbo.Shift-1)*t)
	}
	if s.mean == nil {
		out.Latent = slices.Clone(out.Noise)
		return
	}
	// Fantasi generator.h supplies baseStrength for init_image. At 532d2c15c4
	// pipeline/image.cpp keeps t_enc+1 steps and reseeds before sampling, so
	// batch one uses the same planar Philox normals as the VAE posterior.
	tEnc := int(float32(steps) * float32(s.strength))
	out.Sigmas = out.Sigmas[steps-tEnc-1:]
	sigma := out.Sigmas[0]
	out.Latent = make([]float32, len(out.Noise))
	for i, noise := range out.Noise {
		sample := s.mean[i] + s.std[i]*noise
		latent := (sample - zImageVAEShift) * zImageVAEScale
		out.Latent[i] = latent*(1-sigma) + noise*sigma
	}
}
