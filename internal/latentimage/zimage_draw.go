package latentimage

import (
	"context"
	"errors"
	"image"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/graphruntime"
	"overgo/internal/modeldevice"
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
	encoder       qwen3Encoder
	files         PackedFiles
	profile       Profile
	width, height int
	strength      float64
	fluxMoments
	prompt      string
	tokens      []int32
	hidden      []float32
	denoiser    *ZImageDenoiser
	hostWeights map[string][]byte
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
	s.hostWeights = nil
	return errors.Join(s.encoder.close(), s.releasePlacement(ctx))
}

func (s *turboSession) releasePlacement(ctx context.Context) error {
	if s.denoiser == nil {
		return nil
	}
	d := s.denoiser
	s.denoiser = nil
	s.encoder.program = nil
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
	// A changed caption needs the encoder's full budget. For the same
	// caption restore only the resident layers from the existing host cache.
	if d := s.denoiser; d != nil && d.blocks != nil {
		reuse := d.keep && s.prompt == r.Prompt
		if reuse {
			if err := d.session.ReleaseStageMemory(ctx); err != nil {
				return out, err
			}
			p := d.graph
			err := d.blocks.Resume(ctx, func(i, j int) []byte {
				return s.hostWeights[p.weights[p.first+i*p.stride+j].Name]
			})
			if err != nil && !driver.IsOutOfMemory(err) {
				return out, err
			}
			reuse = err == nil
		}
		if !reuse {
			if err := s.releasePlacement(ctx); err != nil {
				return out, err
			}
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
		// three stages of a cold draw.
		if s.denoiser == nil {
			// A first draw reads the encoder and then the transformer, each in one stream: from dropped files the disk
			// gives that half of what it gives four readers, so both are read ahead of it (modeldevice.ReadAhead),
			// from before the session is set up, which is 0.15 s the disk would wait.
			reading, loaded := context.WithCancel(ctx)
			ahead := modeldevice.ReadAhead(reading, s.files.TextEncoder, s.files.Transformer)
			defer func() { loaded(); err = errors.Join(err, ahead()) }()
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
			c.encoder = &s.encoder
			if s.denoiser != nil {
				c.decoder = s.denoiser.decoder
			}
			tokens, hidden, err = c.encode(ctx, s.files.TextEncoder)
		} else {
			tokens, hidden, err = c.zImageMixedEncode(ctx, s.files.TextEncoder, s.files.Tokenizer)
		}
		end()
		if err != nil {
			return out, err
		}
		s.prompt, s.tokens, s.hidden = r.Prompt, tokens, hidden
	}
	if d := s.denoiser; d != nil && int(d.graph.text.Shape.RowCount()) != len(s.tokens) {
		reused, err := d.resizeCaption(len(s.tokens), p.Sage)
		if err != nil {
			return out, err
		}
		if !reused {
			if err := s.releasePlacement(ctx); err != nil {
				return out, err
			}
		}
	}
	if s.denoiser == nil {
		if session == nil {
			session, err = graphruntime.NewResidentSession(0)
			if err != nil {
				return out, err
			}
		}
		end := processmeasure.Stage(ctx, "load transformer")
		s.denoiser, err = s.newZImageDenoiser(ctx, session)
		end()
		if err != nil {
			return out, err
		}
	}
	out.Tokens, out.Hidden = slices.Clone(s.tokens), slices.Clone(s.hidden)
	out.Noise = make([]float32, zImageChannels*(s.width/zImageVAEStride)*(s.height/zImageVAEStride))
	sampling.FillPlanarNormalNoise(out.Noise, uint64(r.Seed))
	s.initialize(&out.FlowDraw)
	out.previewWidth, out.previewHeight = r.Width/zImageVAEStride, r.Height/zImageVAEStride
	out.predict, out.resident = s.denoiser.Velocity, s.denoiser.session
	out.decode = func(ctx context.Context, latent []float32) ([]byte, error) {
		return s.denoiser.decode(ctx, s.files.VAE, s.width, s.height, latent)
	}
	return out, nil
}

// DiscreteSigmas returns the shifted 532d2c15 flow schedule for Z-Image and H3.
func DiscreteSigmas(steps, train int, shift float32, simple bool) []float32 {
	// At 532d2c15c4 DiscreteScheduler includes both training endpoints.
	// SimpleScheduler instead walks back by floor(i * train / steps).
	if steps <= 0 || train <= 0 {
		return nil
	}
	sigmas := make([]float32, steps+1)
	last := float32(train - 1)
	step := last / float32(max(1, steps-1))
	for i := range steps {
		offset := step * float32(i)
		if simple {
			offset = float32(i * train / steps)
		}
		t := (last - offset + 1) / float32(train)
		sigmas[i] = shift * t / (1 + (shift-1)*t)
	}
	return sigmas
}

func (s *turboSession) initialize(out *FlowDraw) {
	p := s.profile
	steps := p.Sampling.DefaultSteps
	out.Sigmas = DiscreteSigmas(steps, p.Sampling.TrainTimesteps, p.Turbo.Shift, p.Classes.Scheduler == "Simple")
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
