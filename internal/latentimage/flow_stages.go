package latentimage

import (
	"context"
	"errors"

	"overgo/internal/graphruntime"
	"overgo/internal/media"
)

// Keep diagnostics and serving on the same Euler walk, with the three
// recipe nodes doing their own work. A session keeps only the weights
// and conditioning between requests, not the previous diagnostic trace.
type flowStages struct {
	FlowDraw
	predict  func(context.Context, []float32, []float32, float32) ([]float32, error)
	decode   func(context.Context, []float32) ([]byte, error)
	resident *graphruntime.ResidentSession
}

type stagedFlow interface {
	FlowSession
	prepareFlow(context.Context, Request) (flowStages, error)
}

func drawFlow(ctx context.Context, s stagedFlow, r Request) (FlowDraw, error) {
	d, err := s.prepareFlow(ctx, r)
	if err == nil {
		err = d.Integrate(ctx, d.predict)
	}
	if err == nil {
		d.PNG, err = d.decode(ctx, d.Latent)
	}
	return d.FlowDraw, err
}

// PackedGuidance is the fixed guidance of the selected packed recipe.
func (p Profile) PackedGuidance() float32 {
	if p.FluxDev != nil {
		return p.FluxDev.Guidance
	}
	return 1
}

// packedRequest admits the generation and edit controls each packed recipe implements.
func packedRequest(p Profile, r Request) (Request, error) {
	if r.Steps == 0 {
		r.Steps = p.Sampling.DefaultSteps
	}
	if r.GuidanceScale != nil && *r.GuidanceScale == p.PackedGuidance() {
		r.GuidanceScale = nil
	}
	allowed := Request{Prompt: r.Prompt, Width: r.Width, Height: r.Height, Seed: r.Seed, Steps: r.Steps}
	if p.Packed != nil {
		allowed.Reference1, allowed.Reference2, allowed.Reference3, allowed.Reference4 = r.Reference1, r.Reference2, r.Reference3, r.Reference4
	} else if p.FluxDev != nil && p.FluxDev.Kontext {
		if r.Reference1 == "" {
			return Request{}, errors.New("latent image: Kontext requires one reference")
		}
		allowed.Reference1 = r.Reference1
	} else if p.Turbo != nil && p.Classes.Scheduler == "DiscreteFlow" && r.Image != "" {
		if r.Denoise == 0 {
			r.Denoise = ZImageInitStrength
		}
		allowed.Image, allowed.Denoise = r.Image, ZImageInitStrength
	}
	if r.Prompt == "" || r.Seed < 0 || r.Steps != p.Sampling.DefaultSteps || r != allowed {
		return Request{}, errors.New("latent image: unsupported packed image request")
	}
	return r, nil
}

func loadPacked(ctx context.Context, dir string, p Profile, r Request) (*Generator, error) {
	r, err := packedRequest(p, r)
	if err != nil {
		return nil, err
	}
	files, held, err := ResolvePackedFiles(dir)
	if err != nil {
		return nil, err
	}
	if p.Sage {
		held, err = held.WithSageAttention()
		if err != nil {
			return nil, err
		}
	}
	if held.ID != p.ID {
		return nil, errors.New("latent image: packed profile differs from installed components")
	}
	pics, err := r.packedPictures(p)
	if err != nil {
		return nil, err
	}
	session, err := NewFlowSession(ctx, files, p, r.Width, r.Height, pics...)
	if err != nil {
		return nil, err
	}
	flow, ok := session.(stagedFlow)
	if !ok {
		return nil, errors.Join(errors.New("latent image: no staged flow for this profile"), session.Close(ctx))
	}
	if turbo, ok := flow.(*turboSession); ok {
		turbo.hostWeights = make(map[string][]byte)
	}
	return &Generator{modelDir: dir, profile: p, request: r, flow: flow}, nil
}

func (g *Generator) preparePacked(ctx context.Context, r Request) (*Generator, error) {
	request, err := packedRequest(g.profile, r)
	if err != nil {
		return nil, err
	}
	if request != g.request || g.prepared {
		return nil, errors.New("latent image: unexpected packed request")
	}
	stages, err := g.flow.prepareFlow(ctx, request)
	if err != nil {
		return nil, err
	}
	g.draw = stages
	g.prepared = true
	return g, nil
}

func (g *Generator) decodePacked(ctx context.Context) (EncodedImage, error) {
	if g.completed {
		return EncodedImage{}, errors.New("latent image: packed request already decoded")
	}
	data, err := g.draw.decode(ctx, g.draw.Latent)
	if err != nil {
		return EncodedImage{}, err
	}
	g.completed = true
	g.draw.FlowDraw = FlowDraw{}
	r := g.request
	return EncodedImage{Data: data, MediaType: media.PNGMediaType, Channels: media.RGBChannels, Width: r.Width, Height: r.Height, Prompt: r.Prompt,
		Preset: media.Preset{Width: r.Width, Height: r.Height, Steps: r.Steps, Guidance: float64(g.profile.PackedGuidance()), Sampler: "euler"}}, nil
}
