package latentimage

import (
	"context"
	"errors"
	"math"
	"slices"
	"sync"

	"overgo/internal/hostmath"
	"overgo/internal/modeldevice"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
)

// FlowDraw retains diagnostic tensors in token order before the next Euler update.
type FlowDraw struct {
	previewWidth, previewHeight             int
	Tokens                                  []int32
	Hidden, Noise, Sigmas, Velocity, Latent []float32
	PNG                                     []byte
}

// Draw generates a still image from an admitted Klein fileset.
func (d *KleinDenoiser) Draw(ctx context.Context, r Request) (FlowDraw, error) {
	return drawFlow(ctx, d, r)
}
func (d *KleinDenoiser) prepareFlow(ctx context.Context, r Request) (out flowStages, err error) {

	p := d.profile
	if r.Denoise != 0 || r.Steps != p.Sampling.DefaultSteps || r.Width != d.width || r.Height != d.height || r.Seed < 0 {
		return out, errors.New("klein: invalid strength, size, steps or seed")
	}
	if err := ctx.Err(); err != nil {
		return out, err
	}
	// The session fixes the files and template. Keep just the last prompt.
	if d.hidden == nil || d.prompt != r.Prompt {
		var load sync.WaitGroup
		var bindErr error
		if d.file != nil {
			// A first draw reads the encoder while the transformer binds beside it, each in one stream; both files are
			// read ahead of them (modeldevice.ReadAhead): 0.2 s of a first picture from dropped files (2026-12-24).
			reading, loaded := context.WithCancel(ctx)
			ahead := modeldevice.ReadAhead(reading, d.files.TextEncoder, d.files.Transformer)
			defer func() { loaded(); err = errors.Join(err, ahead()) }()
			load.Go(func() { bindErr = d.bind(ctx) })
		}
		end := processmeasure.Stage(ctx, "encode prompt")
		tokens, hidden, err := qwen3Conditioning{
			encoder: &d.encoder, decoder: d.decoder,
			parts: []weightedSpan{{p.Prompt.Prefix, unweighted}, {r.Prompt, unweighted}, {p.Prompt.Suffix, unweighted}},
			width: p.Packed.TextHidden, blocks: p.Packed.ResidualAfterBlocks,
			parseSpecial: p.Packed.ParseSpecial, padID: p.Packed.PadID, rows: p.Packed.MinTokens,
		}.encode(ctx, d.files.TextEncoder)
		end()
		load.Wait()
		if err = errors.Join(err, bindErr); err != nil {
			return out, err
		}
		d.prompt, d.tokens, d.hidden = r.Prompt, tokens, hidden
	}
	out.Tokens, out.Hidden = slices.Clone(d.tokens), slices.Clone(d.hidden)
	// The reference draws one Philox subsequence per planar element.
	tokens := (r.Width / kleinStride) * (r.Height / kleinStride)
	out.Noise = make([]float32, tokens*kleinChannels)
	sampling.FillPlanarNormalNoise(out.Noise, uint64(r.Seed))
	out.Latent = hostmath.Transpose2D(out.Noise, kleinChannels, tokens)
	a, b := p.Packed.MuAt10, p.Packed.MuAt200
	n := float32(tokens)
	mu := float32(b[0])*n + float32(b[1])
	if tokens <= p.Packed.MuThreshold {
		slope := (mu - (float32(a[0])*n + float32(a[1]))) / 190
		mu = float32(r.Steps)*slope + (mu - 200*slope)
	}
	shift := float32(math.Exp(float64(mu)))
	out.Sigmas = make([]float32, r.Steps+1)
	for i := range r.Steps {
		t := 1 - float32(i)/float32(r.Steps)
		out.Sigmas[i] = shift / (shift + (1/t - 1))
	}

	out.previewWidth, out.previewHeight = r.Width/zImageVAEStride, r.Height/zImageVAEStride
	out.predict, out.decode, out.resident = d.Velocity, d.decode, d.session
	return out, nil
}

// Integrate walks the packed Euler schedule, keeping the first velocity for diagnostics.
func (out *FlowDraw) Integrate(ctx context.Context, predict func(context.Context, []float32, []float32, float32) ([]float32, error)) error {
	if err := sampling.ValidateFlowSigmas(out.Sigmas); err != nil {
		return err
	}
	steps := len(out.Sigmas) - 1
	sigmas := make([]float64, steps+1)
	deltas := make([]float32, steps)
	for i := range deltas {
		sigmas[i] = float64(out.Sigmas[i])
		deltas[i] = out.Sigmas[i+1] - out.Sigmas[i]
	}
	walk, err := sampling.NewFlowEuler(sigmas, deltas)
	if err != nil {
		return err
	}
	observe := processmeasure.Preview(ctx)
	var sample []float32
	if observe != nil && out.previewWidth > 0 {
		defer observe(0, nil)
		sample = make([]float32, len(out.Latent))
	}
	for i := range steps {
		end := processmeasure.Stage(ctx, "velocity")
		velocity, err := predict(ctx, out.Hidden, out.Latent, out.Sigmas[i])
		end()
		if err != nil {
			return err
		}
		if len(velocity) != len(out.Latent) {
			return errors.New("flow: velocity and latent lengths differ")
		}
		if i == 0 {
			out.Velocity = slices.Clone(velocity)
		}
		// The reference Euler sampler recovers the derivative from its
		// denoised sample, rounding to float32 between operations.
		for j, x := range out.Latent {
			denoised := x - out.Sigmas[i]*velocity[j]
			if sample != nil {
				sample[j] = denoised
			}
			velocity[j] = (x - denoised) / out.Sigmas[i]
		}
		if err := walk.Step(out.Latent, out.Latent, velocity); err != nil {
			return err
		}
		if sample != nil {
			data, err := out.project(sample)
			if err != nil {
				return err
			}
			observe(i+1, data)
		}
		processmeasure.Stepped(ctx, i+1, steps)
	}

	return nil
}
