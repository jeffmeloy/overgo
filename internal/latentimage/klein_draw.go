package latentimage

import (
	"context"
	"errors"
	"math"
	"slices"

	"overgo/internal/hostmath"
	"overgo/internal/sampling"
)

// KleinDraw retains diagnostic tensors in token order before the next Euler update.
type KleinDraw struct {
	Tokens                                  []int32
	Hidden, Noise, Sigmas, Velocity, Latent []float32
	PNG                                     []byte
}

// DrawKlein generates a still image from an admitted Klein fileset.
func (d *KleinDenoiser) DrawKlein(ctx context.Context, files PackedFiles, p Profile, r Request) (out KleinDraw, err error) {
	if p.Packed == nil || r.Steps != p.Sampling.DefaultSteps || r.Width <= 0 || r.Height <= 0 || r.Width%kleinStride != 0 || r.Height%kleinStride != 0 || r.Seed < 0 {
		return out, errors.New("klein: invalid profile, size, steps or seed")
	}
	out.Tokens, out.Hidden, err = kleinEncode(ctx, files.TextEncoder, r.Prompt, p)
	if err != nil {
		return out, err
	}
	// The reference draws one Philox subsequence per planar element.
	tokens := (r.Width / kleinStride) * (r.Height / kleinStride)
	out.Noise = make([]float32, tokens*kleinChannels)
	if err = sampling.FillCounterNormalNoise(out.Noise, sampling.CounterNoisePlan{Seed: uint64(r.Seed), Grid: len(out.Noise), Block: 1, Unroll: 4}); err != nil {
		return out, err
	}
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
	sigmas := make([]float64, r.Steps+1)
	deltas := make([]float32, r.Steps)
	for i := range r.Steps {
		t := 1 - float32(i)/float32(r.Steps)
		out.Sigmas[i] = shift / (shift + (1/t - 1))
		sigmas[i] = float64(out.Sigmas[i])
	}
	for i := range deltas {
		deltas[i] = out.Sigmas[i+1] - out.Sigmas[i]
	}
	walk, err := sampling.NewFlowEuler(sigmas, deltas)
	if err != nil {
		return out, err
	}
	for i := range r.Steps {
		velocity, err := d.Velocity(ctx, out.Hidden, out.Latent, out.Sigmas[i])
		if err != nil {
			return out, err
		}
		if i == 0 {
			out.Velocity = slices.Clone(velocity)
		}
		// The reference Euler sampler recovers the derivative from its
		// denoised sample, rounding to float32 between operations.
		for j, x := range out.Latent {
			denoised := x - out.Sigmas[i]*velocity[j]
			velocity[j] = (x - denoised) / out.Sigmas[i]
		}
		if err := walk.Step(out.Latent, out.Latent, velocity); err != nil {
			return out, err
		}
	}
	out.PNG, err = KleinDecode(ctx, files.VAE, r.Width, r.Height, out.Latent)
	return out, err
}
