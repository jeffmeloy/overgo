package latentvideo

import (
	"context"
	"errors"
	"math"

	"overgo/internal/corepool"
	"overgo/internal/sampling"
	"overgo/internal/tensor/dtype"
)

// Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF at 5932d053, scheduler_config.json
// and transformer/config.json. Each output token predicts a grid of ten
// velocities, one per point on the current segment, with channels last.
const (
	vsrChannels    = 64
	vsrGrid        = 10
	vsrEvaluations = 2
	vsrTrainSteps  = 1000
	vsrShift       = 5
	vsrLastScale   = 0.5
	vsrSubsteps    = 128
	vsrEpsilon     = 1e-6
)

// vsrFlow is the grid variant of Diffusers 0.42.0 PiflowScheduler. The
// network runs only at the two knots. The intervening Euler updates share
// interpolation weights across all pixels and channels in a tile.
type vsrFlow struct {
	sigmas   [vsrEvaluations + 1]float64
	segments [vsrEvaluations][]vsrUpdate
	step     int
}

type vsrUpdate struct {
	left               int
	a, b, sigma, delta float32
}

func vsrSigma(t float32) float32 {
	return vsrShift * t / (1 + (vsrShift-1)*t)
}

func vsrTime(sigma float32) float32 {
	return sigma / (vsrShift + (1-vsrShift)*sigma)
}

func newVSRFlow() *vsrFlow {
	p := new(vsrFlow)
	var raw [vsrEvaluations + 1]float32
	for i := range vsrEvaluations {
		raw[i] = 1 - float32(i)*float32(1/(vsrEvaluations-1+vsrLastScale))
		p.sigmas[i] = float64(vsrSigma(raw[i]))
	}
	// The advertised sigma table ends at zero. The last rollout actually
	// targets epsilon. Unwarp the starting sigma again as DXPolicy does.
	raw[vsrEvaluations] = vsrEpsilon
	for i := range vsrEvaluations {
		t, sigma := raw[i], float32(p.sigmas[i])
		span := t - raw[i+1]
		start := vsrTime(sigma)
		end := max(0, start-span)
		steps := max(1, int(math.RoundToEven(float64(span*vsrSubsteps))))
		dt := span / float32(steps)
		p.segments[i] = make([]vsrUpdate, steps)
		for j := range steps {
			position := min(1, max(0, (vsrTime(sigma)-end)/max(vsrEpsilon, start-end))) * (vsrGrid - 1)
			left := min(int(position), vsrGrid-2)
			t = max(0, t-dt)
			next := vsrSigma(t)
			p.segments[i][j] = vsrUpdate{left, float32(left+1) - position, position - float32(left), max(sigma, vsrEpsilon), next - sigma}
			sigma = next
		}
	}
	return p
}

func (p *vsrFlow) Sigmas() []float64 { return p.sigmas[:] }

// WalkVSR refines one noisy channels-last tile in place. Predict receives
// the shifted model time at each of the two distilled evaluations.
func WalkVSR(ctx context.Context, sample []float32, predict func(float32, []float32) ([]float32, error)) ([]float32, error) {
	p := newVSRFlow()
	return sampling.Walk(ctx, p, sample, func(step int, x []float32) ([]float32, error) {
		return predict(float32(p.sigmas[step])*vsrTrainSteps, x)
	})
}

// Step implements sampling.FlowSampler. Keep the rollout in float32 between
// network calls. Reuse a single token's endpoints per worker instead of
// materializing ten full clean latents for every substep.
func (p *vsrFlow) Step(dst, sample, velocity []float32) error {
	if p.step >= len(p.segments) {
		return errors.New("video SR has already used both network predictions")
	}
	if len(sample) == 0 || len(sample)%vsrChannels != 0 || len(dst) != len(sample) || len(velocity) != vsrGrid*len(sample) {
		return errors.New("video SR expects ten predicted velocities per complete latent token")
	}
	sigma, updates := float32(p.sigmas[p.step]), p.segments[p.step]
	tokens := len(sample) / vsrChannels
	corepool.Cores.Split(tokens, min(tokens, corepool.Cores.Size()), func(begin, end int) {
		var clean [vsrGrid][vsrChannels]float32
		for token := begin; token < end; token++ {
			base := token * vsrChannels
			x := dst[base : base+vsrChannels]
			copy(x, sample[base:base+vsrChannels])
			for k := range vsrGrid {
				offset := (token*vsrGrid + k) * vsrChannels
				for c, value := range x {
					clean[k][c] = value - float32(sigma*velocity[offset+c])
				}
			}
			for _, u := range updates {
				lo, hi := &clean[u.left], &clean[u.left+1]
				for c, value := range x {
					goal := float32(u.a*lo[c]) + float32(u.b*hi[c])
					speed := (value - goal) / u.sigma
					x[c] = value + float32(u.delta*speed)
				}
			}
			dtype.RoundBF16Slice(x)
		}
	})
	p.step++
	return nil
}
