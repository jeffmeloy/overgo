// Finite-difference gates for the training-leg backwards added for the
// speech-flow port: central FD against the exact forward each claims to
// differentiate (in-Go FD, no torch fixture — the forwards are already
// golden-gated), each bound derived from its step and roundings (fd_gradient_test.go).
package hostmath

import (
	"math"
	"math/rand"
	"testing"
)

func TestMaskedBidirectionalAttentionBackwardFiniteDifference(t *testing.T) {
	const querySeq, keySeq, heads, kvHeads, headDim = 2, 3, 2, 1, 2
	q := []float32{0.2, -0.1, 0.4, 0.3, -0.2, 0.5, 0.1, -0.4}
	k := []float32{0.3, -0.2, -0.1, 0.4, 0.5, 0.2}
	v := []float32{0.7, -0.3, 0.2, 0.6, -0.4, 0.8}
	dOut := []float32{0.5, -0.2, 0.1, 0.4, -0.3, 0.6, 0.2, -0.5}
	mask := []bool{true, false, true}
	dq, dk, dv := make([]float32, len(q)), make([]float32, len(k)), make([]float32, len(v))
	ScaledMaskedBidirectionalAttentionBackward(dq, dk, dv, q, k, v, dOut, querySeq, keySeq, heads, kvHeads, headDim, 1, mask)
	forward := func() []float32 {
		out := make([]float32, len(q))
		MaskedBidirectionalAttention(out, q, k, v, querySeq, keySeq, heads, kvHeads, headDim, mask)
		return out
	}
	check := attentionGradient(forward, dOut, q, k, v, keySeq, headDim)
	check.require(t, "dq", q, dq)
	check.require(t, "dk", k, dk)
	check.require(t, "dv", v, dv)
}

// layerNormGradient is the check of a layer norm over rows of width d: an output is (x-mean)*r*weight+bias, r the
// reciprocal std. The mean errs by Gamma(d) on mean|x|, the centred value by one more rounding, r relatively by
// Gamma(d+4) (the variance's d squares and sum, the eps add, the root and the reciprocal), so the output errs by
// Gamma(d+6) on (max|x|+mean|x|)*r*max|weight|+max|bias|, its store included, r taken at the smallest row's std. A
// gradient element sums d terms of dy times r, weight and the centred value: twice the path on that magnitude.
func layerNormGradient(forward func() []float32, dy, x, weight, bias []float32, rows, d int, eps float64) projectedGradient {
	smallest := math.Inf(1)
	for row := range rows {
		var mean, squares float64
		for _, value := range x[row*d : (row+1)*d] {
			mean += float64(value) / float64(d)
		}
		for _, value := range x[row*d : (row+1)*d] {
			squares += (float64(value) - mean) * (float64(value) - mean) / float64(d)
		}
		smallest = min(smallest, math.Sqrt(squares+eps))
	}
	magnitude := (absoluteMax(x)+absoluteSum(x)/float64(len(x)))/smallest*absoluteMax(weight) + absoluteMax(bias)
	return projectedGradient{
		forward: forward, dy: dy, step: 1.0 / 8,
		depth: d + 6, scale: magnitude,
		gradDepth: 2 * (d + 6), gradScale: absoluteSum(dy) * magnitude * (1 + 1/smallest),
	}
}

func TestLayerNormBackwardFiniteDifference(t *testing.T) {
	const rows, d, eps = 2, 6, 1e-5
	rng := rand.New(rand.NewSource(11))

	x := e4bRandVec(rng, rows*d, 0, 0.8)
	weight := e4bRandVec(rng, d, 1, 0.1)
	bias := e4bRandVec(rng, d, 0, 0.1)
	dy := e4bRandVec(rng, rows*d, 0, 1)

	forward := func() []float32 {
		out := make([]float32, rows*d)
		LayerNormInto(out, x, weight, bias, rows, d, eps)
		return out
	}

	dx := make([]float32, rows*d)
	dW := make([]float32, d)
	dB := make([]float32, d)
	LayerNormBackward(dx, dW, dB, x, weight, dy, rows, d, eps, false)

	check := layerNormGradient(forward, dy, x, weight, bias, rows, d, eps)
	check.require(t, "dx", x, dx)
	check.require(t, "dW", weight, dW)
	check.require(t, "dB", bias, dB)

	// No-affine variant: LN(x) with nil weight, plus the addDX contract: the gradient lands on the seed, whose
	// subtraction here rounds once more on its magnitude.
	dxPlain := make([]float32, rows*d)
	seed := e4bRandVec(rng, rows*d, 0, 0.5)
	copy(dxPlain, seed)
	LayerNormBackward(dxPlain, nil, nil, x, nil, dy, rows, d, eps, true)
	plain := func() []float32 {
		out := make([]float32, rows*d)
		LayerNormInto(out, x, nil, nil, rows, d, eps)
		return out
	}
	added := make([]float32, len(dxPlain))
	for i := range added {
		added[i] = dxPlain[i] - seed[i]
	}
	unit := []float32{1}
	check = layerNormGradient(plain, dy, x, unit, nil, rows, d, eps)
	check.gradDepth++
	check.gradScale += absoluteMax(seed, dxPlain)
	check.require(t, "no-affine dx", x, added)
}

func TestGELUErfBackwardFiniteDifference(t *testing.T) {
	x := []float32{-3, -1.5, -0.5, 0, 0.25, 0.9, 2, 4}
	dy := []float32{1, -2, 0.5, 3, -1, 0.7, 1.3, -0.4}
	requireUnaryGradient(t, "gelu-erf", x, dy, GELUErf, GELUErfBackward)
}
