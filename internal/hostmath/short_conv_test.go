package hostmath

import (
	"math/rand"
	"overgo/internal/testcheck"
	"testing"
)

// TestShortConvBackwardFD FD-grad-checks ShortConvBackward against central
// differences of L = sum(dY ⊙ ShortConvForward(x, w, bias)).
func TestShortConvBackwardFD(t *testing.T) {
	const channels, T, k = 3, 6, 4
	rng := rand.New(rand.NewSource(11))
	rs := func(n int) []float32 { return testcheck.NormalVector(rng, n, 0.4) }
	x := rs(channels * T)
	w := rs(channels * k)
	bias := rs(channels)
	dY := rs(channels * T)

	dX, dW, dBias := ShortConvBackward(x, dY, channels, T, w, bias, k)

	forward := func() []float32 { return ShortConvForward(x, channels, T, w, bias, k) }
	// An output is the bias plus k products: k+2 roundings on |bias|+k*max|w|*max|x|. dW and dBias sum T terms of dY
	// times x or one.
	inputs := absoluteMax(x, w, bias)
	conv := projectedGradient{forward: forward, dy: dY, step: 1.0 / 8, depth: k + 2, scale: inputs + float64(k)*inputs*inputs,
		gradDepth: T + 2, gradScale: absoluteSum(dY) * (1 + inputs)}
	check := func(name string, arr, grad []float32) { conv.require(t, name, arr, grad) }
	check("dX", x, dX)
	check("dW", w, dW)
	check("dBias", bias, dBias)
}
