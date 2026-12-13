// Finite-difference gates for the E4B (gemma3n) training-leg VJPs, each central-
// FD'd against the exact forward it differentiates (requireUnaryGradient,
// fd_gradient_test.go). No torch fixture — the forwards are host-exact.
package hostmath

import (
	"fmt"
	"math"
	"math/rand"
	"overgo/internal/testcheck"
	"testing"
)

func e4bRandVec(rng *rand.Rand, n int, base, s float64) []float32 {
	return testcheck.NormalVectorAbout(rng, n, base, s)
}

func TestGELUTanhBackwardFiniteDifference(t *testing.T) {
	x := []float32{-3, -1.5, -0.5, 0, 0.25, 0.9, 2, 4}
	dy := []float32{1, -2, 0.5, 3, -1, 0.7, 1.3, -0.4}
	requireUnaryGradient(t, "gelu-tanh", x, dy, GELUTanh, GELUTanhBackward)
}

func TestSoftcapBackwardFiniteDifference(t *testing.T) {
	const cap = 30.0
	z := []float32{-90, -40, -10, -1, 0, 2, 15, 55}
	dOut := []float32{0.5, -1, 2, 0.3, -0.7, 1.1, -0.9, 0.6}
	dst := make([]float32, len(z))
	SoftcapBackward(dst, dOut, z, cap)
	fwd := func(v float64) float64 { return cap * math.Tanh(v/cap) }
	for i := range z {
		// The forward and the slope 1-tanh^2 take a few float64 operations on at most |z|+cap times |dOut|; the VJP
		// stores once in float32.
		scale := (math.Abs(float64(z[i])) + cap) * math.Abs(float64(dOut[i]))
		projected := func(value float64) float64 { return fwd(value) * float64(dOut[i]) }
		estimate := testcheck.CentralDerivative(testcheck.Float64Move(projected, float64(z[i])), 1.0/8, testcheck.MixedRoundingBound(0, 8, scale))
		testcheck.RequireDerivative(t, fmt.Sprintf("softcap dz[%d]", i), float64(dst[i]), estimate, testcheck.MixedRoundingBound(1, 8, scale))
	}
}
