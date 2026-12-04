// Finite-difference gates for the E4B (gemma3n) training-leg VJPs, each central-
// FD'd against the exact forward it differentiates (reusing fdTol/fdStep from
// backward_fd_test.go). No torch fixture — the forwards are host-exact.
package hostmath

import (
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
	checkUnaryBackwardFD(t, "gelu-tanh", x, dy, GELUTanh, GELUTanhBackward)
}

func TestSoftcapBackwardFiniteDifference(t *testing.T) {
	const cap = 30.0
	z := []float32{-90, -40, -10, -1, 0, 2, 15, 55}
	dOut := []float32{0.5, -1, 2, 0.3, -0.7, 1.1, -0.9, 0.6}
	dst := make([]float32, len(z))
	SoftcapBackward(dst, dOut, z, cap)
	fwd := func(v float64) float64 { return cap * math.Tanh(v/cap) }
	tol := fdTol(fdStep, 1)
	for i := range z {
		lp := fwd(float64(z[i])+fdStep) * float64(dOut[i])
		lm := fwd(float64(z[i])-fdStep) * float64(dOut[i])
		fd := (lp - lm) / (2 * fdStep)
		if math.Abs(fd-float64(dst[i])) > tol*(1+math.Abs(fd)) {
			t.Fatalf("softcap dz[%d]: fd %.6g vs analytic %.6g", i, fd, dst[i])
		}
	}
}
