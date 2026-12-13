package hostmath

import (
	"math"
	"math/rand"
	"testing"
)

// TestL2NormBackwardFD FD-grad-checks L2NormBackward against central differences
// of L = sum(dY ⊙ L2NormForward(x)) in the unclamped region (norm > eps).
func TestL2NormBackwardFD(t *testing.T) {
	const rows, width = 4, 5
	const eps = 1e-6
	rng := rand.New(rand.NewSource(13))
	x := make([]float32, rows*width)
	dY := make([]float32, rows*width)
	for i := range x {
		x[i] = float32(rng.NormFloat64()*0.5 + 0.3) // norm well above eps
		dY[i] = float32(rng.NormFloat64())
	}
	dX := L2NormBackward(x, dY, rows, width, eps)
	// An output is x over the row's norm: the width squares and sum, the root and the division, width+4 roundings on
	// at most one (|x| over the norm) plus the norm's own error on the same ratio. A gradient element sums width terms
	// of dY over the norm: twice the path on |dY| over the smallest row norm.
	smallest := math.Inf(1)
	for row := range rows {
		var squares float64
		for _, value := range x[row*width : (row+1)*width] {
			squares += float64(value) * float64(value)
		}
		smallest = min(smallest, math.Sqrt(squares))
	}
	check := projectedGradient{forward: func() []float32 { return L2NormForward(x, rows, width, eps) }, dy: dY, step: 1.0 / 8,
		depth: width + 4, scale: 2, gradDepth: 2 * (width + 4), gradScale: 2 * absoluteSum(dY) / smallest}
	check.require(t, "dX", x, dX)
}
