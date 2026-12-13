package hostmath

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// projection is the float64 sum of out*dy: the scalar the finite-difference checks differentiate a float32 forward
// through. Each product of two float32 values is exact in float64, so the sum's len(dy)-1 additions are its roundings.
func projection(out, dy []float32) float64 {
	var sum float64
	for index, value := range out {
		sum += float64(value) * float64(dy[index])
	}
	return sum
}

// absoluteSum is the sum of |values|.
func absoluteSum(values []float32) float64 {
	var sum float64
	for _, value := range values {
		sum += math.Abs(float64(value))
	}
	return sum
}

// absoluteMax is the largest |value|.
func absoluteMax(values ...[]float32) float64 {
	var largest float64
	for _, slice := range values {
		for _, value := range slice {
			largest = max(largest, math.Abs(float64(value)))
		}
	}
	return largest
}

// projectionRounding bounds the rounding error of projection(forward(), dy) where each output reaches its float32
// value through depth roundings on terms whose absolute values sum to at most scale (its store among them): the
// outputs' errors weigh by |dy|, and the float64 sum adds len(dy) roundings on terms of at most scale*|dy|.
func projectionRounding(dy []float32, depth int, scale float64) float64 {
	return testcheck.MixedRoundingBound(depth, len(dy), scale*absoluteSum(dy))
}

// projectedGradient checks a float32 forward's analytic gradient against central differences of its projection on dy
// (testcheck.RequireGradient at step). Each output reaches its float32 value through depth roundings on terms whose
// absolute values sum to at most scale, so the loss errs by at most projectionRounding(dy, depth, scale); each gradient
// element reaches its float32 value through gradDepth roundings on terms whose absolute values sum to at most gradScale.
type projectedGradient struct {
	forward          func() []float32
	dy               []float32
	step             float64
	depth, gradDepth int
	scale, gradScale float64
}

// require holds each gradient element to the central derivative of the projection in the matching value.
func (check projectedGradient) require(t *testing.T, label string, values, gradients []float32) {
	t.Helper()
	loss := func() float64 { return projection(check.forward(), check.dy) }
	if len(values) != len(gradients) {
		t.Fatalf("%s: %d values, %d gradients", label, len(values), len(gradients))
	}
	rounding, gradientRounding := projectionRounding(check.dy, check.depth, check.scale), testcheck.MixedRoundingBound(check.gradDepth, 0, check.gradScale)
	var widest, farthest float64
	for index := range values {
		estimate := testcheck.CentralDerivative(testcheck.Float32Move(loss, &values[index]), check.step, rounding)
		testcheck.RequireDerivative(t, fmt.Sprintf("%s[%d]", label, index), float64(gradients[index]), estimate, gradientRounding)
		widest, farthest = max(widest, estimate.Bound+gradientRounding), max(farthest, math.Abs(float64(gradients[index])-estimate.Value))
	}
	t.Logf("%s: widest bound %.3e, farthest gradient %.3e from its central difference", label, widest, farthest)
}

// attentionGradient is the check of a softmax attention's gradient. A score sums headDim products and is scaled (at
// most one): it errs by Gamma(headDim+1) on at most S, the largest absolute sum of a query head's row times max|k|. A softmax weight then errs relatively by
// twice the largest score error plus its exponent, the keys-term sum and the division, and an output, a keys-term sum
// of weights times values, by Gamma(keys) more on max|v|: at most Gamma(headDim+keys+3) on 2*max|v|*(1+S), its store
// included. A gradient element walks the softmax back: twice the path, on dOut times that magnitude and max|q|, max|k|.
func attentionGradient(forward func() []float32, dOut, q, k, v []float32, keys, headDim int) projectedGradient {
	var row float64
	for start := 0; start < len(q); start += headDim {
		row = max(row, absoluteSum(q[start:start+headDim]))
	}
	score := row * absoluteMax(k)
	path, magnitude := headDim+keys+3, 2*absoluteMax(v)*(1+score)
	return projectedGradient{
		forward: forward, dy: dOut, step: 1.0 / 4,
		depth: path, scale: magnitude,
		gradDepth: 2 * path, gradScale: absoluteSum(dOut) * magnitude * (1 + absoluteMax(q, k)),
	}
}

// requireUnaryGradient holds a float64 activation's float32 VJP to central differences of forward(x)*dy at each point,
// and the VJP to giving the same values with its destination aliasing dy. The forward and the VJP's local slope each
// take at most a dozen float64 operations on terms of at most (1+|x|)*|dy| (the slope's terms are at most one plus |x|
// times the density, below one); the VJP stores its value once in float32.
func requireUnaryGradient(t *testing.T, name string, x, dy []float32, forward func(float64) float64, backward func(dst, x, dy []float32)) {
	t.Helper()
	dx := make([]float32, len(x))
	backward(dx, x, dy)
	for i := range x {
		scale := (1 + math.Abs(float64(x[i]))) * math.Abs(float64(dy[i]))
		projected := func(value float64) float64 { return forward(value) * float64(dy[i]) }
		estimate := testcheck.CentralDerivative(testcheck.Float64Move(projected, float64(x[i])), 1.0/8, testcheck.MixedRoundingBound(0, 12, scale))
		testcheck.RequireDerivative(t, fmt.Sprintf("%s dx[%d]", name, i), float64(dx[i]), estimate, testcheck.MixedRoundingBound(1, 12, scale))
	}
	aliased := append([]float32(nil), dy...)
	backward(aliased, x, aliased)
	if !slices.Equal(aliased, dx) {
		t.Fatalf("aliased %s backward = %v, want %v", name, aliased, dx)
	}
}
