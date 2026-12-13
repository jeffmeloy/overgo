package testcheck

import (
	"fmt"
	"math"
	"testing"
)

// Derivative is a derivative of a function estimated from its values, and the bound on how far the estimate lies
// from the exact derivative.
type Derivative struct {
	Value, Bound float64
}

// Move is a function about a point: Move(h) is the function's value with the point moved by h, and the move the point
// actually made (a float32 point moves to the float32 nearest it).
type Move func(h float64) (value, moved float64)

// Float32Move moves the float32 a loss reads, restoring it after each value.
func Float32Move(loss func() float64, at *float32) Move {
	return func(h float64) (float64, float64) {
		original := *at
		defer func() { *at = original }()
		*at = float32(float64(original) + h)
		return loss(), float64(*at) - float64(original)
	}
}

// Float64Move moves the argument of f from x.
func Float64Move(f func(float64) float64, x float64) Move {
	return func(h float64) (float64, float64) {
		moved := x + h
		return f(moved), moved - x
	}
}

// CentralDerivative estimates the derivative at the point of move from central differences at step, step/2 and step/4,
// extrapolated (Richardson) to cancel their h^2 and h^4 truncation terms. Its bound adds three parts, none read from
// the derivative it will be held against:
//   - truncation: the extrapolation over step/2 and step/4 errs by at most its distance from the one over step and
//     step/2 wherever halving the step at least halves the extrapolation's error (its h^4 term divides it by sixteen):
//     |e2| <= |e1|/2 gives |e2| <= |e1| - |e2| <= |e1 - e2|. A fifteenth of the distance, the error's asymptotic
//     estimate, is no bound: sin's central derivative at 0.7 lies past it;
//   - rounding: each value errs by at most rounding (MixedRoundingBound over the function's own roundings and
//     magnitude), so a difference over the span s errs by at most 2*rounding/s, which the extrapolation's weights carry;
//   - centre: a point the format cannot move by exactly h on both sides moves the difference's centre by half the
//     sides' difference, which errs by that times the function's second difference, bounded with its own rounding.
func CentralDerivative(move Move, step, rounding float64) Derivative {
	centre, _ := move(0)
	type difference struct{ value, rounding, centre float64 }
	var differences [3]difference
	for level := range differences {
		h := math.Ldexp(step, -level)
		plus, forward := move(h)
		minus, backward := move(-h)
		span, product := forward-backward, -forward*backward
		curvature := (math.Abs(plus-2*centre+minus) + 4*rounding) / product
		differences[level] = difference{
			value:    (plus - minus) / span,
			rounding: 2 * rounding / span,
			centre:   math.Abs(forward+backward) / 2 * curvature,
		}
	}
	extrapolate := func(coarse, fine difference) difference {
		return difference{(4*fine.value - coarse.value) / 3, (4*fine.rounding + coarse.rounding) / 3, (4*fine.centre + coarse.centre) / 3}
	}
	coarse, fine := extrapolate(differences[0], differences[1]), extrapolate(differences[1], differences[2])
	return Derivative{Value: fine.value, Bound: math.Abs(fine.value-coarse.value) + fine.rounding + fine.centre}
}

// RequireDerivative fails when analytic is not a number or lies farther from the estimated derivative than its bound
// plus analyticRounding, the bound on the analytic value's own rounding error.
func RequireDerivative(t testing.TB, label string, analytic float64, estimate Derivative, analyticRounding float64) {
	t.Helper()
	if difference := math.Abs(analytic - estimate.Value); !(difference <= estimate.Bound+analyticRounding) {
		t.Fatalf("%s: analytic %g, central difference %g: |difference| %g exceeds the bound %g (truncation and rounding %g, the analytic value's rounding %g)",
			label, analytic, estimate.Value, difference, estimate.Bound+analyticRounding, estimate.Bound, analyticRounding)
	}
}

// RequireGradient holds each gradient element to the central derivative of loss in the float32 parameter it belongs
// to (CentralDerivative at step, each loss erring by at most lossRounding), gradientRounding bounding the gradient's own
// rounding error.
func RequireGradient(t testing.TB, label string, loss func() float64, parameters, gradient []float32, step, lossRounding, gradientRounding float64) {
	t.Helper()
	if len(parameters) != len(gradient) {
		t.Fatalf("%s: %d parameters, %d gradients", label, len(parameters), len(gradient))
	}
	for index := range parameters {
		estimate := CentralDerivative(Float32Move(loss, &parameters[index]), step, lossRounding)
		RequireDerivative(t, fmt.Sprintf("%s[%d]", label, index), float64(gradient[index]), estimate, gradientRounding)
	}
}
