package testcheck

import (
	"math"
	"testing"
)

// TestCentralDerivativeHoldsItsBoundAndRefusesDriftPastIt holds the central derivative of sin, evaluated in float64,
// to containing cos within its bound, and RequireDerivative
// to passing cos and refusing a value just past the bound; and the float32 move of a loss reading a float32 point to
// passing the exact gradient of a sum of squares, refusing the gradient with a factor lost (the drift a VJP that drops
// a term makes), and restoring the point.
func TestCentralDerivativeHoldsItsBoundAndRefusesDriftPastIt(t *testing.T) {
	t.Parallel()
	const x = 0.7
	estimate := CentralDerivative(Float64Move(math.Sin, x), 1.0/8, MixedRoundingBound(0, 1, 1))
	if actual := math.Abs(estimate.Value - math.Cos(x)); actual > estimate.Bound {
		t.Fatalf("central derivative of sin at %g = %g: error %g exceeds its bound %g", x, estimate.Value, actual, estimate.Bound)
	}
	for _, check := range []struct {
		name     string
		analytic float64
		refused  bool
	}{
		{"cos", math.Cos(x), false},
		{"past the bound", estimate.Value + 2*estimate.Bound, true},
		{"not a number", math.NaN(), true},
	} {
		recorded := &refusal{TB: t}
		RequireDerivative(recorded, "sin'", check.analytic, estimate, 0)
		if recorded.refused != check.refused {
			t.Errorf("%s: refused %v, want %v", check.name, recorded.refused, check.refused)
		}
	}

	point := []float32{0.3, -1.1}
	loss := func() float64 {
		var sum float64
		for _, value := range point {
			sum += float64(value) * float64(value)
		}
		return sum
	}
	rounding := MixedRoundingBound(0, len(point), 2)
	exact := []float32{2 * point[0], 2 * point[1]}
	recorded := &refusal{TB: t}
	RequireGradient(recorded, "squares", loss, point, exact, 1.0/8, rounding, MixedRoundingBound(1, 0, 3))
	if recorded.refused {
		t.Error("the exact gradient of a sum of squares was refused")
	}
	recorded = &refusal{TB: t}
	RequireGradient(recorded, "squares", loss, point, []float32{point[0], point[1]}, 1.0/8, rounding, MixedRoundingBound(1, 0, 3))
	if !recorded.refused {
		t.Error("a gradient missing its factor two passed")
	}
	if point[0] != 0.3 || point[1] != -1.1 {
		t.Errorf("the point moved to %v", point)
	}
}
