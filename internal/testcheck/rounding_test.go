package testcheck

import (
	"math"
	"testing"
)

// TestRoundoffsAreHalfTheGapAboveOne holds each unit roundoff to its format, float32 2^-24 and float64 2^-53, and
// roundingBound at one rounding to covering the half ulp one rounding of 1/3 into float32 can cost.
func TestRoundoffsAreHalfTheGapAboveOne(t *testing.T) {
	t.Parallel()
	for _, format := range []struct {
		name     string
		roundoff float64
		exponent int
	}{{"float32", f32Roundoff(), -24}, {"float64", f64Roundoff(), -53}} {
		if want := math.Ldexp(1, format.exponent); format.roundoff != want {
			t.Errorf("%s roundoff = %g, want %g", format.name, format.roundoff, want)
		}
	}
	third := 1.0 / 3
	if bound, cost := roundingBound(f32Roundoff(), 1, third), math.Abs(float64(float32(third))-third); bound < cost {
		t.Errorf("one float32 rounding of 1/3 bound %g, below the %g it costs", bound, cost)
	}
}

// TestRequireRoundedRefusesDriftJustOverItsBound holds the rounded comparison to passing a float32 one rounding away
// from its float64 want and refusing the float32 next to it, one ulp, two roundings, away; to passing that neighbour
// when the count says two roundings; and to refusing a value that is not a number.
func TestRequireRoundedRefusesDriftJustOverItsBound(t *testing.T) {
	t.Parallel()
	exact := 1.0 / 3
	stored := float32(exact)
	over := math.Nextafter32(stored, 1)
	for _, check := range []struct {
		name    string
		got     float32
		narrow  int
		refused bool
	}{
		{"the rounding of its want, one rounding", stored, 1, false},
		{"its neighbour, one rounding", over, 1, true},
		{"its neighbour, two roundings", over, 2, false},
		{"the next neighbour, two roundings", math.Nextafter32(over, 1), 2, true},
		{"not a number", float32(math.NaN()), 2, true},
	} {
		recorded := &refusal{TB: t}
		RequireRounded(recorded, "x", []float32{check.got}, []float64{exact}, check.narrow, 0, exact)
		if recorded.refused != check.refused {
			t.Errorf("%s: refused %v, want %v", check.name, recorded.refused, check.refused)
		}
	}
}
