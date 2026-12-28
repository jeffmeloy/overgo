package testcheck

import (
	"math"
	"testing"

	"overgo/internal/roundoff"
)

// gamma is the forward error factor of n successive roundings, each erring by at most unit relative to its result:
// n*unit/(1-n*unit) (Higham, Accuracy and Stability of Numerical Algorithms, Lemma 3.1), infinite where n*unit reaches
// one. A length-n dot product errs by at most gamma(n, u) times the sum of its terms' absolute values, a recursive sum
// of n terms by gamma(n-1, u) times theirs.
func gamma(n int, unit float64) float64 {
	product := float64(n) * unit
	if product >= 1 {
		return math.Inf(1)
	}
	return product / (1 - product)
}

// MixedRoundingBound bounds a value reached through narrow float32 roundings and wide float64 roundings on terms whose
// absolute values sum to magnitude: each term carries the product of both formats' error factors (gamma), so the
// bound is ((1+gamma_narrow(float32))(1+gamma_wide(float64)) - 1) times magnitude. Comparing two computations of one value, the
// counts are both computations' roundings together, a float32 store and an input's rounding into float32 among them.
func MixedRoundingBound(narrow, wide int, magnitude float64) float64 {
	narrowFactor := 1 + gamma(narrow, roundoff.F32)
	wideFactor := 1 + gamma(wide, roundoff.F64)
	return (narrowFactor*wideFactor - 1) * magnitude
}

// RequireRounded fails at the first got that is not a number or lies farther from want than MixedRoundingBound(narrow,
// wide, magnitude): the roundings the code's and the test's computations of the same value make between them, on terms
// whose absolute values sum to magnitude.
func RequireRounded[L, R Float](t testing.TB, label string, got []L, want []R, narrow, wide int, magnitude float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d, want %d", label, len(got), len(want))
	}
	bound := MixedRoundingBound(narrow, wide, magnitude)
	for index := range got {
		if difference := MaxAbsDiff(got[index:index+1], want[index:index+1]); difference > bound {
			t.Fatalf("%s[%d] = %g, want %g: |difference| %g exceeds the rounding bound %g (%d float32 and %d float64 roundings on magnitude %g)",
				label, index, got[index], want[index], difference, bound, narrow, wide, magnitude)
		}
	}
}

// RequireF32State checks a resident state against the host at the scratch
// trajectory's F32 bound. A non-finite reference cannot set a usable scale.
func RequireF32State[F Float](t testing.TB, name string, got []float32, want []F) float64 {
	t.Helper()
	delta := MaxAbsDiff(got, want)
	scale := 1.0
	for _, value := range want {
		scale = max(scale, math.Abs(float64(value)))
	}
	bound := math.Sqrt(roundoff.F32Epsilon) * scale
	if math.IsInf(delta, 1) || !(delta <= bound) {
		t.Fatalf("%s max abs diff = %g, want finite and <= %g", name, delta, bound)
	}
	return delta
}
