package testcheck

import (
	"math"
	"testing"
)

// f32Roundoff is float32's unit roundoff: half the gap between one and the next float32, the largest relative error
// one round-to-nearest into float32 makes.
func f32Roundoff() float64 { return float64(math.Nextafter32(1, 2)-1) / 2 }

// f64Roundoff is float64's unit roundoff: half the gap between one and the next float64.
func f64Roundoff() float64 { return (math.Nextafter(1, 2) - 1) / 2 }

// roundingBound is the forward error bound of roundings successive roundings at unit roundoff roundoff on terms whose
// absolute values sum to magnitude: gamma_n = n*u/(1-n*u) times magnitude (Higham, Accuracy and Stability of Numerical
// Algorithms, Lemma 3.1). A length-n dot product errs by at most roundingBound(u, n, sum |x_i*y_i|), a recursive sum
// of n terms by roundingBound(u, n-1, sum |x_i|), and one rounding of x by roundingBound(u, 1, |x|).
func roundingBound(roundoff float64, roundings int, magnitude float64) float64 {
	product := float64(roundings) * roundoff
	return product / (1 - product) * magnitude
}

// MixedRoundingBound bounds a value reached through narrow float32 roundings and wide float64 roundings on terms whose
// absolute values sum to magnitude: each term carries the product of both formats' error factors, so the bound is
// ((1+gamma_narrow(float32))(1+gamma_wide(float64)) - 1) times magnitude. Comparing two computations of one value, the
// counts are both computations' roundings together, a float32 store and an input's rounding into float32 among them.
func MixedRoundingBound(narrow, wide int, magnitude float64) float64 {
	narrowFactor := 1 + roundingBound(f32Roundoff(), narrow, 1)
	wideFactor := 1 + roundingBound(f64Roundoff(), wide, 1)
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
