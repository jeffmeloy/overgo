package checked

import (
	"math"

	"overgo/internal/roundoff"
)

// Gamma is the forward error factor of n successive roundings, each erring by at most unit relative to its result:
// n*unit/(1-n*unit) (Higham, Accuracy and Stability of Numerical Algorithms, Lemma 3.1), infinite where n*unit reaches
// one. A length-n dot product errs by at most Gamma(n, u) times the sum of its terms' absolute values, a recursive sum
// of n terms by Gamma(n-1, u) times theirs.
func Gamma(n int, unit float64) float64 {
	product := float64(n) * unit
	if product >= 1 {
		return math.Inf(1)
	}
	return product / (1 - product)
}

// MixedRoundingBound bounds a value reached through narrow float32 roundings and wide float64 roundings on terms whose
// absolute values sum to magnitude: each term carries the product of both formats' error factors (Gamma), so the
// bound is ((1+Gamma_narrow(float32))(1+Gamma_wide(float64)) - 1) times magnitude. Comparing two computations of one value, the
// counts are both computations' roundings together, a float32 store and an input's rounding into float32 among them.
func MixedRoundingBound(narrow, wide int, magnitude float64) float64 {
	narrowFactor := 1 + Gamma(narrow, roundoff.F32)
	wideFactor := 1 + Gamma(wide, roundoff.F64)
	return (narrowFactor*wideFactor - 1) * magnitude
}
