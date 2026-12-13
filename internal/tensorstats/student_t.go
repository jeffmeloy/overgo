package tensorstats

import "math"

// StudentT is the cumulative probability of Student's t distribution with freedom degrees of freedom, at least one, at
// t: the chance a t-distributed value is at most t. For a whole number of degrees it is a finite sum in θ = atan(t/√ν)
// (Abramowitz and Stegun 26.7.3 and 26.7.4), the chance of a value within t of zero being, for odd ν,
// (2/π)(θ + sin θ (cos θ + 2/3 cos³ θ + ... + (2·4···(ν−3))/(1·3···(ν−2)) cos^(ν−2) θ)), and for even ν,
// sin θ (1 + 1/2 cos² θ + ... + (1·3···(ν−3))/(2·4···(ν−2)) cos^(ν−2) θ). So it takes no continued fraction, no
// iteration cap and no tolerance, and its cost grows with the degrees.
func StudentT(t float64, freedom int) float64 {
	if t < 0 {
		return 1 - StudentT(-t, freedom)
	}
	theta := math.Atan(t / math.Sqrt(float64(freedom)))
	sine, cosine := math.Sincos(theta)
	squared := cosine * cosine
	var series, within float64
	if freedom%2 == 1 {
		for term, step := cosine, 1; step <= (freedom-1)/2; step++ {
			series += term
			term *= float64(2*step) / float64(2*step+1) * squared
		}
		within = (theta + sine*series) * 2 / math.Pi
	} else {
		for term, step := 1.0, 1; step <= freedom/2; step++ {
			series += term
			term *= float64(2*step-1) / float64(2*step) * squared
		}
		within = sine * series
	}
	return half + half*within
}

// StudentTQuantile is the t at which StudentT(t, freedom) reaches p, for p strictly between 0 and 1: zero at the chance
// the distribution reaches at zero, its median, as it is symmetric about zero, the negation of the quantile of 1 − p
// below it, and above it the bracket doubled from one until it holds p, then bisected until its midpoint is one of its
// ends, the precision of a float64.
func StudentTQuantile(p float64, freedom int) float64 {
	switch median := StudentT(0, freedom); {
	case p == median:
		return 0
	case p < median:
		return -StudentTQuantile(1-p, freedom)
	}
	low, high := 0.0, 1.0
	for StudentT(high, freedom) < p {
		low, high = high, 2*high
	}
	for {
		middle := low + half*(high-low)
		if middle == low || middle == high {
			return high
		}
		if StudentT(middle, freedom) < p {
			low = middle
		} else {
			high = middle
		}
	}
}
