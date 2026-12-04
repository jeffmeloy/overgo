// E4B (gemma3n) training-leg VJPs are the backward operators the gemma3n arch needs beyond the eight already-verified hostmath VJPs.
//   - each is neutral (reusable by any arch) and element- or row-local
//   - e4b_backward_fd_test.go holds each to a finite difference of the exact forward it differentiates
package hostmath

import "math"

// GELUTanhBackward: VJP of GELUTanh, dst = dy * GELUTanhPrime(x). dst may alias
// dy (each output depends only on its own input).
func GELUTanhBackward(dst, x, dy []float32) {
	for i := range x {
		dst[i] = float32(float64(dy[i]) * GELUTanhPrime(float64(x[i])))
	}
}

// SoftcapBackward: VJP of the logit soft-cap y = cap*tanh(z/cap) (the gemma
// final-logit and attention-logit cap). Local derivative dy/dz = 1-tanh(z/cap)^2.
// Given the PRE-cap values and the gradient w.r.t. the capped output, scales in
// place into the gradient w.r.t. the pre-cap input. dOut may equal dst.
func SoftcapBackward(dst, dOut, preCap []float32, cap float64) {
	for i := range preCap {
		t := math.Tanh(float64(preCap[i]) / cap)
		dst[i] = float32(float64(dOut[i]) * (1 - t*t))
	}
}
