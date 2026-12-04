package hostmath

import (
	"math"
)

// Sinkhorn-Knopp projection onto the Birkhoff polytope (doubly stochastic
// matrices). Alternating row/column normalisation of a positive matrix
// converges to the unique doubly stochastic matrix in its diagonal-equivalence
// class (Sinkhorn & Knopp 1967), which bounds the spectral norm at 1 -- the
// property that makes it usable as a residual mixing matrix in a deep stack
// without the norm compounding across layers.
//
// Neutral home on purpose: this is a matrix operation, not a model component.
// The first consumer generates the logits from a hyper-connection layer, but
// nothing here knows that. Ported from adaptive's verified go/matrix/sinkhorn.

// SinkhornEpsilon guards the row/column sums against division by zero. It is
// the additive floor in the denominator, not a convergence tolerance: the
// iteration count is fixed by the caller, so this only has to keep an all-zero
// row from producing NaN rather than a finite (if uninformative) result.
const SinkhornEpsilon = 1e-8

// SinkhornFromLogitsInPlace projects logits in caller-owned storage.
func SinkhornFromLogitsInPlace(m []float32, count, n, iters int) {
	stride := n * n
	rowSum := make([]float64, n)
	colSum := make([]float64, n)
	for b := range count {
		mat := m[b*stride : (b+1)*stride]

		// exp with a per-matrix max subtraction; see the numerical note above.
		maxLogit := float64(mat[0])
		for _, v := range mat[1:] {
			if f := float64(v); f > maxLogit {
				maxLogit = f
			}
		}
		for i, v := range mat {
			mat[i] = float32(math.Exp(float64(v) - maxLogit))
		}

		for range iters {
			for i := range n {
				rowSum[i] = 0
			}
			for i := range n {
				base := i * n
				for j := range n {
					rowSum[i] += float64(mat[base+j])
				}
			}
			for i := range n {
				inv := 1.0 / (rowSum[i] + SinkhornEpsilon)
				base := i * n
				for j := range n {
					mat[base+j] = float32(float64(mat[base+j]) * inv)
				}
			}

			for j := range n {
				colSum[j] = 0
			}
			for i := range n {
				base := i * n
				for j := range n {
					colSum[j] += float64(mat[base+j])
				}
			}
			for j := range n {
				inv := 1.0 / (colSum[j] + SinkhornEpsilon)
				for i := range n {
					mat[i*n+j] = float32(float64(mat[i*n+j]) * inv)
				}
			}
		}
	}
}
