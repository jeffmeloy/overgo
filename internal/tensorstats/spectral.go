package tensorstats

import (
	"cmp"
	"math"
	"slices"
	"sort"

	"overgo/internal/checked"
	"overgo/internal/roundoff"
)

// IsMatrix reports the spectral operator's dimensional contract.
func IsMatrix(extents []uint64) bool { return len(extents) == 2 }

// SingularValues returns the min(rows, cols) singular values of a row-major
// rows×cols matrix, descending. They are computed as the square roots of the
// eigenvalues of the smaller Gram matrix (AᵀA or AAᵀ), found by a cyclic Jacobi
// sweep. This is exact but O(k³) in the smaller dimension k, so it suits small
// and moderate matrices; production-scale weights need a randomized method.
// Returns false on invalid dimensions or a data-length mismatch.
func SingularValues(data []float64, rows, cols int) ([]float64, bool) {
	if rows <= 0 || cols <= 0 || len(data) != rows*cols {
		return nil, false
	}
	// Gram over the smaller dimension; its eigenvalues are the squared singular
	// values. AᵀA is cols×cols, AAᵀ is rows×rows — pick the cheaper.
	var k int
	var gram []float64
	if cols <= rows {
		k = cols
		gram = make([]float64, k*k)
		for i := range cols {
			for j := i; j < cols; j++ {
				var s float64
				for r := range rows {
					s += data[r*cols+i] * data[r*cols+j]
				}
				gram[i*k+j], gram[j*k+i] = s, s
			}
		}
	} else {
		k = rows
		gram = make([]float64, k*k)
		for i := range rows {
			for j := i; j < rows; j++ {
				var s float64
				for c := range cols {
					s += data[i*cols+c] * data[j*cols+c]
				}
				gram[i*k+j], gram[j*k+i] = s, s
			}
		}
	}
	eigenvalues := symmetricEigenvalues(gram, k)
	values := make([]float64, k)
	var zero float64
	for i, lambda := range eigenvalues {
		values[i] = math.Sqrt(max(zero, lambda))
	}
	sort.Sort(sort.Reverse(sort.Float64Slice(values)))
	return values, true
}

// EffectiveRankOf is the normalized effective rank of a row-major rows×cols
// matrix: its singular values passed through EffectiveRank. Returns false when
// the matrix is invalid or has no positive singular value.
func EffectiveRankOf(data []float64, rows, cols int) (float64, bool) {
	values, ok := SingularValues(data, rows, cols)
	if !ok {
		var zero float64
		return zero, false
	}
	return EffectiveRank(values)
}

// symmetricEigenvalues returns the eigenvalues of a k×k row-major symmetric
// matrix via a cyclic Jacobi sweep. The matrix is treated as read-only (a copy
// is rotated). Eigenvalues only — the rotations are not accumulated.
func symmetricEigenvalues(symmetric []float64, k int) []float64 {
	if k <= 0 {
		return nil
	}
	s := append([]float64(nil), symmetric...)
	jacobi(s, nil, k)
	eigenvalues := make([]float64, k)
	for i := range k {
		eigenvalues[i] = s[i*k+i]
	}
	return eigenvalues
}

// SymmetricEigen is the eigendecomposition of a k×k row-major symmetric
// matrix by the same cyclic Jacobi sweep: the eigenvalues, descending, and
// the unit eigenvector of each, the vector at an index belonging to the value
// at it. The matrix is read-only. Returns false on a data-length mismatch.
func SymmetricEigen(symmetric []float64, k int) ([]float64, [][]float64, bool) {
	if k <= 0 || len(symmetric) != k*k {
		return nil, nil, false
	}
	s := append([]float64(nil), symmetric...)
	rotations := make([]float64, k*k)
	for i := range k {
		rotations[i*k+i] = 1
	}
	jacobi(s, rotations, k)
	order := make([]int, k)
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(s[b*k+b], s[a*k+a]) })
	values, vectors := make([]float64, k), make([][]float64, k)
	for at, column := range order {
		values[at] = s[column*k+column]
		vectors[at] = make([]float64, k)
		for row := range k {
			vectors[at][row] = rotations[row*k+column]
		}
	}
	return values, vectors, true
}

// jacobi diagonalizes the k×k row-major symmetric s in place by cyclic Jacobi
// rotations; a non-nil rotations, k×k, is multiplied by each rotation on the
// right, so a start at the identity ends holding the eigenvectors as columns.
func jacobi(s, rotations []float64, k int) {
	if k == 1 {
		return
	}
	epsilon := roundoff.F64Epsilon
	for sweep, sweepLimit := 0, k*k; sweep < sweepLimit; sweep++ {
		var off float64
		for p := range k {
			for q := p + 1; q < k; q++ {
				off += s[p*k+q] * s[p*k+q]
			}
		}
		scale := off
		for diagonal := range k {
			scale += s[diagonal*k+diagonal] * s[diagonal*k+diagonal]
		}
		if off <= epsilon*epsilon*scale {
			break
		}
		for p := range k {
			for q := p + 1; q < k; q++ {
				apq := s[p*k+q]
				if apq == 0 {
					continue
				}
				tau := (s[q*k+q] - s[p*k+p]) / (2 * apq)
				t := math.Copysign(1, tau) / (math.Abs(tau) + math.Sqrt(1+tau*tau))
				c := 1 / math.Sqrt(1+t*t)
				sn := t * c
				// Left rotation: rows p, q.
				for j := range k {
					rp, rq := s[p*k+j], s[q*k+j]
					s[p*k+j] = c*rp - sn*rq
					s[q*k+j] = sn*rp + c*rq
				}
				// Right rotation: columns p, q.
				for i := range k {
					cp, cq := s[i*k+p], s[i*k+q]
					s[i*k+p] = c*cp - sn*cq
					s[i*k+q] = sn*cp + c*cq
				}
				for i := range len(rotations) / k {
					rp, rq := rotations[i*k+p], rotations[i*k+q]
					rotations[i*k+p] = c*rp - sn*rq
					rotations[i*k+q] = sn*rp + c*rq
				}
			}
		}
	}
}

// EffectiveRank returns the normalized effective rank in (0, 1]: exp(H)/n, where
// H is the Shannon entropy of the singular-value distribution (pᵢ = σᵢ/Σσ) and n
// is the number of singular values. It measures spectral flatness — the intrinsic
// dimensionality of a matrix relative to its full rank. A value near 1 means the
// spectral energy is spread evenly across all singular directions (full effective
// rank); near 1/n means a single direction dominates (rank-collapsed / highly
// redundant). Unlike the value-population descriptors, this captures matrix
// structure — two tensors with identical value distributions can differ sharply
// in effective rank.
//
// It is a measured functional of the empirical spectrum: no distribution
// assumption and no threshold (it is the spectral analog of the energy entropy
// over element magnitudes). singularValues must be non-negative and finite;
// their count is the full-rank ceiling min(rows, cols). Returns false when no
// positive singular value exists (a zero matrix) or an input is invalid.
func EffectiveRank(singularValues []float64) (float64, bool) {
	n := len(singularValues)
	var zero float64
	if n == 0 {
		return zero, false
	}
	var sum float64
	for _, s := range singularValues {
		if !checked.NonNegativeFinite64(s) {
			return zero, false
		}
		sum += s
	}
	if sum == zero {
		return zero, false
	}
	var entropy float64
	for _, s := range singularValues {
		if s == zero {
			continue // 0·log0 = 0
		}
		p := s / sum
		entropy -= p * math.Log(p)
	}
	return math.Exp(entropy) / float64(n), true
}

// ValidEffectiveRank reports the normalized spectral interval.
func ValidEffectiveRank(value float64) bool {
	return checked.PositiveFinite64(value) && value <= 1
}
