// Package controlvector handles residual directions for a fixed model width.
package controlvector

import (
	"errors"
	"math"

	"overgo/internal/hostoptimizer"
	"overgo/internal/roundoff"
)

// Basis returns ordered, orthonormal rows after removing the span of protected.
// Each contiguous width values form one direction. Neither input is modified.
func Basis(width int, directions, protected []float32) ([]float32, error) {
	if width <= 0 || len(directions) == 0 || len(directions)%width != 0 || len(protected)%width != 0 ||
		len(directions)/width > width-len(protected)/width {
		return nil, errors.New("directions do not fit the residual width")
	}
	widen := func(in []float32) []float64 {
		out := make([]float64, len(in))
		for i, v := range in {
			out[i] = float64(v)
		}
		return out
	}
	// Leave half of the F32 significand as guard bits before conversion.
	fp64Tolerance := roundoff.F32Epsilon * math.Sqrt(roundoff.F32Epsilon)
	p, d := widen(protected), widen(directions)
	if len(p) > 0 {
		if !independentRows(p, width) || !hostoptimizer.OrthonormalRows(p, width, fp64Tolerance) {
			return nil, errors.New("invalid protected basis")
		}
		for i := 0; i < len(d); i += width {
			row := d[i : i+width]
			before := dot(row, row)
			for j := 0; j < len(p); j += width {
				q := p[j : j+width]
				weight := dot(row, q)
				for k, v := range q {
					row[k] -= weight * v
				}
			}
			// A residual below a float32 rounding unit has no reliable orientation.
			if dot(row, row) <= before*(roundoff.F32Epsilon*roundoff.F32Epsilon) {
				return nil, errors.New("direction lies in the protected span")
			}
		}
	}
	if !independentRows(d, width) || !hostoptimizer.OrthonormalRows(d, width, fp64Tolerance) {
		return nil, errors.New("invalid or ill-conditioned residual directions")
	}
	out := make([]float32, len(d))
	for i, v := range d {
		out[i] = float32(v)
		d[i] = float64(out[i])
	}
	// Check the actual coefficients inference will consume after rounding.
	// Two unit-length operands rounded to F32 contribute at most two units
	// of roundoff, plus the FP64 solve and reduction errors.
	const fp32Tolerance = 2 * roundoff.F32Epsilon
	for i := 0; i < len(d); i += width {
		row := d[i : i+width]
		for j := 0; j <= i; j += width {
			value := dot(row, d[j:j+width])
			if i == j {
				value--
			}
			if !(math.Abs(value) <= fp32Tolerance) {
				return nil, errors.New("rounded directions are not orthonormal")
			}
		}
		for j := 0; j < len(p); j += width {
			if !(math.Abs(dot(row, p[j:j+width])) <= fp32Tolerance) {
				return nil, errors.New("rounded direction overlaps the protected span")
			}
		}
	}
	return out, nil
}

func dot(a, b []float64) float64 {
	var sum float64
	for i, v := range a {
		sum += v * b[i]
	}
	return sum
}

// independentRows checks the original scale before Newton-Schulz amplifies
// small singular values. Each Cholesky pivot of the Gram matrix is the
// remaining squared length after projecting off the preceding rows.
func independentRows(data []float64, width int) bool {
	rows := len(data) / width
	if rows == 1 {
		return true
	}
	lower := make([]float64, rows*rows)
	var largest float64
	for i := range rows {
		v := data[i*width : (i+1)*width]
		lower[i*rows+i] = dot(v, v)
		largest = max(largest, lower[i*rows+i])
	}
	// Reject pivots that would be lost to a single float32 rounding of
	// the largest squared length in the supplied map.
	for i := range rows {
		for j := 0; j <= i; j++ {
			val := lower[i*rows+i]
			if i != j {
				val = dot(data[i*width:(i+1)*width], data[j*width:(j+1)*width])
			}
			val -= dot(lower[i*rows:i*rows+j], lower[j*rows:j*rows+j])
			if i == j {
				if !(val > largest*roundoff.F32Epsilon) {
					return false
				}
				lower[i*rows+j] = math.Sqrt(val)
			} else {
				lower[i*rows+j] = val / lower[j*rows+j]
			}
		}
	}
	return true
}
