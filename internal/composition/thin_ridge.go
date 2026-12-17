package composition

import (
	"errors"
	"slices"

	"overgo/internal/checked"
)

// ThinRidge retains the factors UᵀX and UᵀY of the centered fit rows, where
// the columns of U are the supported eigenvectors of XXᵀ. A new penalty
// changes only the diagonal between those factors.
type ThinRidge struct {
	SourceCenter []float64   `json:"source_center"`
	TargetCenter []float64   `json:"target_center"`
	Values       []float64   `json:"eigenvalues"`
	Left         [][]float64 `json:"source_factors"`
	Right        [][]float64 `json:"target_factors"`
	Mean         float64     `json:"mean_eigenvalue"`
}

// centerRows returns a separate centered copy, the mean and the largest raw column energy.
func centerRows(rows [][]float64) ([][]float64, []float64, float64, error) {
	mean := make([]float64, len(rows[0]))
	energy := make([]float64, len(mean))
	for _, row := range rows {
		if len(row) != len(mean) || len(row) == 0 {
			return nil, nil, 0, errors.New("composition: empty or ragged conditioning")
		}
		for j, x := range row {
			mean[j] += x
			energy[j] += x * x
			if !checked.Finite64(energy[j]) {
				return nil, nil, 0, errors.New("composition: nonfinite conditioning energy")
			}
		}
	}
	for j := range mean {
		mean[j] /= float64(len(rows))
	}
	return centered(rows, mean), mean, slices.Max(energy), nil
}

// FitThinRidge solves the same centered objective as AffineMoments.Fit
// using an n by n Gram when n fit positions are fewer than source channels.
func FitThinRidge(source, target [][]float64) (ThinRidge, error) {
	var f ThinRidge
	if len(source) == 0 || len(source) != len(target) {
		return f, errors.New("composition: ridge requires paired rows")
	}
	x, mx, scale, err := centerRows(source)
	if err != nil {
		return f, err
	}
	y, my, _, err := centerRows(target)
	if err != nil {
		return f, err
	}
	n := len(x)
	gram := make([][]float64, n)
	var trace, energy float64
	for i, row := range x {
		gram[i] = make([]float64, n)
		for j := 0; j <= i; j++ {
			v := dot(row, x[j])
			gram[i][j], gram[j][i] = v, v
		}
		trace += gram[i][i]
		energy += dot(y[i], y[i])
	}
	if !checked.PositiveFinite64(energy) || !checked.PositiveFinite64(trace) {
		return f, errors.New("composition: no finite centered conditioning energy")
	}
	// Keep the primal solver's rounding floor, including its source width.
	values, vectors, err := spanAbove(gram, roundingFloor(scale, len(mx)))
	if err != nil {
		return f, err
	}
	f.SourceCenter, f.TargetCenter, f.Mean = mx, my, trace/float64(len(mx))
	f.Values = values
	project := func(rows [][]float64, u []float64) []float64 {
		out := make([]float64, len(rows[0]))
		for i, w := range u {
			for j, v := range rows[i] {
				out[j] += w * v
			}
		}
		return out
	}
	for _, vector := range vectors {
		f.Left = append(f.Left, project(x, vector))
		f.Right = append(f.Right, project(y, vector))
	}
	return f, nil
}

// Predict applies the centered ridge map at the absolute penalty ridge.
func (f ThinRidge) Predict(row []float64, ridge float64) ([]float64, error) {
	if len(row) != len(f.SourceCenter) || len(f.Values) == 0 || len(f.Values) != len(f.Left) || len(f.Values) != len(f.Right) || !checked.NonNegativeFinite64(ridge) {
		return nil, errors.New("composition: invalid ridge request")
	}
	result := slices.Clone(f.TargetCenter)
	for i, value := range f.Values {
		if !checked.PositiveFinite64(value) || len(f.Left[i]) != len(row) || len(f.Right[i]) != len(result) {
			return nil, errors.New("composition: invalid ridge factors")
		}
		var weight float64
		for j, x := range row {
			weight += (x - f.SourceCenter[j]) * f.Left[i][j]
		}
		weight /= value + ridge
		for j, y := range f.Right[i] {
			result[j] += weight * y
		}
	}
	for _, x := range result {
		if !checked.Finite64(x) {
			return nil, errors.New("composition: nonfinite ridge prediction")
		}
	}
	return result, nil
}
