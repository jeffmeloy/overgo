package composition

import (
	"errors"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/tensorstats"
)

// ThinMap applies a centered map as leftᵀ diag(1/divisors) right.
// Ridge uses UᵀX and UᵀY for the supported eigenvectors U of XXᵀ.
type ThinMap struct {
	SourceCenter []float64   `json:"source_center"`
	TargetCenter []float64   `json:"target_center"`
	Values       []float64   `json:"divisors"`
	Left         [][]float64 `json:"source_factors"`
	Right        [][]float64 `json:"target_factors"`
	Mean         float64     `json:"mean_eigenvalue,omitempty"`
	Scale        float64     `json:"procrustes_scale,omitempty"`
}

// centerRows returns a separate centered copy, the mean and the largest raw column energy.
func centerRows(rows [][]float64, weights []float64) ([][]float64, []float64, float64, error) {
	mean := make([]float64, len(rows[0]))
	energy := make([]float64, len(mean))
	var total float64
	for i, row := range rows {
		if len(row) != len(mean) || len(row) == 0 {
			return nil, nil, 0, errors.New("composition: empty or ragged conditioning")
		}
		w := 1.0
		if weights != nil {
			w = weights[i]
			if !checked.NonNegativeFinite64(w) {
				return nil, nil, 0, errors.New("composition: invalid row weight")
			}
		}
		total += w
		for j, x := range row {
			mean[j] += w * x
			energy[j] += w * x * x
			if !checked.Finite64(energy[j]) {
				return nil, nil, 0, errors.New("composition: nonfinite conditioning energy")
			}
		}
	}
	if !checked.PositiveFinite64(total) {
		return nil, nil, 0, errors.New("composition: invalid total weight")
	}
	for j := range mean {
		mean[j] /= total
	}
	out := centered(rows, mean)
	for i, w := range weights {
		root := math.Sqrt(w)
		for j := range out[i] {
			out[i][j] *= root
		}
	}
	return out, mean, slices.Max(energy), nil
}

// FitThinRidge solves the same centered objective as AffineMoments.Fit
// using an n by n Gram when n fit positions are fewer than source channels.
func FitThinRidge(source, target [][]float64, weights []float64) (ThinMap, error) {
	var f ThinMap
	if len(source) == 0 || len(source) != len(target) || weights != nil && len(source) != len(weights) {
		return f, errors.New("composition: ridge requires paired rows")
	}
	x, mx, scale, err := centerRows(source, weights)
	if err != nil {
		return f, err
	}
	y, my, _, err := centerRows(target, weights)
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
	for _, vector := range vectors {
		f.Left = append(f.Left, projectRows(x, vector))
		f.Right = append(f.Right, projectRows(y, vector))
	}
	return f, nil
}

func projectRows(rows [][]float64, u []float64) []float64 {
	out := make([]float64, len(rows[0]))
	for i, w := range u {
		for j, v := range rows[i] {
			out[j] += w * v
		}
	}
	return out
}

// Predict applies the factors with an absolute ridge penalty, zero for fixed maps.
func (f ThinMap) Predict(row []float64, ridge float64) ([]float64, error) {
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

// Procrustes fits the least-squares scale of ComfyUI-PlatoKeys 0749065b
// fit_procrustes in the supported span. With D = diag(sqrt(Values)),
// V = LeftᵀD⁻¹ and C = D Right, the cross product is VC. A unit
// eigenvector a of CCᵀ gives a singular pair Va and Cᵀa/σ.
// This needs a rank-square Gram, independent of either hidden width.
func (f ThinMap) Procrustes() (ThinMap, error) {
	n := len(f.Values)
	if n == 0 || len(f.Right) != n || len(f.Left) != n {
		return ThinMap{}, errors.New("composition: missing cross product")
	}
	d := make([]float64, n)
	gram := make([][]float64, n)
	for i, v := range f.Values {
		d[i] = math.Sqrt(v)
		gram[i] = make([]float64, n)
		for j := 0; j <= i; j++ {
			entry := d[i] * d[j] * dot(f.Right[i], f.Right[j])
			if !checked.Finite64(entry) {
				return ThinMap{}, errors.New("composition: nonfinite cross product")
			}
			gram[i][j], gram[j][i] = entry, entry
		}
	}
	values, directions, err := eigen(gram)
	if err != nil {
		return ThinMap{}, err
	}
	out := ThinMap{SourceCenter: f.SourceCenter, TargetCenter: f.TargetCenter}
	var trace, projected float64
	for i, a := range directions {
		if values[i] <= roundingFloor(values[0], len(f.SourceCenter)) {
			break
		}
		left, right := make([]float64, n), make([]float64, n)
		for j, v := range a {
			left[j], right[j] = v/d[j], v*d[j]
			projected += v * v * f.Values[j]
		}
		sigma := math.Sqrt(values[i])
		trace += sigma
		out.Values = append(out.Values, sigma)
		out.Left = append(out.Left, projectRows(f.Left, left))
		out.Right = append(out.Right, projectRows(f.Right, right))
	}
	out.Scale = trace / projected
	if !checked.PositiveFinite64(out.Scale) {
		return ThinMap{}, errors.New("composition: unsupported Procrustes scale")
	}
	for i := range out.Values {
		out.Values[i] /= out.Scale
	}
	return out, nil
}

// RobustRidge makes one Huber reweighting. Both clipping points come
// from typical fit rows (median residual norm and median centered source
// energy). Use the reference's no-validation ridge alpha, 0.01, to
// estimate residuals without interpolation or development feedback.
func (f ThinMap) RobustRidge(source, target [][]float64) (ThinMap, error) {
	if len(source) == 0 || len(source) != len(target) {
		return ThinMap{}, errors.New("composition: missing robust pairs")
	}
	norms, energies := make([]float64, len(source)), make([]float64, len(source))
	for i, x := range source {
		pred, err := f.Predict(x, 0.01*f.Mean)
		if err != nil || len(pred) != len(target[i]) {
			return ThinMap{}, errors.Join(err, errors.New("composition: invalid robust pair"))
		}
		for j, y := range pred {
			diff := target[i][j] - y
			norms[i] += diff * diff
		}
		norms[i] = math.Sqrt(norms[i])
		for j, v := range x {
			diff := v - f.SourceCenter[j]
			energies[i] += diff * diff
		}
	}
	cutoff, cap := tensorstats.Median(norms), tensorstats.Median(energies)
	weights := make([]float64, len(source))
	for i, norm := range norms {
		weights[i] = 1
		if norm > cutoff {
			weights[i] = cutoff / norm
		}
		if weights[i]*energies[i] > cap {
			weights[i] = cap / energies[i]
		}
	}
	return FitThinRidge(source, target, weights)
}

// ValueErrors measures squared distance to native after projecting a
// prediction onto each prefix of the fit's source principal directions.
// Rank zero is the fit mean. Passing native twice isolates representation
// loss. Accumulate the residual directly to retain small off-span errors.
func (f ThinMap) ValueErrors(native, prediction []float64) ([]float64, error) {
	width := len(f.SourceCenter)
	if width == 0 || len(native) != width || len(prediction) != width || len(f.Left) == 0 || len(f.Left) != len(f.Values) {
		return nil, errors.New("composition: incomplete value basis or pair")
	}
	rows := centered([][]float64{native, prediction}, f.SourceCenter)
	residual, input := rows[0], rows[1]
	squared := make([]float64, 1+len(f.Left))
	squared[0] = dot(residual, residual)
	if !checked.Finite64(squared[0]) {
		return nil, errors.New("composition: nonfinite native value")
	}
	for i, axis := range f.Left {
		// UᵀX has squared row norms equal to the eigenvalues of XXᵀ.
		if len(axis) != width || !checked.PositiveFinite64(f.Values[i]) {
			return nil, errors.New("composition: invalid principal direction")
		}
		weight := dot(input, axis) / f.Values[i]
		for j, v := range axis {
			residual[j] -= weight * v
			squared[i+1] += residual[j] * residual[j]
		}
		if !checked.Finite64(squared[i+1]) {
			return nil, errors.New("composition: nonfinite value reconstruction")
		}
	}
	return squared, nil
}
