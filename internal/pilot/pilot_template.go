package pilot

import (
	"bytes"
	"errors"
	"math"
	"slices"

	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/composition"
	"overgo/internal/quant"
	"overgo/internal/representation"
	"overgo/internal/tensor/dtype"
)

// prefixWeights follows ComfyUI-PlatoKeys 0749065b scripts/calibrate.py.
// Detect the common leading tokens across both open roles. Only fit positions
// receive weights. The suffix affects the diagnostic mask alone.
func (r pilotRequests) prefixWeights() (int, []float64, error) {
	if len(r.Fit) == 0 || len(r.Development) == 0 {
		return 0, nil, errors.New("evaluation: missing calibration population")
	}
	common := r.Fit[0].Donor.IDs
	for _, p := range slices.Concat(r.Fit, r.Development) {
		if !p.complete() || !slices.Equal(p.Native.IDs, p.Donor.IDs) {
			return 0, nil, errors.New("evaluation: calibration requires identical token rows")
		}
		j := 0
		for j < min(len(common), len(p.Donor.IDs)) && common[j] == p.Donor.IDs[j] {
			j++
		}
		common = common[:j]
	}
	var weights []float64
	for _, p := range r.Fit {
		for j := range p.Pairs {
			w := float32(1)
			if j < len(common) {
				w = 0.05
			}
			weights = append(weights, float64(w))
		}
	}
	return len(common), weights, nil
}

// halfInputs mirrors the reference CPU calibration cache before collecting moments.
func (rows pilotInputs) halfInputs() {
	for _, side := range [][][]float64{rows.source, rows.target} {
		for _, row := range side {
			for j, v := range row {
				row[j] = float64(quant.Float16ToFloat32(quant.Float32ToFloat16(float32(v))))
			}
		}
	}
}

// halfKey folds the supported ridge factors into the exported weight layout.
// Upstream fit_ridge casts to F32, then save_key rounds weights alone to F16.
func halfKey(f composition.ThinMap, penalty float64) (representation.CenteredProjection, error) {
	var key representation.CenteredProjection
	x, y := len(f.SourceCenter), len(f.TargetCenter)
	n, ok := checked.ProductInt(x, y)
	if !ok || n == 0 || !checked.PositiveFinite64(penalty) || len(f.Values) == 0 || len(f.Values) != len(f.Left) || len(f.Values) != len(f.Right) {
		return key, errors.New("evaluation: invalid ridge geometry or penalty")
	}
	for k, v := range f.Values {
		if !checked.PositiveFinite64(v) || len(f.Left[k]) != x || len(f.Right[k]) != y {
			return key, errors.New("evaluation: invalid ridge factors")
		}
	}
	key.Source = dtype.Float64SliceToFloat32(f.SourceCenter)
	key.Target = dtype.Float64SliceToFloat32(f.TargetCenter)
	key.Weight = make([]float32, n)
	row := make([]float64, x)
	for i := range y {
		clear(row)
		for k, v := range f.Values {
			c := f.Right[k][i] / (v + penalty)
			for j, a := range f.Left[k] {
				row[j] += a * c
			}
		}
		for j, v := range row {
			key.Weight[i*x+j] = quant.Float16ToFloat32(quant.Float32ToFloat16(float32(v)))
		}
	}
	return key, nil
}

type calibrationError struct {
	Rows     int     `json:"rows"`
	Relative float64 `json:"relative_l2"`
}

type calibrationErrors struct {
	Content  calibrationError `json:"content"`
	Prefix   calibrationError `json:"prefix"`
	Suffix   calibrationError `json:"suffix"`
	Template calibrationError `json:"template"`
	Negative calibrationError `json:"negative"`
	All      calibrationError `json:"all"`
}

// residuals keeps caption spans independent of the detected calibration prefix.
// Each relative error uses the corresponding raw native energy before centering.
func (data pilotData) residuals(matrices [][]byte) (calibrationErrors, error) {
	var result calibrationErrors
	if len(matrices) != 1+len(data.requests.Development) || data.native.Cost.Width <= 0 {
		return result, errors.New("evaluation: incomplete calibration positions")
	}
	var content, prefix, suffix, template, negative, all ridgeTotals
	width := data.native.Cost.Width
	err := data.requests.projections(func(i int, p pilotPair) error {
		if !p.complete() || i >= len(data.native.Matrices) || checked.Length(matrices[0], len(p.Pairs), width, binaryschema.Uint32Bytes) != nil || len(matrices[0]) != len(data.native.Matrices[i]) {
			return errors.New("evaluation: wrong matrix at calibration boundary")
		}
		pred, ref := matrices[0], data.native.Matrices[i]
		matrices = matrices[1:]
		start, end := slices.Index(p.Content, true), len(p.Content)
		for end > 0 && !p.Content[end-1] {
			end--
		}
		for j, caption := range p.Content {
			var row ridgeTotals
			row.count = 1
			for range width {
				v := float64(binaryschema.LittleEndian.Float32(ref))
				d := float64(binaryschema.LittleEndian.Float32(pred)) - v
				row.squared += d * d
				row.energy += v * v
				pred = pred[binaryschema.Uint32Bytes:]
				ref = ref[binaryschema.Uint32Bytes:]
			}
			switch {
			case i == 0:
				if caption {
					return errors.New("evaluation: negative prompt has caption rows")
				}
				negative.add(row)
			case caption:
				content.add(row)
			default:
				if j < start {
					prefix.add(row)
				} else if j >= end {
					suffix.add(row)
				} else {
					return errors.New("evaluation: noncontiguous caption")
				}
				template.add(row)
			}
			all.add(row)
		}
		return nil
	})
	if err != nil {
		return result, err
	}
	for _, part := range []struct {
		sum ridgeTotals
		dst *calibrationError
	}{{content, &result.Content}, {prefix, &result.Prefix}, {suffix, &result.Suffix}, {template, &result.Template}, {negative, &result.Negative}, {all, &result.All}} {
		score, err := part.sum.score()
		if err != nil {
			return result, err
		}
		*part.dst = calibrationError{score.Rows, score.Residual}
	}
	return result, nil
}

func (r pilotRequests) projectKey(donor captureRows, key representation.CenteredProjection) ([][]byte, error) {
	if donor.Cost.Width != len(key.Source) || len(donor.Matrices) != 1+len(r.Development)+len(r.Fit) {
		return nil, errors.New("evaluation: wrong key source width or request count")
	}
	var result [][]byte
	err := r.projections(func(i int, p pilotPair) error {
		raw := donor.Matrices[i]
		if !p.complete() || checked.Length(raw, len(p.Pairs), donor.Cost.Width, binaryschema.Uint32Bytes) != nil {
			return errors.New("evaluation: missing key inputs")
		}
		values, err := key.Project(capturedValues[float32](raw, len(raw)/binaryschema.Uint32Bytes, 0))
		if err != nil {
			return err
		}
		result = append(result, binaryschema.LittleEndian.Float32s(values))
		return nil
	})
	return result, err
}

type calibrationFit struct {
	Prefix  int          `json:"common_prefix"`
	Content int          `json:"content_fit_rows"`
	All     int          `json:"all_fit_rows"`
	Trials  []ridgeTrial `json:"trials"`
	Best    int          `json:"best"`
}

// matchedDonors applies the released key to the same 2B rows used for the
// local fit. Both fitted keys use the same target, masks and FP16 export.
func (q QualifiedRelease) matchedDonors(data pilotData, small captureRows, published representation.CenteredProjection, emit func(string, [][]byte) error) (calibrationFit, calibrationFit, error) {
	var smallFit, largeFit calibrationFit
	rows, err := data.requests.projectKey(small, published)
	if err != nil {
		return smallFit, largeFit, err
	}
	if err := emit("published-2b", rows); err != nil {
		return smallFit, largeFit, err
	}
	for _, arm := range []struct {
		name   string
		source captureRows
		fit    *calibrationFit
	}{{"matched-2b", small, &smallFit}, {"matched-4b", data.donor, &largeFit}} {
		data.donor, q.donorWidth = arm.source, arm.source.Cost.Width
		*arm.fit, err = q.exportRidge(data, arm.name, false, emit)
		if err != nil {
			return smallFit, largeFit, err
		}
	}
	return smallFit, largeFit, nil
}

// calibrateRidge varies the fit mask at fixed alpha before adopting the upstream
// weighting, validation and on-disk precision. Only the last arm uses the selected key.
func (q QualifiedRelease) calibrateRidge(data pilotData, emit func(string, [][]byte) error) (calibrationFit, error) {
	return q.exportRidge(data, "published-format", true, emit)
}

// exportRidge uses the same weighted solve for both donors. The historical
// panel also records the intermediate maps before weighting and export.
func (q QualifiedRelease) exportRidge(data pilotData, name string, controls bool, emit func(string, [][]byte) error) (calibrationFit, error) {
	var out calibrationFit
	pre, w, err := data.requests.prefixWeights()
	if err != nil {
		return out, err
	}
	out.Prefix = pre
	fixed := func(name string, f composition.ThinMap, penalty float64) error {
		values, err := data.applyMap(f, penalty, false)
		if err != nil {
			return err
		}
		return emit(name, values)
	}
	fit, dev, err := q.alignedRows(data.requests, data.donor, data.native, true)
	if err != nil {
		return out, err
	}
	out.All = len(fit.source)
	_, out.Content = data.requests.sequences(true)
	if controls {
		content, _, err := q.splitRows(data.requests, data.donor, data.native)
		if err != nil {
			return out, err
		}
		// Alpha one was selected by the frozen content-only pilot.
		for _, arm := range []struct {
			name string
			rows pilotInputs
		}{{"content", content}, {"all", fit}} {
			f, err := composition.FitThinRidge(arm.rows.source, arm.rows.target, nil)
			if err != nil {
				return out, err
			}
			if err := fixed(arm.name, f, math.Max(f.Mean, 1e-12)); err != nil {
				return out, err
			}
		}
	}
	fit.halfInputs()
	dev.halfInputs()
	f, err := composition.FitThinRidge(fit.source, fit.target, w)
	if err != nil {
		return out, err
	}
	if controls {
		if err := fixed("weighted", f, math.Max(f.Mean, 1e-12)); err != nil {
			return out, err
		}
	}
	selection, err := dev.measure(f, f.TargetCenter, pilotAlphas())
	if err != nil {
		return out, err
	}
	out.Trials, out.Best = selection.Trials, selection.Best
	best := out.Trials[out.Best]
	if controls {
		if err := fixed("selected", f, best.Penalty); err != nil {
			return out, err
		}
	}
	key, err := halfKey(f, best.Penalty)
	if err != nil {
		return out, err
	}
	values, err := data.requests.projectKey(data.donor, key)
	if err != nil {
		return out, err
	}
	return out, emit(name, values)
}

// cachedNative is a separate control after the reference key. Only the empty
// request and the first fit prompt supply values. All other native captures
// witness that the nonempty template prefix is byte-identical. The empty
// request has its own prefix, even though its first token IDs are the same.
func (data pilotData) cachedNative(projected [][]byte) ([][]byte, error) {
	r, native := data.requests, data.native
	if len(r.Fit) == 0 || len(r.Development) == 0 || len(projected) != 1+len(r.Development) || len(native.Matrices) != 1+len(r.Fit)+len(r.Development) || native.Cost.Width <= 0 ||
		!r.Negative.complete() || r.Negative.Case.Valid() || slices.Contains(r.Negative.Content, true) ||
		checked.Length(native.Matrices[0], len(r.Negative.Content), native.Cost.Width, binaryschema.Uint32Bytes) != nil || len(projected[0]) != len(native.Matrices[0]) {
		return nil, errors.New("evaluation: incomplete native cache inputs")
	}
	first := r.Fit[0]
	prefix := slices.Index(first.Content, true)
	if prefix <= 0 || !first.complete() || prefix > len(r.Negative.Content) || !slices.Equal(first.Native.IDs[:prefix], r.Negative.Native.IDs[:prefix]) {
		return nil, errors.New("evaluation: missing fixed template prefix")
	}
	n, ok := checked.ProductInt(prefix, native.Cost.Width, binaryschema.Uint32Bytes)
	if !ok || n > len(native.Matrices[1]) {
		return nil, errors.New("evaluation: incomplete native template prefix")
	}
	fixed := native.Matrices[1][:n]
	out := make([][]byte, len(projected))
	out[0] = bytes.Clone(native.Matrices[0])
	for i, p := range slices.Concat(r.Fit, r.Development) {
		witness := native.Matrices[i+1]
		if !p.complete() || slices.Index(p.Content, true) != prefix || !slices.Equal(p.Native.IDs[:prefix], first.Native.IDs[:prefix]) ||
			checked.Length(witness, len(p.Content), native.Cost.Width, binaryschema.Uint32Bytes) != nil || !bytes.Equal(witness[:n], fixed) {
			return nil, errors.New("evaluation: positive template varies across open requests")
		}
		if i < len(r.Fit) {
			continue
		}
		j := 1 + i - len(r.Fit)
		if len(projected[j]) != len(witness) {
			return nil, errors.New("evaluation: incomplete reference projection")
		}
		out[j] = bytes.Clone(projected[j])
		copy(out[j], fixed)
	}
	return out, nil
}

// calibrationArms leaves both upstream controls intact. The final arm changes
// only the empty rows and the nonempty template prefix of the exported 4B key.
func (q QualifiedRelease) calibrationArms(data pilotData, small captureRows, published representation.CenteredProjection, emit func(string, [][]byte) error) (calibrationFit, error) {
	var exported [][]byte
	fit, err := q.calibrateRidge(data, func(name string, values [][]byte) error {
		if name == "published-format" {
			exported = values
		}
		return emit(name, values)
	})
	if err != nil {
		return fit, err
	}
	r := data.requests
	r.Fit = nil
	value, err := r.projectKey(small, published)
	if err != nil {
		return fit, err
	}
	if err := emit("published-2b", value); err != nil {
		return fit, err
	}
	cached, err := data.cachedNative(exported)
	if err != nil {
		return fit, err
	}
	return fit, emit("cached-native", cached)
}
