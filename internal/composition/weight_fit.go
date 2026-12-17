package composition

import (
	"errors"
	"math"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/representation"
)

// weightCapture keeps the projection operands with the adapter's additive
// target. No donor output or edited activation participates in this fit.
type weightCapture struct {
	Base     artifact.ID `json:"base"`
	Teacher  artifact.ID `json:"teacher"`
	Factors  artifact.ID `json:"factors"`
	Program  artifact.ID `json:"program"`
	Site     string      `json:"site"`
	Weight   string      `json:"weight_bf16_sha256"`
	Input    [][]float64 `json:"input"`
	Hidden   [][]float64 `json:"hidden"`
	Residual [][]float64 `json:"residual"`
}

var weightContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/weight-capture/v1"}

// Unmerged adapter factors are uncentered and include the teacher scale in the up projection.
func (f ThinMap) adapterShape() error {
	x, y := len(f.SourceCenter), len(f.TargetCenter)
	if x == 0 || y == 0 || len(f.Values) == 0 || len(f.Left) != len(f.Values) || len(f.Right) != len(f.Values) ||
		dot(f.SourceCenter, f.SourceCenter) != 0 || dot(f.TargetCenter, f.TargetCenter) != 0 {
		return errors.New("composition: expected an uncentered adapter")
	}
	for i, d := range f.Values {
		if d != 1 || len(f.Left[i]) != x || len(f.Right[i]) != y {
			return errors.New("composition: inconsistent residual factors")
		}
	}
	return nil
}

// CaptureResidual computes the teacher branch once from the exact native
// projection inputs. Products accumulate in F64 for the analytical reference.
func (f ThinMap) CaptureResidual(base, teacher artifact.ID, readings []representation.ProjectionReading) (artifact.Content, error) {
	if err := f.adapterShape(); err != nil {
		return artifact.Content{}, err
	}
	if len(readings) == 0 || base.Kind() != artifact.KindRecipe || teacher.Kind() != artifact.KindFile || readings[0].Site == "" || readings[0].Program.Kind() != artifact.KindProfile {
		return artifact.Content{}, errors.New("composition: missing residual source")
	}
	id, err := artifact.JSONID(artifact.KindProfile, f)
	if err != nil {
		return artifact.Content{}, err
	}
	c := weightCapture{Base: base, Teacher: teacher, Factors: id, Site: readings[0].Site, Program: readings[0].Program, Weight: artifact.SHA256Hex(readings[0].WeightBF16)}
	for _, r := range readings {
		if r.Site != c.Site || r.Program != c.Program || r.Rows <= 0 || r.Inputs != len(f.SourceCenter) || r.Outputs != len(f.TargetCenter) ||
			checked.Length(r.Input, r.Rows, r.Inputs) != nil || !checked.AllFinite32(r.Input) || checked.Length(r.WeightBF16, 2, r.Inputs, r.Outputs) != nil ||
			artifact.SHA256Hex(r.WeightBF16) != c.Weight {
			return artifact.Content{}, errors.New("composition: projection changed within residual capture")
		}
		for i := range r.Rows {
			x := make([]float64, r.Inputs)
			for j := range x {
				x[j] = float64(r.Input[i*r.Inputs+j])
			}
			h := make([]float64, len(f.Values))
			for j, row := range f.Left {
				h[j] = dot(x, row)
			}
			c.Input = append(c.Input, x)
			c.Hidden = append(c.Hidden, h)
			c.Residual = append(c.Residual, projectRows(f.Right, h))
		}
	}
	return artifact.JSONContent(weightContract, c)
}

// CompileResidual projects both factors onto the span of the captured
// down-projection rows H. For its orthonormal basis U, H U Uᵀ equals H.
// This preserves the teacher on the capture alone, with no change to the base.
func (f ThinMap) CompileResidual(capture artifact.Content) (ThinMap, error) {
	var out ThinMap
	c, err := artifact.DecodeJSON[weightCapture](weightContract, capture, capture.Descriptor.ID)
	if err != nil {
		return out, err
	}
	id, err := artifact.JSONID(artifact.KindProfile, f)
	if err != nil || id != c.Factors || f.adapterShape() != nil || len(c.Hidden) == 0 || len(c.Input) != len(c.Hidden) || len(c.Residual) != len(c.Input) {
		return out, errors.New("composition: changed teacher or incomplete residual capture")
	}
	for _, row := range c.Hidden {
		if len(row) != len(f.Values) {
			return out, errors.New("composition: invalid teacher coordinates")
		}
	}
	columns := transpose(c.Hidden)
	gram := make([][]float64, len(columns))
	var energy float64
	for i, x := range columns {
		gram[i] = make([]float64, len(columns))
		for j := 0; j <= i; j++ {
			gram[i][j] = dot(x, columns[j])
			gram[j][i] = gram[i][j]
		}
		energy += gram[i][i]
	}
	_, basis, err := supportedSpan(gram, energy)
	if err != nil {
		return out, err
	}
	if len(basis) >= len(f.Values) {
		return out, errors.New("composition: capture uses the full teacher rank")
	}
	out.SourceCenter, out.TargetCenter = slices.Clone(f.SourceCenter), slices.Clone(f.TargetCenter)
	for _, u := range basis {
		out.Values = append(out.Values, 1)
		out.Left = append(out.Left, projectRows(f.Left, u))
		out.Right = append(out.Right, projectRows(f.Right, u))
	}
	return out, nil
}

// ResidualError compares a reloaded map against the same pre-rounding
// teacher residual, normalized by its energy over all captured positions.
func (f ThinMap) ResidualError(capture artifact.Content) (float64, error) {
	c, err := artifact.DecodeJSON[weightCapture](weightContract, capture, capture.Descriptor.ID)
	if err != nil {
		return 0, err
	}
	if err = f.adapterShape(); err != nil {
		return 0, err
	}
	if len(c.Input) != len(c.Residual) {
		return 0, errors.New("composition: incomplete residual")
	}
	var loss, energy float64
	for i, x := range c.Input {
		got, err := f.Predict(x, 0)
		if err != nil || len(got) != len(c.Residual[i]) {
			return 0, errors.New("composition: incompatible residual export")
		}
		for j, want := range c.Residual[i] {
			diff := got[j] - want
			loss += diff * diff
			energy += want * want
		}
	}
	if !checked.PositiveFinite64(energy) || !checked.NonNegativeFinite64(loss/energy) {
		return 0, errors.New("composition: no finite residual reference")
	}
	return math.Sqrt(loss / energy), nil
}
