package parity

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/jsonfile"
)

// Record describes one execution over a fixed token sequence. Tensor blobs
// stay beside the index, so only the current pair needs to fit in memory.
type Record struct {
	Prompt       string        `json:"prompt,omitempty"`
	TemplateDate string        `json:"template_date,omitempty"`
	ModelSHA256  string        `json:"model_sha256"`
	Build        string        `json:"build"`
	Precision    string        `json:"precision"`
	Hardware     string        `json:"hardware"`
	CapturedAt   time.Time     `json:"captured_at"`
	Wall         time.Duration `json:"wall_ns"`
	PeakBytes    uint64        `json:"peak_bytes"`
	TokenIDs     []uint32      `json:"token_ids"`
	Stages       []RecordStage `json:"stages"`
}

// RecordStage names a single value and its independently set comparison rule.
type RecordStage struct {
	Tensor
	Name  string `json:"name"`
	Asset string `json:"asset"`
	Bound Bound  `json:"bound"`
}

// Bound has exactly one source. A measured zero distance allows no numeric
// drift, while Bits also distinguishes the two signs of zero.
type Bound struct {
	Bits     bool       `json:"bits,omitempty"`
	CardHost *float64   `json:"card_host_distance,omitempty"`
	Rounding *Roundings `json:"rounding,omitempty"`
}

// Roundings counts both computations' operations on terms of known magnitude.
type Roundings struct {
	F32       int     `json:"f32"`
	F64       int     `json:"f64"`
	Magnitude float64 `json:"magnitude"`
}

// Limit gives the absolute error allowed by this stage’s bound.
func (b Bound) Limit() (float64, error) {
	var limit float64
	switch {
	case b.Bits && b.CardHost == nil && b.Rounding == nil:
		return 0, nil
	case !b.Bits && b.CardHost != nil && b.Rounding == nil:
		limit = 2 * *b.CardHost
	case !b.Bits && b.CardHost == nil && b.Rounding != nil:
		r := b.Rounding
		if r.F32 < 0 || r.F64 < 0 || (r.F32 == 0 && r.F64 == 0) || !checked.NonNegativeFinite64(r.Magnitude) {
			return 0, errors.New("invalid rounding counts or magnitude")
		}
		limit = checked.MixedRoundingBound(r.F32, r.F64, r.Magnitude)
	default:
		return 0, errors.New("expected exactly one bound source")
	}
	if !checked.NonNegativeFinite64(limit) {
		return 0, errors.New("invalid absolute error bound")
	}
	return limit, nil
}

func readRecord(path, model string) (Record, error) {
	var r Record
	if err := jsonfile.DecodeStrict(path, &r); err != nil {
		return r, err
	}
	if r.ModelSHA256 != model || !artifact.ValidHexDigest(model) || strings.TrimSpace(r.Build) == "" ||
		strings.TrimSpace(r.Hardware) == "" || strings.TrimSpace(r.Precision) == "" || r.CapturedAt.IsZero() ||
		r.Wall <= 0 || r.PeakBytes == 0 || len(r.TokenIDs) == 0 || len(r.Stages) == 0 {
		return r, fmt.Errorf("%s: incomplete capture or wrong model digest", path)
	}
	seen := make(map[string]bool)
	for _, s := range r.Stages {
		if strings.TrimSpace(s.Name) == "" || seen[s.Name] || !filepath.IsLocal(s.Asset) || !artifact.ValidHexDigest(s.Sha256) {
			return r, fmt.Errorf("%s: duplicate or invalid stage %q", path, s.Name)
		}
		seen[s.Name] = true
		if _, err := s.Bound.Limit(); err != nil {
			return r, fmt.Errorf("%s: %s: %w", path, s.Name, err)
		}
	}
	return r, nil
}

// CompareRecords checks two pinned captures in order. Only the reference
// supplies tolerances, so widening a candidate's bounds cannot earn a pass.
func (c *Campaign) CompareRecords(model, reference, candidate string) error {
	want, err := readRecord(reference, model)
	if err != nil {
		return err
	}
	got, err := readRecord(candidate, model)
	if err != nil {
		return err
	}
	if want.Build == got.Build && want.Hardware == got.Hardware && want.CapturedAt.Equal(got.CapturedAt) {
		return errors.New("parity: cannot compare a capture with itself")
	}
	if want.Prompt != got.Prompt || want.TemplateDate != got.TemplateDate {
		return errors.New("parity: different rendered prompt or fixed date")
	}
	if !slices.Equal(want.TokenIDs, got.TokenIDs) || len(want.Stages) != len(got.Stages) || want.Precision != got.Precision {
		return errors.New("parity: different tokens, stage count or precision")
	}
	if c.Failed() {
		return errors.New("parity: campaign already failed")
	}
	stages := make([]StageComparison, len(want.Stages))
	for i, ref := range want.Stages {
		actual := got.Stages[i]
		stage := &stages[i]
		stage.Name, stage.Bound = ref.Name, ref.Bound
		compare := func() error {
			if ref.Name != actual.Name || !slices.Equal(ref.Shape, actual.Shape) {
				return fmt.Errorf("expected %s %v, got %s %v", ref.Name, ref.Shape, actual.Name, actual.Shape)
			}
			x, err := ref.Load(filepath.Dir(reference), ref.Asset)
			if err != nil {
				return err
			}
			y, err := actual.Load(filepath.Dir(candidate), actual.Asset)
			if err != nil {
				return err
			}
			return stage.Add(x, y)
		}
		// After a mismatch, later stages are diagnostics only. They can
		// neither earn oracle credit nor move the campaign's first failure.
		if c.Failed() {
			if err := compare(); err != nil {
				c.Log(fmt.Sprintf("DIAGNOSTIC %s: %v", ref.Name, err))
			} else {
				c.Log(fmt.Sprintf("DIAGNOSTIC %s: %s", ref.Name, stage))
			}
			continue
		}
		c.Run(ref.Name, func() (Verdict, float64, string, error) {
			if err := compare(); err != nil {
				return Failed, 0, "", err
			}
			if stage.Outside != 0 {
				return Failed, stage.Worst, "", errors.New(stage.String())
			}
			return Oracle, stage.Worst, stage.String(), nil
		})
		if c.Failed() && stage.Elements == 0 {
			return fmt.Errorf("parity failed at stage %q", ref.Name)
		}
	}
	if first := FirstDifference(stages); first >= 0 {
		return fmt.Errorf("parity failed at stage %q", stages[first].Name)
	}
	return nil
}

// StageComparison accumulates one stage's rows across matched inputs.
type StageComparison struct {
	Name     string
	Bound    Bound
	Elements int
	Outside  int
	Worst    float64
	limit    float64
}

// Add compares one pair of rows under the stage's reference bound.
func (s *StageComparison) Add(want, got []float32) error {
	limit, err := s.Bound.Limit()
	if err != nil {
		return err
	}
	worst, outside, err := distance(want, got, limit, s.Bound.Bits)
	if err != nil {
		return err
	}
	s.limit = limit
	s.Elements += len(want)
	s.Outside += outside
	s.Worst = max(s.Worst, worst)
	return nil
}

func (s StageComparison) String() string {
	return fmt.Sprintf("%d/%d outside bound %g (bits=%t), worst difference %g", s.Outside, s.Elements, s.limit, s.Bound.Bits, s.Worst)
}

// FirstDifference returns the earliest stage index outside its bound, or -1.
func FirstDifference(stages []StageComparison) int {
	return slices.IndexFunc(stages, func(s StageComparison) bool { return s.Outside != 0 })
}

func distance(want, got []float32, limit float64, bits bool) (float64, int, error) {
	if len(want) != len(got) || len(want) == 0 {
		return 0, 0, errors.New("empty or unequal stage sizes")
	}
	var worst float64
	outside := 0
	for i, x := range want {
		y := got[i]
		d := math.Abs(float64(x) - float64(y))
		if !checked.Finite64(d) {
			return 0, 0, fmt.Errorf("nonfinite value at %d", i)
		}
		worst = max(worst, d)
		if d > limit || (bits && math.Float32bits(x) != math.Float32bits(y)) {
			outside++
		}
	}
	return worst, outside, nil
}

// Calibrate measures a float stage against the host. Repeatability is
// independent of that distance, including when only a zero sign changed.
func Calibrate(card, host, repeat []float32) (Bound, bool, error) {
	worst, _, err := distance(card, host, 0, false)
	if err != nil {
		return Bound{}, false, err
	}
	_, changed, err := distance(card, repeat, 0, true)
	if err != nil {
		return Bound{}, false, err
	}
	return Bound{CardHost: &worst}, changed == 0, nil
}
