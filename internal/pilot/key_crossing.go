package pilot

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"time"

	"overgo/internal/artifact"
)

// The first element of each conditioning panel is the empty request. Positive
// prompts keep every token, including template rows, from their own key.
var crossedKeys = []string{"published-positive-local-empty", "local-positive-published-empty"}

const repeatedPanel = "evidence:sha256:1aa3a2a21171881c3380f820ef66ed2d74841316d13d382de6acafc7abdbb26c"

type keyCrossing struct {
	Source   artifact.ID     `json:"source"`
	Paid     time.Duration   `json:"prior_device_ns"`
	Rows     [2]artifact.ID  `json:"source_rows"`
	Controls [2]PilotReading `json:"controls"`
}

func crossRows(a, b [][]byte) ([2][][]byte, error) {
	if len(a) < 2 || len(a) != len(b) || bytes.Equal(a[0], b[0]) {
		return [2][][]byte{}, errors.New("evaluation: missing or identical empty branch")
	}
	for i := range a {
		if len(a[i]) == 0 || len(a[i]) != len(b[i]) {
			return [2][][]byte{}, errors.New("evaluation: unpaired key rows")
		}
	}
	if slices.EqualFunc(a[1:], b[1:], bytes.Equal) {
		return [2][][]byte{}, errors.New("evaluation: identical positive branches")
	}
	out := [2][][]byte{slices.Clone(a), slices.Clone(b)}
	out[0][0], out[1][0] = b[0], a[0]
	return out, nil
}

func (c keyCrossing) matrices(ctx context.Context, store artifact.Reader) ([2][][]byte, error) {
	var inputs [2][][]byte
	for i, id := range c.Rows {
		rows, err := artifact.RequireJSON[[][]byte](ctx, store, projectionOutput, id)
		if err != nil {
			return inputs, err
		}
		inputs[i] = rows
	}
	return crossRows(inputs[0], inputs[1])
}

// crossingBudget checks both repeated controls at the level of actual PNGs
// and independent answers. Compare the same seed, case, request and judge
// across distinct attempts. Charge all three earlier arms to the original
// search. The independent Qwen4 pass has its own ledger and buys no credit.
func crossingBudget(original, repeat TemplateResult) (time.Duration, error) {
	const n = 10
	if original.Search != repeat.Search || original.Cap != repeat.Cap || original.Cost.Device <= 0 || original.Cost.Device >= original.Cap ||
		repeat.Cost.Device <= 0 || repeat.Cost.Device > repeat.Cap || original.Cost.Failures != 0 || repeat.Cost.Failures != 0 || repeat.Overrun != 0 ||
		len(original.Draws.Draws) != 3*n || len(repeat.Draws.Draws) != 5*n || len(original.Judged.Arms) != 3 || len(repeat.Judged.Arms) != 5 || original.Judged.Judge != repeat.Judged.Judge {
		return 0, errors.New("evaluation: incomplete or failed key controls")
	}
	remaining := original.Cap - original.Cost.Device
	var expected time.Duration
	for i, arm := range original.Judged.Arms {
		if arm.Arm != matchedOrder[i] || len(arm.Cases) != n || arm.Failed != 0 || arm.Failure != "" {
			return 0, errors.New("evaluation: invalid original key arm")
		}
		if i < 2 {
			expected += arm.Device
		}
		other := repeat.Judged.Arms[i]
		if i > 0 && (other.Arm != arm.Arm || len(other.Cases) != n || other.Failed != 0 || other.Failure != "") {
			return 0, errors.New("evaluation: missing repeated key arm")
		}
		for j, v := range arm.Cases {
			a, b := original.Draws.Draws[i*n+j], repeat.Draws.Draws[i*n+j]
			if i < 2 {
				expected += a.Device
			}
			if a.Arm != arm.Arm || b.Arm != other.Arm || a.Case != v.Case || a.Run != v.Run || a.Case != b.Case || a.Seed != b.Seed || a.Request != b.Request || a.Run == b.Run || a.Image.Kind() != artifact.KindOutput || a.Failure != "" || b.Failure != "" {
				return 0, errors.New("evaluation: key control inputs changed")
			}
			if i > 0 {
				v.Run = b.Run
				if v != other.Cases[j] || a.Image != b.Image {
					return 0, errors.New("evaluation: changed control pixels or answers")
				}
			}
		}
	}
	if expected <= 0 || expected >= remaining {
		return 0, errors.New("evaluation: insufficient remaining matched key budget")
	}
	return remaining, nil
}

// crossingInputs accepts only the build that repeated the two corrected
// controls. The earlier, less precise 2B calibration has different matrices.
func (q QualifiedRelease) crossingInputs(ctx context.Context, store artifact.Reader, id artifact.ID) (keyCrossing, TemplateResult, error) {
	var zero keyCrossing
	repeat, err := artifact.RequireJSON[TemplateResult](ctx, store, templateResult, id)
	if err != nil || repeat.Draws.Projection.String() != repeatedPanel || repeat.Bridge == nil || repeat.Judged.Judge != q.native.Judge {
		return zero, repeat, errors.Join(err, errors.New("evaluation: missing repeated Qwen4 panel"))
	}
	source, err := artifact.ParseID(MatchedDonorResult)
	if err != nil {
		return zero, repeat, err
	}
	prior, err := artifact.RequireJSON[TemplateResult](ctx, store, templateResult, source)
	if err != nil {
		return zero, repeat, err
	}
	if _, err = crossingBudget(prior, repeat); err != nil {
		return zero, repeat, err
	}
	prep, err := artifact.RequireJSON[TemplateCalibration](ctx, store, templateReport, prior.Draws.Projection)
	if err != nil || prep.Requests != q.requests || prep.PublishedKey != publishedRidgeDigest || len(prep.Arms) != 3 {
		return zero, repeat, errors.Join(err, errors.New("evaluation: missing matched 2B inputs"))
	}
	return keyCrossing{Source: source, Paid: prior.Cost.Device, Rows: [2]artifact.ID{prep.Arms[0].Rows, prep.Arms[1].Rows}, Controls: [2]PilotReading(prior.Judged.Arms[:2])}, repeat, nil
}

// compare records both conditional effects of changing the negative key,
// then both conditional effects of changing the positive key. No arm wins
// an audit from these diagnostic contrasts.
func (c keyCrossing) compare(cases []SliceCase, arms []PilotReading) (*donorScreen, error) {
	if len(cases) == 0 || len(arms) != 2 || arms[0].Arm != crossedKeys[0] || arms[1].Arm != crossedKeys[1] {
		return nil, errors.New("evaluation: incomplete key crossing")
	}
	a, b := c.Controls[0], c.Controls[1]
	x, y := arms[0], arms[1]
	out := &donorScreen{Questions: len(cases) * 2, Correct: map[string]int{}}
	for _, r := range []PilotReading{a, b, x, y} {
		if len(r.Cases) != len(cases) {
			return nil, errors.New("evaluation: changed crossing denominator")
		}
		out.Correct[r.Arm] = r.Spatial + r.Photo
	}
	for _, pair := range [][2]PilotReading{{a, x}, {y, b}, {a, y}, {x, b}} {
		if err := out.effect(cases, pair[0], pair[1]); err != nil {
			return nil, err
		}
	}
	return out, nil
}
