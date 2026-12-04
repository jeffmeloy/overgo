//overgo:runtime-inputs caller

package runrecord

import (
	"errors"
	"math"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/checked"
)

const (
	AdvisoryMediaType = "application/vnd.overgo.regression-advisory+json"
	AdvisorySchema    = "overgo/regression-advisory/v1"
	// AdvisoryAliasRoot scopes the latest advisory per series.
	AdvisoryAliasRoot = "advisory/active/"

	// MinAdvisoryWindow: open small-sample evidence floor.
	MinAdvisoryWindow = 3
)

var advisoryContract = artifact.DocumentContract{
	Kind: artifact.KindEvidence, MediaType: AdvisoryMediaType, Schema: AdvisorySchema,
}

var advisoryCodec = artifact.JSONDocumentCodec(
	"run record advisory", advisoryContract.Kind, advisoryContract.MediaType, advisoryContract.Schema,
	canonicalizeAdvisory, func(value Advisory) artifact.ID { return value.ID },
	func(value *Advisory, id artifact.ID) { value.ID = id },
)

type phaseDelta struct {
	Phase            Phase  `json:"phase"`
	LatestNS         uint64 `json:"latest_ns"`
	BaselineMedianNS uint64 `json:"baseline_median_ns"`
	DeltaNS          int64  `json:"delta_ns"`
}

// Advisory defines immutable robust regression verdict.
type Advisory struct {
	Version           uint16        `json:"version"`
	Recipe            artifact.ID   `json:"recipe"`
	Environment       artifact.ID   `json:"environment"`
	Metric            string        `json:"metric"`
	Unit              string        `json:"unit,omitzero"`
	Direction         Direction     `json:"direction"`
	WindowStart       uint64        `json:"window_start"`
	WindowEnd         uint64        `json:"window_end"`
	LatestSequence    uint64        `json:"latest_sequence"`
	LatestRun         artifact.ID   `json:"latest_run"`
	LatestValue       float64       `json:"latest_value"`
	BaselineMedian    float64       `json:"baseline_median"`
	MAD               float64       `json:"mad"`
	SurpriseNumerator float64       `json:"surprise_numerator"`
	Threshold         float64       `json:"threshold"`
	SourceRuns        []artifact.ID `json:"source_runs"`
	SourceEvaluations []artifact.ID `json:"source_evaluations"`
	PhaseDeltas       []phaseDelta  `json:"phase_deltas,omitempty"`
	ID                artifact.ID   `json:"-"`
}

func canonicalizeAdvisory(advisory *Advisory) error {
	if advisory == nil || advisory.Version != artifact.InitialDocumentVersion ||
		advisory.Recipe.Kind() != artifact.KindRecipe || advisory.Environment.Kind() != artifact.KindEvidence ||
		advisory.LatestRun.Kind() != artifact.KindRun || !validLabel(advisory.Metric) || !validUnit(advisory.Unit) ||
		advisory.WindowStart == 0 ||
		advisory.WindowEnd < advisory.WindowStart || advisory.LatestSequence <= advisory.WindowEnd ||
		advisory.Direction != DirectionNeutral && advisory.Direction != DirectionMinimize &&
			advisory.Direction != DirectionMaximize ||
		!checked.Finite64(advisory.LatestValue) || !checked.Finite64(advisory.BaselineMedian) ||
		!checked.NonNegativeFinite64(advisory.MAD) || !checked.PositiveFinite64(advisory.SurpriseNumerator) ||
		!checked.PositiveFinite64(advisory.Threshold) ||
		len(advisory.SourceRuns) < MinAdvisoryWindow+1 ||
		len(advisory.SourceRuns) != len(advisory.SourceEvaluations) {
		return errors.New("run record: invalid advisory")
	}
	if err := canonicalIDs(advisory.SourceRuns); err != nil {
		return err
	}
	if err := canonicalIDs(advisory.SourceEvaluations); err != nil {
		return err
	}
	for _, id := range advisory.SourceRuns {
		if id.Kind() != artifact.KindRun {
			return errors.New("run record: advisory source is not a run")
		}
	}
	for _, id := range advisory.SourceEvaluations {
		if id.Kind() != artifact.KindEvaluation {
			return errors.New("run record: advisory source is not an evaluation")
		}
	}
	if !slices.Contains(advisory.SourceRuns, advisory.LatestRun) {
		return errors.New("run record: advisory omits latest run")
	}
	for index, delta := range advisory.PhaseDeltas {
		if !validPhase(delta.Phase) || delta.LatestNS > math.MaxInt64 ||
			delta.BaselineMedianNS > math.MaxInt64 ||
			delta.DeltaNS != int64(delta.LatestNS)-int64(delta.BaselineMedianNS) ||
			index > 0 && advisory.PhaseDeltas[index-1].Phase >= delta.Phase {
			return errors.New("run record: invalid advisory phase delta")
		}
	}
	return nil
}
