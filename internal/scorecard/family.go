package scorecard

import (
	"context"
	"errors"
	"maps"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
)

const (
	familyRateMetric  = "warm output tokens per second after the first token"
	familyFirstMetric = "time to the first token of a warm family request"
)

// The cache hit and realized residency are observed, not implied by asking
// the runner to cache. Compare only like reads of the same rendered request.
type familyWindow struct {
	model     artifact.ID
	request   runrecord.FamilyRequest
	residency recipe.RealizedResidency
	cached    uint64
	read      servingSummary
}

func (summary *servingSummary) readFamily(o runrecord.ServingObservation) {
	request := *o.FamilyRequest
	if summary.families == nil {
		summary.families = make(map[string]*familyWindow)
		summary.mix = request.Mix
	}
	if summary.mix != request.Mix || o.Outcome != runrecord.OutcomeSucceeded {
		return
	}
	window := summary.families[request.Family]
	if window == nil {
		window = &familyWindow{model: o.Model, request: request, residency: o.RealizedResidency, cached: o.Usage.CachedTokens,
			read: servingSummary{measured: o.ID, recipe: o.Recipe, codeCommit: o.CodeCommit, environment: o.Environment, policy: o.Policy}}
		summary.families[request.Family] = window
	}
	if !window.matches(o) || len(window.read.window) >= referenceWindow {
		return
	}
	sample := sampleOf(o)
	sample.took[timingFirstOutput] = milliseconds(o.FirstTokenNS)
	sample.took[timingDecodeRate] = float64(o.Usage.OutputTokens-1) / time.Duration(o.MeasuredNS-o.FirstTokenNS).Seconds()
	window.read.join(sample)
}

func (window *familyWindow) matches(o runrecord.ServingObservation) bool {
	return window != nil && window.model == o.Model && window.request == *o.FamilyRequest && window.residency == o.RealizedResidency &&
		window.cached == o.Usage.CachedTokens && window.read.recipe == o.Recipe && window.read.repeatedBy(o)
}

// cells uses the same windows and sample counts as every other serving
// measurement. Neither the old warm rate nor a fresh length can read these.
func (window *familyWindow) cells() []Cell {
	var cells []Cell
	for _, m := range []struct {
		timing     int
		unit, name string
	}{
		{timingFirstOutput, "ms", familyFirstMetric}, {timingDecodeRate, "tok/s", familyRateMetric},
	} {
		cell, ok := window.read.timed(m.timing, m.unit, m.name, window.request.Family+" "+m.name)
		if ok {
			cell.Contract.Suite = window.request.Family
			cell.Contract.Protocol = window.request.Protocol
			cell.Contract.Comparison, _ = artifact.JSONID(artifact.KindProfile, struct {
				Request   runrecord.FamilyRequest
				Residency recipe.RealizedResidency
				Cached    uint64
				Policy    artifact.ID `json:"policy,omitzero"`
				Model     artifact.ID
			}{window.request, window.residency, window.cached, window.read.policy, window.model})
			cells = append(cells, cell)
		}
	}
	return cells
}

func familyCells(summary *servingSummary) []Cell {
	if summary == nil {
		return nil
	}
	var cells []Cell
	for _, name := range slices.Sorted(maps.Keys(summary.families)) {
		cells = append(cells, summary.families[name].cells()...)
	}
	return cells
}

// FamilyComparison reports one measured benchmark request beside the most
// recent matching recipe window. The benchmark is never its own baseline.
type FamilyComparison struct {
	Request  runrecord.FamilyRequest `json:"request"`
	Cached   uint64                  `json:"cached_tokens"`
	Measured map[metric.Name]Cell    `json:"measured"`
	Baseline map[metric.Name]Cell    `json:"baseline"`
}

func (window *familyWindow) metrics() map[metric.Name]Cell {
	readings := map[metric.Name]Cell{}
	for _, cell := range window.cells() {
		readings[warmColumn(cell)] = cell
	}
	return readings
}

// CompareFamilyMix applies the scorecard's set-asides, verification and
// environment filters before looking for a baseline. A miss stays explicit.
func CompareFamilyMix(ctx context.Context, store *overgodb.Store, attempts []runrecord.ServingObservation) ([]FamilyComparison, error) {
	if len(attempts) == 0 {
		return nil, nil
	}
	previous, err := servingByRecipe(ctx, store, onMachine{attempts[0].Environment: true})
	if err != nil {
		return nil, err
	}
	var comparisons []FamilyComparison
	for _, attempt := range attempts {
		if attempt.FamilyRequest == nil || attempt.Outcome != runrecord.OutcomeSucceeded {
			return nil, errors.New("scorecard: expected a successful family request")
		}
		o, err := runrecord.NewServingObservation(attempt)
		if err != nil {
			return nil, err
		}
		var now servingSummary
		now.readFamily(o)
		request := *o.FamilyRequest
		row := FamilyComparison{Request: request, Cached: o.Usage.CachedTokens, Measured: now.families[request.Family].metrics()}
		if prior := previous[o.Recipe]; prior != nil && o.Policy.Valid() && o.RealizedResidency.Valid() {
			if window := prior.families[request.Family]; window.matches(o) && window.read.window[0].started < o.StartedUnixNS {
				row.Baseline = window.metrics()
			}
		}
		comparisons = append(comparisons, row)
	}
	return comparisons, nil
}
