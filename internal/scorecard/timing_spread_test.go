package scorecard

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAnImprovementDoesNotWidenTheLossAllowance replays SQA-1035. Flash
// Next's fourth and fifth publications shared a run. Acquisition sees the
// attempts, while the published reference sees the changing median.
func TestAnImprovementDoesNotWidenTheLossAllowance(t *testing.T) {
	t.Parallel()
	flash := []float64{36276, 54471, 38984, 22143, 22648, 26411}
	attempts := []float64{36516, 54471, 38984, 22143, 23153, 26411}
	for _, tc := range []struct {
		name   string
		timing int
		past   []float64
		now    float64
		want   int
	}{
		{"Flash Next readings", timingLoad, flash, 38050, 3},
		{"Flash Next attempts", timingLoad, attempts, 38050, 3},
		{"steady after the gain", timingLoad, attempts, 26411, 1},
		{"unchanged", timingFirstOutput, []float64{100, 100, 100, 100, 100}, 100, 1},
		{"loss after an exact gain", timingFirstOutput, []float64{160, 175, 144, 100, 100, 100}, 150, 3},
		{"no confirming third reading", timingLoad, []float64{36276, 54471, 38984, 22143, 22648}, 38050, 1},
		{"third reading returned", timingLoad, []float64{36276, 54471, 38984, 22143, 22648, 38984}, 38050, 1},
		{"throughput falls", timingDecodeRate, []float64{20, 30, 25, 60, 59, 58}, 35, 3},
	} {
		var summary servingSummary
		add := func(commit string, value float64) {
			s := servingSample{commit: commit}
			s.took[tc.timing] = value
			summary.join(s)
		}
		add("current", tc.now)
		for _, v := range slices.Backward(tc.past) {
			add("before", v)
		}
		if got := summary.runAttempts(); got != tc.want {
			t.Errorf("%s requested %d attempts, want %d", tc.name, got, tc.want)
		}
	}

	model := testutil.ArtifactID(t, artifact.KindModel, "flash-next")
	var history []Record
	for _, v := range flash {
		c := Cell{Value: v, Unit: "ms", Contract: Contract{Metric: "load phase", Origin: originServing}}
		history = append(history, Record{Rows: []Row{measuredFixture(model, map[metric.Name]Cell{metric.Load: c})}})
	}
	then := Reference(History{records: append(history, Record{})}).Rows[0].Cells[metric.Load]
	now := then
	now.Value, _, _ = medianOfRun([]float64{38050, 26411, 38984})
	if got, why := holds(metric.Load, then, now); got != regressed || then.Value != 22648 || then.allowed != 4040 {
		t.Errorf("Flash Next median %v against %v allowing %v: %s %s", now.Value, then.Value, then.allowed, got, why)
	}

	// The 79 scorecards through scorecard-20261226T005756Z. One series per
	// model, task, scope, environment, load start and preset with a judgeable
	// run. Count each source once, oldest first, grouping consecutive attempts
	// by recorded commit. A return is either of the next two run medians
	// reaching the original limit. A run with no follow-up says neither.
	var series [][][]float64
	testcheck.NoError(t, jsonfile.Decode("testdata/load_runs.json", &series))
	var judgedRuns, wide, lasting, returned, unknown int
	for _, runs := range series {
		var earlier []float64
		for i, run := range runs {
			if i > 0 {
				earlier = append(earlier, runs[i-1]...)
			}
			if len(earlier) < fewestReadings {
				continue
			}
			window := slices.Clone(earlier[max(0, len(earlier)-referenceWindow):])
			slices.Reverse(window)
			ref := judged(nil, Row{}, metric.Load, Cell{Repeats: window}, nil)
			judgedRuns++
			if ref.allowed >= ref.Value {
				wide++
			}
			holdsLimit := func(run []float64) bool {
				value, _, _ := medianOfRun(run)
				return value-ref.Value <= ref.allowed
			}
			switch {
			case holdsLimit(run):
			case i+1 == len(runs):
				unknown++
			case slices.ContainsFunc(runs[i+1:min(i+3, len(runs))], holdsLimit):
				returned++
			default:
				lasting++
			}
		}
	}
	// The old allowance let 82 of 362 double, with 8 of 25 returning.
	if judgedRuns != 362 || wide != 78 || lasting != 20 || returned != 8 || unknown != 9 {
		t.Errorf("%d of %d loads could double, declines lasted %d, returned %d, no later run %d", wide, judgedRuns, lasting, returned, unknown)
	}
}
