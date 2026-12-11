package scorecard

import (
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAYoungCellIsJudgedByItsOwnRun holds a cell measured first under an environment, as every device cell is once its
// environment names the driver, CUDA and cuBLASLt it ran on, to the attempts its own run took of it. The run that
// re-measures the baseline measures a recipe five times, each a measurement as cmd/recipe takes one: the request its
// verification ran on a fresh load, a fresh prompt of about 4K tokens on the loaded model and the warm request. The close
// measures it once. The baseline is then one record and the close another, so the cell's records hold one reading
// before the close, and its five attempts say what it holds and how far it moves, as five readings would:
//   - a load of 1450 ms after five of 1405 to 1430 ms holds, the median of its three newest, 1424, within the 148 ms
//     eight times their median step allows beyond the best level they held, 1412;
//   - a peak memory 508 bytes above five that repeat to the byte is a decline allowed 0, and the 4K prompt's, back at
//     its bytes, holds;
//   - the warm request's first output and decode rate, and the 4K prompt's first output, hold within their attempts' steps;
//   - the failed share is judged by its attempts, the held-out quality by what its logits state, and the setup steps
//     allow nothing, as they were before.
//
// A recipe its run measured once has one attempt of its own and is Unknown, saying so, never borrowing another cell's
// allowance. A step that stays is a decline once two of the three attempts a reading is the median of are past it, one
// run late: two runs at 1600 ms after the close are filed against what the six attempts allow.
func TestAYoungCellIsJudgedByItsOwnRun(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "young-model")
	named := testutil.ArtifactID(t, artifact.KindEvidence, "young-environment-naming-its-libraries")
	served, once := testutil.ArtifactID(t, artifact.KindRecipe, "young-recipe"), testutil.ArtifactID(t, artifact.KindRecipe, "young-recipe-measured-once")
	comparison := testutil.ArtifactID(t, artifact.KindProfile, "young-comparison")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "young/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: named}, {ID: served}, {ID: once}}}); err != nil {
		t.Fatal(err)
	}
	short := evaluation.PromptLengths[0]
	const peak, peak4K, warmTokens = 5650920832, 6000000000, 128
	ms := func(value float64) uint64 { return uint64(value * float64(time.Millisecond)) }
	started := int64(0)
	// measure commits one measurement of a recipe, oldest first: its request on a fresh load, a 4K prompt and the warm
	// request on the model it loaded, each a serving attempt as cmd/recipe records it.
	measure := func(recipeID artifact.ID, load, first4K, warmFirst, warmDecode float64, peakBytes uint64) {
		t.Helper()
		for _, attempt := range []runrecord.ServingObservation{{
			MeasuredNS: ms(load + 20), Usage: runrecord.ServingUsage{InputTokens: 5, OutputTokens: 3},
			Phases:    []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: ms(load)}, {Phase: runrecord.PhaseDecode, DurationNS: ms(10)}},
			Hardware:  []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: ms(10)}},
			Resources: runrecord.ServingResources{PeakDeviceBytes: peakBytes},
		}, {
			SessionReused: true, MeasuredNS: ms(first4K + 100), Usage: runrecord.ServingUsage{InputTokens: uint64(short), OutputTokens: 24},
			Hardware:  []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: ms(first4K)}},
			Resources: runrecord.ServingResources{PeakDeviceBytes: peak4K},
		}, {
			SessionReused: true, MeasuredNS: ms(warmFirst + warmDecode), Usage: runrecord.ServingUsage{InputTokens: 256, OutputTokens: warmTokens},
			Phases:   []runrecord.PhaseMetric{{Phase: runrecord.PhaseDecode, DurationNS: ms(warmDecode)}},
			Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: ms(warmFirst)}},
		}} {
			started++
			attempt.Model, attempt.Recipe, attempt.Environment, attempt.Task = model, recipeID, named, recipe.TaskInference
			attempt.Outcome, attempt.StartedUnixNS = runrecord.OutcomeSucceeded, started
			observation := testcheck.Must(runrecord.NewServingObservation(attempt))(t)
			if _, err := store.Commit(ctx, testcheck.Must(observation.Batch("young/"+observation.ID.String()))(t)); err != nil {
				t.Fatal(err)
			}
		}
	}
	quality := Cell{Value: 0.39288668320926384, Noise: 0.014046087951378922, Cases: 1209, Direction: runrecord.DirectionMaximize,
		Contract: Contract{Metric: "accuracy", Origin: originEvaluation, Suite: "store/mmlu-pro", Protocol: "raw-completion", Comparison: comparison}}
	setup := Cell{Value: 3, Label: "lifecycle transitions to first activation", Contract: Contract{Metric: "transitions", Origin: originLifecycle}}
	// published is the record a measurement run would publish now: the recipe's row, read as Build reads it.
	published := func(recipeID artifact.ID) Record {
		t.Helper()
		observed := testcheck.Must(servingByRecipe(ctx, store, onMachine{named: true}))(t)[recipeID]
		var none evaluation.BenchmarkSummary
		row := Row{Model: model, Name: "young", Task: recipe.TaskInference, Recipe: recipeID, Cells: map[metric.Name]Cell{
			metric.Load: loadCell(none, false, observed), metric.PeakMemory: peakMemoryCell(none, false, observed),
			metric.FirstOutput: firstOutputCell(recipe.TaskInference, none, false, observed), metric.Throughput: throughputCell(recipe.TaskInference, none, false, observed),
			metric.Failures: failureCell(observed), metric.Quality: quality, metric.SetupSteps: setup,
		}, Lengths: lengthCells(recipe.TaskInference, observed)}
		return Record{Rows: []Row{row}}
	}
	// verdicts are how each cell the earlier records measured compares in the newest, by its measure: holding unless
	// it regressed or nothing compares it, with why.
	verdicts := func(records ...Record) map[string]Comparison {
		t.Helper()
		newest := records[len(records)-1]
		pairs := newest.Pairs(*Reference(History{records: records}))
		judged := map[string]Comparison{}
		for _, column := range metric.Columns {
			for _, cell := range pairs[0].Before.Measured(column) {
				judged[cell.Contract.Metric] = Comparison{Verdict: holding}
			}
			for _, compared := range pairs[0].Compare(column) {
				judged[compared.Then.Contract.Metric] = compared
			}
		}
		return judged
	}

	// The baseline's run measures the recipe five times; the close measures it once, its peak 508 bytes larger.
	for _, attempt := range []struct{ load, first4K, warmFirst, warmDecode float64 }{
		{1412, 300, 40, 2000}, {1430, 310, 42, 1980}, {1405, 295, 39, 2010}, {1424, 305, 41, 1990}, {1418, 302, 40, 2000},
	} {
		measure(served, attempt.load, attempt.first4K, attempt.warmFirst, attempt.warmDecode, peak)
	}
	baseline := published(served)
	measure(served, 1450, 320, 41, 2005, peak+508)
	closed := published(served)
	judged := verdicts(baseline, closed)
	want := map[string]Verdict{
		"load phase": holding, "peak device memory": regressed, lengthFirstMetric(short): holding, lengthPeakMetric(short): holding,
		warmFirstMetric: holding, warmRateMetric: holding, "failed share of attempts": holding, "accuracy": holding, "transitions": holding,
	}
	if got := slices.Sorted(maps.Keys(judged)); !slices.Equal(got, slices.Sorted(maps.Keys(want))) {
		t.Fatalf("the baseline's measured cells = %v, want %v", got, slices.Sorted(maps.Keys(want)))
	}
	for name, verdict := range want {
		if got := judged[name]; got.Verdict != verdict {
			t.Errorf("the close's %s against a baseline its run measured five times = %q (%s), want %q", name, got.Verdict, got.Why, verdict)
		}
	}
	if why := judged["peak device memory"].Why; !strings.Contains(why, "+508, +0.0%, allowed 0;") {
		t.Errorf("the close's peak 508 bytes above five that repeat is filed as %q, want it allowed 0", why)
	}

	// A recipe its run measured once is judged by nothing, and says it has one attempt of its own.
	measure(once, 1412, 300, 40, 2000, peak)
	onceBaseline := published(once)
	measure(once, 1450, 320, 41, 2005, peak)
	for name, compared := range verdicts(onceBaseline, published(once)) {
		repeated := !strings.Contains("failed share of attempts accuracy transitions", name)
		if repeated && (compared.Verdict != Unknown || !strings.Contains(compared.Why, "1 earlier readings on its contract and 1 attempts of its own")) {
			t.Errorf("the close's %s against a baseline measured once = %q (%s), want %q for its one attempt of its own", name, compared.Verdict, compared.Why, Unknown)
		}
	}

	// A step that stays: two runs at 1600 ms after the close. The first leaves the median at 1450, the second moves it.
	measure(served, 1600, 302, 40, 2000, peak+508)
	slower := published(served)
	if got := verdicts(baseline, closed, slower)["load phase"]; got.Verdict != holding {
		t.Errorf("one run at 1600 ms after the close = %q (%s), want %q: one slow attempt of three is not yet a step", got.Verdict, got.Why, holding)
	}
	measure(served, 1600, 302, 40, 2000, peak+508)
	if got := verdicts(baseline, closed, slower, published(served))["load phase"]; got.Verdict != regressed {
		t.Errorf("a second run at 1600 ms after the close = %q (%s), want %q: a step that stays is a decline, one run late", got.Verdict, got.Why, regressed)
	}
}
