package scorecard

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAnAttemptThatLostAReadingReadsUnknown holds a serving cell to what its attempts' records lost
// (runrecord.ServingObservation.Lost, implicit-invariants/census-results): an attempt that lost a hardware sample holds
// no peak, so its peak read low or gave way to a benchmark's, and one that names an earlier attempt whose record failed
// counts a failure share short of that attempt. A cell read from such an attempt is unknown, naming what it lost, and
// neither a low, a missing peak nor another source's value stands as it; the same attempt that lost nothing is read.
func TestAnAttemptThatLostAReadingReadsUnknown(t *testing.T) {
	t.Parallel()
	// read is the recipe's serving summary over one measured attempt that lost what lost names.
	read := func(name string, lost ...string) *servingSummary {
		t.Helper()
		ctx := t.Context()
		store := overgodbtest.Open(t, t.TempDir())
		model := testutil.ArtifactID(t, artifact.KindModel, name+" model")
		recipeID := testutil.ArtifactID(t, artifact.KindRecipe, name+" recipe")
		environment := testutil.ArtifactID(t, artifact.KindEvidence, name+" environment")
		testcheck.Must(store.Commit(ctx, artifact.Batch{Key: name + "/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: recipeID}, {ID: environment}}}))(t)
		observation := runrecord.ServingObservation{
			Model: model, Recipe: recipeID, Environment: environment, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: 1, MeasuredNS: 2_000_000, CodeCommit: "4444", Lost: lost,
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: 1_000_000}},
		}
		if len(lost) == 0 {
			observation.Resources.PeakDeviceBytes = 3 * gibibyte
		}
		published := testcheck.Must(runrecord.NewServingObservation(observation))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(published.Batch(name+"/attempt"))(t)))(t)
		// Even a pre-existing published value must be backed by the
		// attempt that actually ran this request.
		row := Row{Model: model, Recipe: recipeID, Task: observation.Task, Cells: map[metric.Name]Cell{
			metric.Load: {Source: published.ID, Value: 1, Environment: environment, CodeCommit: observation.CodeCommit,
				Contract: Contract{Origin: originServing, Metric: loadPhaseMetric, Scope: recipeID}},
		}}
		history := testcheck.Must(ReadHistory(ctx, store, t.TempDir()))(t)
		if _, err := history.Timing(row, false); (err == nil) != (len(lost) == 0) {
			t.Fatalf("closing timing with lost samples %v: %v", lost, err)
		}
		if _, err := history.Timing(row, true); err == nil {
			t.Fatal("a regular request supplied the missing user-size timing")
		}
		return testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)[recipeID]
	}
	benchmark := evaluation.BenchmarkSummary{PeakDeviceBytes: 5 * gibibyte, LoadMS: 7, Record: testutil.ArtifactID(t, artifact.KindEvidence, "lost benchmark")}
	cells := func(summary *servingSummary) map[string]Cell {
		return map[string]Cell{
			"peak device memory": peakMemoryCell(benchmark, true, summary),
			"load":               loadCell(benchmark, true, summary),
			"failed share":       failureCell(summary),
		}
	}
	for name, cell := range cells(read("whole")) {
		if !cell.Measured() || cell.Source == benchmark.Record {
			t.Errorf("an attempt that lost nothing reads its %s as %q from %s, want it read from the attempt", name, cell.Reason, cell.Source)
		}
	}
	const lostSample = "the prefill hardware sample, which the device did not give: fixture"
	for name, cell := range cells(read("sampled", lostSample)) {
		if cell.Measured() || !strings.HasPrefix(cell.Reason, "unknown, since ") || !strings.Contains(cell.Reason, lostSample) || cell.Value != 0 || cell.Source == benchmark.Record {
			t.Errorf("an attempt that lost its prefill sample reads its %s as %g from %s because %q; want it unknown, naming the lost sample", name, cell.Value, cell.Source, cell.Reason)
		}
	}
	const lostRecord = "a inference attempt before this one, whose record failed: fixture"
	if cell := failureCell(read("counted", lostRecord)); cell.Measured() || !strings.Contains(cell.Reason, lostRecord) {
		t.Errorf("a failure share over an attempt naming a lost record reads %g because %q; want it unknown, naming the lost record", cell.Value, cell.Reason)
	}
}
