package scorecard

import (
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

// TestAReadingIsItsOwnRunsMedian holds a serving timing to the attempts its own run took: those that ran the code the
// newest one ran (Cell.CodeCommit), so a reading is of the code it names and a step between two runs shows in the later
// one, never one run late as when it read the newest three across runs.
//   - A run that measures a recipe five times, as one does under a new environment, reads the median of all five: its
//     load reads 1404 ms of 1400, 1404, 1402, 1430 and 1428 ms, not 1428 of the newest three; its warm request's first
//     output and a fresh 4K prompt's first output read the median of their five, 42 and 310 ms. The cell names the code
//     and the attempt its value is.
//   - What a cell's own repeats hold (Cell.Repeats), which say how far an attempt moves, spans runs: after a run at
//     other code measures it three times, its load's repeats are the three and the five before them, newest first.
//   - A training session, which a run takes once, reads that one: a session's load of 6000 ms after five of 4990 to
//     5050 at other code is a decline from 5000 allowed 320 in the run that took it, where the newest three across runs
//     read 5020 and held. A slower load in a run of three, at 1600, 1610 and 1590 ms, is a decline in that run.
//   - A run at the code of the one before it continues that run: a fourth measurement at the same code reads the median
//     of the four.
func TestAReadingIsItsOwnRunsMedian(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "own-run-model")
	named := testutil.ArtifactID(t, artifact.KindEvidence, "own-run-environment")
	served, session := testutil.ArtifactID(t, artifact.KindRecipe, "own-run-served"), testutil.ArtifactID(t, artifact.KindRecipe, "own-run-session")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "own-run/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: named}, {ID: served}, {ID: session}}}); err != nil {
		t.Fatal(err)
	}
	baseline, closing := strings.Repeat("b", 40), strings.Repeat("c", 40)
	short := evaluation.PromptLengths[0]
	ms := func(value float64) uint64 { return uint64(value * float64(time.Millisecond)) }
	started := int64(0)
	commit := func(attempt runrecord.ServingObservation) artifact.ID {
		t.Helper()
		started++
		attempt.Model, attempt.Environment, attempt.Outcome, attempt.StartedUnixNS = model, named, runrecord.OutcomeSucceeded, started
		observation := testcheck.Must(runrecord.NewServingObservation(attempt))(t)
		if _, err := store.Commit(ctx, testcheck.Must(observation.Batch("own-run/"+observation.ID.String()))(t)); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	// measure commits one measurement of the served recipe at code, oldest first, as cmd/recipe takes one: its request
	// on a fresh load, a 4K prompt and the warm request on the model it loaded. It returns the fresh load's attempt.
	measure := func(code string, load, first4K, warmFirst float64) artifact.ID {
		t.Helper()
		fresh := commit(runrecord.ServingObservation{
			Recipe: served, Task: recipe.TaskInference, CodeCommit: code, MeasuredNS: ms(load + 20), Usage: runrecord.ServingUsage{InputTokens: 5, OutputTokens: 3},
			Phases:   []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: ms(load)}, {Phase: runrecord.PhaseDecode, DurationNS: ms(10)}},
			Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: ms(10)}},
		})
		commit(runrecord.ServingObservation{
			Recipe: served, Task: recipe.TaskInference, CodeCommit: code, SessionReused: true, MeasuredNS: ms(first4K + 100), Usage: runrecord.ServingUsage{InputTokens: uint64(short), OutputTokens: 24},
			Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: ms(first4K)}},
		})
		commit(runrecord.ServingObservation{
			Recipe: served, Task: recipe.TaskInference, CodeCommit: code, SessionReused: true, MeasuredNS: ms(warmFirst + 2000), Usage: runrecord.ServingUsage{InputTokens: 256, OutputTokens: 128},
			Phases:   []runrecord.PhaseMetric{{Phase: runrecord.PhaseDecode, DurationNS: ms(2000)}},
			Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: ms(warmFirst)}},
		})
		return fresh
	}
	train := func(code string, load float64) {
		t.Helper()
		commit(runrecord.ServingObservation{
			Recipe: session, Task: recipe.TaskTraining, CodeCommit: code, MeasuredNS: ms(load + 80000),
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: ms(load)}},
		})
	}
	// row is a recipe's row as a scorecard built now reads it.
	row := func(recipeID artifact.ID, task recipe.Task) Row {
		t.Helper()
		observed := testcheck.Must(servingByRecipe(ctx, store, onMachine{named: true}))(t)[recipeID]
		var none evaluation.BenchmarkSummary
		return Row{Model: model, Name: "own-run", Task: task, Recipe: recipeID, Cells: map[metric.Name]Cell{
			metric.Load: loadCell(none, false, observed), metric.FirstOutput: firstOutputCell(task, none, false, observed),
		}, Lengths: lengthCells(task, observed)}
	}
	// load is how a record published after the earlier ones judges a row's load against them.
	load := func(earlier []Row, now Row) Comparison {
		t.Helper()
		var records []Record
		for _, one := range earlier {
			records = append(records, Record{Rows: []Row{one}})
		}
		reference := Reference(History{records: append(records, Record{Rows: []Row{now}})})
		then := reference.Rows[0].Cells[metric.Load]
		verdict, why := holds(metric.Load, then, now.Cells[metric.Load])
		return Comparison{Verdict: verdict, Why: why, Then: then, Now: now.Cells[metric.Load]}
	}

	// The baseline's run measures the served recipe five times and the session five times.
	var fresh []artifact.ID
	for _, attempt := range []struct{ load, first4K, warmFirst float64 }{{1400, 300, 40}, {1404, 310, 42}, {1402, 295, 39}, {1430, 330, 47}, {1428, 325, 46}} {
		fresh = append(fresh, measure(baseline, attempt.load, attempt.first4K, attempt.warmFirst))
	}
	for _, ms := range []float64{5000, 5050, 4990, 5020, 5010} {
		train(baseline, ms)
	}
	base := row(served, recipe.TaskInference)
	if got := base.Cells[metric.Load]; got.Value != 1404 || got.Source != fresh[1] || got.CodeCommit != baseline {
		t.Errorf("the load of a run's five measurements = %v from %s at %q, want 1404, their median, from %s at %q: the newest three's median is 1428", got.Value, got.Source, got.CodeCommit, fresh[1], baseline)
	}
	if got := base.Cells[metric.FirstOutput]; got.Contract.Metric != warmFirstMetric || got.Value != 42 {
		t.Errorf("the warm request's first output of a run's five = %v on %q, want 42, their median", got.Value, got.Contract.Metric)
	}
	if at := slices.IndexFunc(base.Lengths, func(cell Cell) bool { return cell.Contract.Metric == lengthFirstMetric(short) }); at < 0 || base.Lengths[at].Value != 310 {
		t.Errorf("a 4K prompt's first output of a run's five = %+v, want 310, their median", base.Lengths)
	}
	trained := row(session, recipe.TaskTraining)

	// The close's run measures the served recipe three times, slower, and the session once, slower.
	for _, load := range []float64{1600, 1610, 1590} {
		measure(closing, load, 300, 40)
	}
	train(closing, 6000)
	closed := row(served, recipe.TaskInference)
	if got := closed.Cells[metric.Load].Repeats; !slices.Equal(got, []float64{1590, 1610, 1600, 1428, 1430, 1402, 1404, 1400}) {
		t.Errorf("the load's repeats after a run at other code = %v, want this run's three and the five before them, newest first", got)
	}
	if got := load([]Row{base}, closed); got.Now.Value != 1600 || got.Verdict != regressed {
		t.Errorf("a run's loads of 1600, 1610 and 1590 ms after five of 1400 to 1430 = %v: %q (%s), want 1600 and %q in that run", got.Now.Value, got.Verdict, got.Why, regressed)
	}
	if got := load([]Row{trained}, row(session, recipe.TaskTraining)); got.Now.Value != 6000 || got.Verdict != regressed || !strings.Contains(got.Why, "allowed 320") {
		t.Errorf("a session's load of 6000 ms in its own run after five of 4990 to 5050 = %v: %q (%s), want 6000 and %q from 5000 allowed 320, in the run that took it", got.Now.Value, got.Verdict, got.Why, regressed)
	}

	// A fourth measurement at the close's code continues its run.
	measure(closing, 1580, 300, 40)
	if got := row(served, recipe.TaskInference).Cells[metric.Load]; got.Value != (1590+1600)/2 {
		t.Errorf("four measurements at one code = %v, want %v, the median of the four", got.Value, (1590+1600)/2)
	}
}
