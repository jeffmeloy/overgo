package scorecard

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/runrecordtest"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestASetAsideReadingIsNoReference holds a comparison to the store's judgement of the readings it compares with
// (set-aside-references): a reading whose attempt the store set aside after its record was published neither stands as
// the baseline nor enters the window an allowance is read from. d0d0199's Qwen3.5-4B peak memory at 4096 tokens read
// 9762234880 bytes beside other work, between readings of 9905024640, and was set aside once its record was published
// (SQA-739). It stood as the baseline of two false declines, and the next publication would have allowed the cell 571 MB,
// eight times the median move it made.
func TestASetAsideReadingIsNoReference(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "set-aside-model")
	steady := testutil.ArtifactID(t, artifact.KindModel, "steady-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "set-aside-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "set-aside-recipe")
	// attempt commits a serving attempt of the model that succeeded and timed its load, newer than every one before it.
	attempt := runrecordtest.ServingAttempts(t, store, served, environment, model, steady)
	const quiet, contended, steadyPeak, prompt = 9905024640, 9762234880, 5000000000, 4096
	// rows are a record's two rows: the model's peak memory, a gap where own is zero, and its peak at the prompt, each
	// read from an attempt of its own, and the steady model's peak.
	rows := func(own, length float64) (sources []artifact.ID, read []Row) {
		cells := map[metric.Name]Cell{metric.PeakMemory: gap("not read")}
		sources = []artifact.ID{attempt(model), attempt(model)}
		if own != 0 {
			cells[metric.PeakMemory] = Cell{Value: own, Unit: "bytes", Source: sources[0], Environment: environment, Contract: Contract{Metric: "peak device memory", Origin: originServing, Scope: served}}
		}
		lengths := []Cell{{Value: length, Unit: "bytes", Source: sources[1], Environment: environment, Prompt: prompt, Contract: Contract{Metric: lengthPeakMetric(prompt), Origin: originServing, Scope: served}}}
		steadyCell := Cell{Value: steadyPeak, Unit: "bytes", Source: attempt(steady), Environment: environment, Contract: Contract{Metric: "peak device memory", Origin: originServing, Scope: served}}
		return sources, []Row{
			{Model: model, Name: "Qwen3.5-4B", Task: recipe.TaskInference, Cells: cells, Lengths: lengths},
			{Model: steady, Name: "steady", Task: recipe.TaskInference, Cells: map[metric.Name]Cell{metric.PeakMemory: steadyCell}},
		}
	}
	// The model's peak reads quiet in the fourth record and beside other work in the fifth; its peak at the prompt reads
	// quiet in each but the fourth, read beside other work. The steady model's peak reads the same in all five, the
	// column's one judged cell, which allows nothing and lends a young peak no share of it.
	var records []Record
	var aside []artifact.ID
	for index, read := range [][2]float64{{0, quiet}, {0, quiet}, {0, quiet}, {quiet, contended}, {contended, quiet}} {
		sources, published := rows(read[0], read[1])
		for at, value := range read {
			if value == contended {
				aside = append(aside, sources[at])
			}
		}
		records = append(records, Record{Commit: fmt.Sprint("reading ", index), Rows: published})
	}
	testcheck.Must(SetAsideContended(ctx, store, aside, []string{"go.exe"}))(t)
	_, next := rows(quiet, quiet)
	current := Record{Commit: "next", Rows: next}

	history := testcheck.Must(judgedHistory(ctx, store, append(slices.Clone(records), current)))(t)
	if published := records[len(records)-1].Rows[0].Cells[metric.PeakMemory]; published.Value != contended {
		t.Fatalf("judging the records changed the published record's reading to %+v, want it as published", published)
	}
	reference := Reference(history)
	if reference == nil || len(reference.Rows) == 0 || reference.Rows[0].Model != model {
		t.Fatalf("the reference is %+v, want the model's row first", reference)
	}
	if baseline := reference.Rows[0].Cells[metric.PeakMemory]; slices.Contains(aside, baseline.Source) || baseline.Value != quiet {
		t.Errorf("the peak memory's baseline is %.0f bytes from %s, set aside %t; want the quiet %d bytes read before it",
			baseline.Value, baseline.Source, slices.Contains(aside, baseline.Source), int64(quiet))
	}
	if filed := slices.DeleteFunc(current.Gaps(reference), func(gap Gap) bool { return gap.Kind != metric.Regressed }); len(filed) != 0 {
		t.Errorf("a quiet reading at the quiet level filed %d decline(s), against the set-aside reading: %+v", len(filed), filed)
	}
	lengths := reference.Rows[0].LengthCells(metric.PeakMemory)
	if len(lengths) != 1 {
		t.Fatalf("the reference reads the peak at %d tokens as %+v, want one cell", prompt, lengths)
	}
	// The four quiet readings, all of one value, move nothing, and are too few to judge the cell, which is Unknown and
	// takes no share from the steady model's. With the contended reading among them the five would judge it: the median
	// of their four moves is half of 142789760 bytes, and eight times it 571159040.
	if at := lengths[0]; at.allowed != 0 || at.Value != quiet || !strings.Contains(at.unjudged, "4 earlier readings") {
		t.Errorf("the peak at %d tokens holds %.0f bytes and is allowed %.0f (%s); want the quiet %d, unknown for its four quiet readings",
			prompt, at.Value, at.allowed, cmp.Or(at.unjudged, "judged by its own readings"), int64(quiet))
	}
}

// TestSetAsideInvalidatesEveryAffectedMedian holds a published serving reading to every attempt it was read from
// (SQA-777): a timing is the median of its run's attempts but names one of them (Cell.Source), so a record that named
// only that one kept a median the store had since taken an attempt out of. A run of 10 and 90 ms published 50 ms, and
// with the 90 ms attempt set aside the history still read 50 where a live Build reads 10. A cell now names each of its
// attempts (Cell.RepeatSources), and a reopened history reads it again from those the store has not set aside, as
// Build does: its value, its repeats and what Reference computes from them agree with a live Build's, and a cell none
// of whose run's attempts survives is a gap that says so. A record published before cells named their attempts cannot
// be read again: its single-attempt reading stays a reference, and its median sets no allowance and judges nothing.
func TestSetAsideInvalidatesEveryAffectedMedian(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "median-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "median-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "median-recipe")
	const millisecond, megabyte = uint64(time.Millisecond), uint64(1 << 20)
	// measured commits one run's attempts, oldest first, each timing its load, its prefill at the given milliseconds
	// and its peak at as many megabytes, and returns the store and the attempts, oldest first.
	measured := func(t *testing.T, prefills ...uint64) (*overgodb.Store, []artifact.ID) {
		store := overgodbtest.Open(t, t.TempDir())
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "median/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: served}}}))(t)
		var attempts []artifact.ID
		for index, prefill := range prefills {
			observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
				Model: model, Recipe: served, Environment: environment, Task: recipe.TaskInference, CodeCommit: strings.Repeat("a", 40),
				Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: int64(index + 1), MeasuredNS: prefill * millisecond,
				Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: prefill * millisecond, DevicePeakBytes: prefill * megabyte}},
				Phases:   []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: millisecond}},
			}))(t)
			testcheck.Must(store.Commit(t.Context(), testcheck.Must(observation.Batch("median/"+observation.ID.String()))(t)))(t)
			attempts = append(attempts, observation.ID)
		}
		return store, attempts
	}
	// row is the model's row of cells, every other column a gap, as a record publishes it.
	row := func(cells map[metric.Name]Cell) []Row {
		for _, column := range metric.Columns {
			if _, read := cells[column]; !read {
				cells[column] = gap("not read")
			}
		}
		return []Row{{Model: model, Name: "median", Task: recipe.TaskInference, Cells: cells}}
	}
	// live is the record Build reads from the store now: the row's first output and peak memory.
	live := func(t *testing.T, store *overgodb.Store) Record {
		summaries := testcheck.Must(servingByRecipe(t.Context(), store, onMachine{environment: true}))(t)
		return Record{Commit: "live", Rows: row(map[metric.Name]Cell{
			metric.FirstOutput: firstOutputCell(recipe.TaskInference, evaluation.BenchmarkSummary{}, false, summaries[served]),
			metric.PeakMemory:  peakMemoryCell(evaluation.BenchmarkSummary{}, false, summaries[served]),
		})}
	}
	// reopened publishes what Build reads, sets the attempts at aside aside, and returns the history reopened from the
	// published records and the record a live Build reads after.
	reopened := func(t *testing.T, store *overgodb.Store, attempts []artifact.ID, aside ...int) (History, Record) {
		directory := t.TempDir()
		testcheck.Must(Publish(directory, time.Unix(1, 0), live(t, store)))(t)
		var out []artifact.ID
		for _, at := range aside {
			out = append(out, attempts[at])
		}
		testcheck.Must(SetAsideContended(t.Context(), store, out, []string{"go.exe"}))(t)
		return testcheck.Must(ReadHistory(t.Context(), store, directory))(t), live(t, store)
	}
	newestCell := func(t *testing.T, history History, column metric.Name) Cell {
		newest, found := history.Newest()
		if !found || len(newest.Rows) != 1 {
			t.Fatalf("the reopened history's newest record is %+v, want the one published", newest)
		}
		return newest.Rows[0].Cells[column]
	}

	for _, test := range []struct {
		name      string
		aside     int
		surviving float64
	}{
		{"a constituent other than the one it names", 0, 10},
		{"the constituent it names", 1, 90},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			store, attempts := measured(t, 90, 10)
			published := live(t, store).Rows[0].Cells[metric.FirstOutput]
			if published.Value != 50 || published.Source != attempts[1] {
				t.Fatalf("the run of 90 and 10 ms publishes %v ms named %s, want their median 50 named by the newer %s", published.Value, published.Source, attempts[1])
			}
			if named := attempts[test.aside] == published.Source; named != (test.aside == 1) {
				t.Fatalf("the attempt set aside is the one the cell names: %t, want %t", named, test.aside == 1)
			}
			history, now := reopened(t, store, attempts, test.aside)
			for _, column := range []metric.Name{metric.FirstOutput, metric.PeakMemory} {
				judged, built := newestCell(t, history, column), now.Rows[0].Cells[column]
				if judged.Value != built.Value || judged.Source != built.Source || judged.Spread != built.Spread {
					t.Errorf("%s: the reopened history reads %v from %s (spread %v), a live Build %v from %s (spread %v)",
						column, judged.Value, judged.Source, judged.Spread, built.Value, built.Source, built.Spread)
				}
				if judged.Source == attempts[test.aside] || len(judged.Repeats) != 1 || !slices.Equal(judged.Repeats, built.Repeats) {
					t.Errorf("%s: the reopened history's repeats are %v, read from %s, want the live Build's %v without the attempt set aside",
						column, judged.Repeats, judged.Source, built.Repeats)
				}
			}
			if cell := newestCell(t, history, metric.FirstOutput); cell.Value != test.surviving {
				t.Errorf("the reopened first output reads %v ms, want the surviving %v", cell.Value, test.surviving)
			}
		})
	}

	t.Run("every constituent set aside", func(t *testing.T) {
		t.Parallel()
		store, attempts := measured(t, 90, 10)
		history, _ := reopened(t, store, attempts, 0, 1)
		for _, column := range []metric.Name{metric.FirstOutput, metric.PeakMemory} {
			if cell := newestCell(t, history, column); cell.Measured() || !strings.Contains(cell.Reason, "set aside since it was published") {
				t.Errorf("%s with every attempt of its run set aside reads %+v, want a gap that says they were set aside", column, cell)
			}
		}
	})

	t.Run("repeats and allowance", func(t *testing.T) {
		t.Parallel()
		// Six attempts of one run, the third read beside other work: Reference judges the cell by its own repeats,
		// five or more, and the reopened history's must be the live Build's, without the contended one.
		store, attempts := measured(t, 10, 12, 400, 11, 13, 10)
		history, now := reopened(t, store, attempts, 2)
		judged := Reference(history.Then(Record{Commit: "next"}))
		built := Reference(History{records: []Record{now, {Commit: "next"}}})
		if judged == nil || built == nil {
			t.Fatal("no reference from one earlier record")
		}
		for _, column := range []metric.Name{metric.FirstOutput, metric.PeakMemory} {
			from, want := judged.Rows[0].Cells[column], built.Rows[0].Cells[column]
			if slices.Contains(from.Repeats, 400) || slices.Contains(from.Repeats, float64(400*megabyte)) || len(from.Repeats) != 5 {
				t.Errorf("%s: the reference's repeats are %v, want the five not set aside", column, from.Repeats)
			}
			if from.Value != want.Value || from.allowed != want.allowed || from.unjudged != want.unjudged {
				t.Errorf("%s: the reopened reference holds %v allowed %v (%s), a live Build's %v allowed %v (%s)",
					column, from.Value, from.allowed, from.unjudged, want.Value, want.allowed, want.unjudged)
			}
		}
	})

	t.Run("a record from before cells named their attempts", func(t *testing.T) {
		t.Parallel()
		store := overgodbtest.Open(t, t.TempDir())
		attempt := runrecordtest.ServingAttempts(t, store, served, environment, model)
		directory := t.TempDir()
		// Five records of a single-attempt load and a median first output, each as an older record published them:
		// one attempt named, none of the repeats.
		for index, value := range []float64{100, 101, 100, 101, 100} {
			cells := map[metric.Name]Cell{
				metric.Load:        {Value: value, Unit: "ms", Source: attempt(model), Environment: environment, Contract: Contract{Metric: "load phase", Origin: originServing, Scope: served}},
				metric.FirstOutput: {Value: value, Spread: 0.1, Unit: "ms", Source: attempt(model), Environment: environment, Contract: Contract{Metric: "time to prefill", Origin: originServing, Scope: served}},
			}
			testcheck.Must(Publish(directory, time.Unix(int64(index+1), 0), Record{Commit: fmt.Sprint("legacy ", index), Rows: row(cells)}))(t)
		}
		history := testcheck.Must(ReadHistory(t.Context(), store, directory))(t)
		next := Record{Commit: "next", Rows: row(map[metric.Name]Cell{
			metric.Load:        {Value: 300, Unit: "ms", Source: attempt(model), Environment: environment, Contract: Contract{Metric: "load phase", Origin: originServing, Scope: served}},
			metric.FirstOutput: {Value: 300, Unit: "ms", Source: attempt(model), Environment: environment, Contract: Contract{Metric: "time to prefill", Origin: originServing, Scope: served}},
		})}
		reference := Reference(history.Then(next))
		if reference == nil {
			t.Fatal("no reference from five earlier records")
		}
		if verdict, why := holds(metric.Load, reference.Rows[0].Cells[metric.Load], next.Rows[0].Cells[metric.Load]); verdict != regressed {
			t.Errorf("a load of 300 ms against five single-attempt readings of about 100 is %v (%s), want a decline", verdict, why)
		}
		first := reference.Rows[0].Cells[metric.FirstOutput]
		if readings := readingsOf(history.records, next.Rows[0], next.Rows[0].Cells[metric.FirstOutput], func(row Row) Cell { return row.Cells[metric.FirstOutput] }, func(Cell) bool { return true }); len(readings) != 0 {
			t.Errorf("the unnamed medians give %d earlier readings, want none: their attempts are not named", len(readings))
		}
		if first.allowed != 0 {
			t.Errorf("an unnamed median's reference is allowed %v, want nothing", first.allowed)
		}
		if verdict, why := holds(metric.FirstOutput, first, next.Rows[0].Cells[metric.FirstOutput]); verdict != Unknown || !strings.Contains(why, "does not name") {
			t.Errorf("a first output of 300 ms against unnamed medians of about 100 is %v (%s), want Unknown for attempts the store cannot judge", verdict, why)
		}
		if moves := Moves(history.Then(next)); slices.ContainsFunc(moves, func(move Move) bool { return move.Column == metric.FirstOutput && move.Kind != MoveUnknown }) {
			t.Errorf("an unnamed median judged a later first output: %+v", moves)
		}
	})
}

// TestARestorationTrialIsSetAsideFromItsCreation holds a restoration trial's serving attempts out of the live scorecard
// from the moment they exist (restoration-evidence/admission): a historical arm publishes its attempts as any run does
// and cannot be told otherwise, so its run claims the trial first. While the claim is open, an attempt of the claimed
// cell by the claimed commit introduced after it is set aside, by identity and in the scorecard's own read, whether or
// not any process lives to set it aside by name; one made before the claim, one of another commit and one of another
// recipe stay live. A second claim of the same cell is refused while the first is open. Closing it, as a run does when
// its trial ends and a resumed run does for the trial a crash left, sets aside by name every attempt it held, though
// nothing handed one off, and frees the cell: an attempt made after stays live. Closing it again changes nothing.
func TestARestorationTrialIsSetAsideFromItsCreation(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "claimed model")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "claimed recipe")
	other := testutil.ArtifactID(t, artifact.KindRecipe, "another recipe")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "claimed environment")
	protocol := testutil.ArtifactID(t, artifact.KindEvidence, "claimed protocol")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "claim/authorities",
		Artifacts: []artifact.Descriptor{{ID: model}, {ID: served}, {ID: other}, {ID: environment}, {ID: protocol}}}))(t)
	historical, current := strings.Repeat("a", 40), strings.Repeat("c", 40)
	started := int64(0)
	attempt := func(recipeID artifact.ID, commit string) artifact.ID {
		t.Helper()
		started++
		observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{Model: model, Recipe: recipeID, Environment: environment,
			Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded, CodeCommit: commit, StartedUnixNS: started, MeasuredNS: uint64(time.Millisecond),
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}}}))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(observation.Batch("claim/"+observation.ID.String()))(t)))(t)
		return observation.ID
	}
	aside := func(id artifact.ID) bool {
		t.Helper()
		return testcheck.Must(judgedAside(ctx, store, id))(t)
	}
	before := attempt(served, historical)
	_, after := store.Head()
	trial := runrecord.RestorationClaim{Version: artifact.InitialDocumentVersion, Protocol: protocol, Arm: runrecord.ArmControl, Sequence: 1, Model: model, Recipe: served,
		Commit: historical, After: after}
	claim := testcheck.Must(runrecord.OpenRestorationClaim(ctx, store, trial))(t)
	again := trial
	again.Sequence = 3
	if _, err := runrecord.OpenRestorationClaim(ctx, store, again); err == nil {
		t.Fatal("a second claim of a cell whose claim is open was accepted")
	}
	held, otherCommit, otherRecipe := attempt(served, historical), attempt(served, current), attempt(other, historical)
	// The scorecard's own read counts the claimed recipe's attempts but the held one: the one before and another commit's.
	counted := 0
	if read := testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)[served]; read != nil {
		counted = read.attempts
	}
	if !aside(held) || counted != 2 || aside(before) || aside(otherCommit) || aside(otherRecipe) {
		t.Fatalf("with the claim open, set aside: held %t, before %t, another commit %t, another recipe %t, and the scorecard's read counts %d of the recipe's 3 attempts; want the held attempt alone, by identity and in the read",
			aside(held), aside(before), aside(otherCommit), aside(otherRecipe), counted)
	}
	if set := testcheck.Must(CloseControlClaim(ctx, store, claim))(t); set != 1 {
		t.Fatalf("closing the claim set aside %d attempts; want the one it held, handed off by nothing", set)
	}
	if _, open, err := runrecord.OpenRestorationClaimOf(ctx, store, model, served, historical); err != nil || open {
		t.Fatalf("after it was closed, the claim is open %t (%v)", open, err)
	}
	later := attempt(served, historical)
	if !testcheck.Must(recordedAside(ctx, store, held))(t) || aside(later) || aside(before) {
		t.Fatalf("after the close, set aside by name: held %t; live: later %t, before %t; want the held attempt aside by name and the others live",
			testcheck.Must(recordedAside(ctx, store, held))(t), !aside(later), !aside(before))
	}
	testcheck.Must(CloseControlClaim(ctx, store, claim))(t)
}

// judgedAside says whether a history judged now takes the serving attempt out of its reading (setAside): a reading from
// it alone stands as a gap.
func judgedAside(ctx context.Context, store *overgodb.Store, id artifact.ID) (bool, error) {
	reading := Cell{Value: 1, Unit: "bytes", Source: id, Contract: Contract{Metric: "peak device memory", Origin: originServing}}
	history, err := judgedHistory(ctx, store, []Record{{Rows: []Row{{Cells: map[metric.Name]Cell{metric.PeakMemory: reading}}}}})
	if err != nil {
		return false, err
	}
	newest, _ := history.Newest()
	return !newest.Rows[0].Cells[metric.PeakMemory].Measured(), nil
}
