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
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAContendedAttemptGivesTheScorecardNoReading preserves quiet evidence and
// failed-attempt accounting while excluding exact successful producer IDs.
// Unrelated observations arrive before admission, during work and after it.
// A measured observation declared bare before quiet evidence is filled later;
// its original descriptor order must not hide it. Replaying the exclusions is
// idempotent, and an empty identity list records nothing. The quiet attempts are
// an earlier run's and the contended ones this run's, whose reading they are
// until they are set aside, and then its one quiet attempt is.
func TestAContendedAttemptGivesTheScorecardNoReading(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "contended-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "contended-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "contended-recipe")
	other := testutil.ArtifactID(t, artifact.KindRecipe, "unrelated-recipe")
	producer := served
	// code is what the attempts committed now ran: the earlier run's, then this one's.
	code := strings.Repeat("e", 40)
	if _, err := store.Commit(ctx, artifact.Batch{Key: "contended/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: served}, {ID: other}}}); err != nil {
		t.Fatal(err)
	}
	const millisecond = uint64(time.Millisecond)
	started := int64(0)
	var deferred artifact.Batch
	deferContent := false
	// attempt commits one serving attempt of the recipe, newer than every one before it: a success
	// that timed its load and took so many milliseconds to its first output, or, given none, a failure.
	attempt := func(prefill uint64) artifact.ID {
		t.Helper()
		started++
		observation := runrecord.ServingObservation{
			Model: model, Recipe: producer, Environment: environment, Task: recipe.TaskInference, CodeCommit: code,
			Outcome: runrecord.OutcomeFailed, Failure: "device-lost", StartedUnixNS: started, MeasuredNS: millisecond,
		}
		if prefill != 0 {
			observation.Outcome, observation.Failure, observation.MeasuredNS = runrecord.OutcomeSucceeded, "", prefill*millisecond
			observation.Hardware = []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: prefill * millisecond}}
			observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: millisecond}}
		}
		observation = testcheck.Must(runrecord.NewServingObservation(observation))(t)
		batch := testcheck.Must(observation.Batch("contended/" + observation.ID.String()))(t)
		if deferContent {
			deferred = batch
			batch = artifact.Batch{Key: "bare/" + observation.ID.String(), Artifacts: []artifact.Descriptor{{ID: observation.ID}}}
		}
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	// read is the recipe's first-output cell and its count of failures, as the scorecard reads them now.
	read := func() (Cell, int) {
		t.Helper()
		summaries, err := servingByRecipe(ctx, store, onMachine{environment: true})
		if err != nil || summaries[served] == nil {
			t.Fatalf("the recipe's attempts read as %v (%v)", summaries[served], err)
		}
		return firstOutputCell(recipe.TaskInference, evaluation.BenchmarkSummary{}, false, summaries[served]), summaries[served].failures
	}

	deferContent = true
	late := attempt(975)
	deferContent = false
	quiet := []artifact.ID{attempt(100), attempt(100), attempt(100)}
	waiting := attempt(100)
	code = strings.Repeat("a", 40)
	slow := attempt(900)
	concurrent := attempt(100)
	slower := attempt(950)
	failed := attempt(0)
	if cell, failures := read(); cell.Value != 900 || failures != 1 {
		t.Fatalf("before anything is set aside the cell reads %v ms with %d failures, want 900, the median of this run's 950, 900 and 100, and the one failure", cell.Value, failures)
	}

	producer = other
	after := attempt(100)
	producer = served
	if _, err := store.Commit(ctx, deferred); err != nil {
		t.Fatal(err)
	}
	quiet = append(quiet, waiting, concurrent, after)
	attempts := []artifact.ID{slow, slower, late, failed}
	competing := []string{"compile.exe", "go.exe"}
	if recorded, err := SetAsideContended(ctx, store, attempts, nil); err == nil || !strings.Contains(err.Error(), "invalid contended reading") {
		t.Fatalf("a record that names no competing work answered (%d, %v), want it refused", recorded, err)
	}
	if recorded, err := SetAsideContended(ctx, store, attempts, competing); err != nil || recorded != 3 {
		t.Errorf("setting aside the exact measured attempts recorded %d (%v), want the three measured successes and not the failure", recorded, err)
	}
	cell, failures := read()
	if cell.Value != 100 || failures != 1 {
		t.Fatalf("with the contended attempts set aside the cell reads %v ms with %d failures, want 100 from this run's quiet attempt and the failure still counted", cell.Value, failures)
	}
	if named := cell.Source; named == slower || !slices.Contains(quiet, named) {
		t.Fatalf("the cell names the attempt %s, want one of the quiet attempts %v", named, quiet)
	}
	if aside, err := judgedAside(ctx, store, slower); err != nil || !aside {
		t.Fatalf("the slower contended attempt reads as set aside: %v (%v), want true", aside, err)
	}
	if aside, err := judgedAside(ctx, store, quiet[0]); err != nil || aside {
		t.Fatalf("a quiet attempt reads as set aside: %v (%v), want false", aside, err)
	}

	for _, id := range append(slices.Clone(quiet), attempts...) {
		aside, err := judgedAside(ctx, store, id)
		want := slices.Contains(attempts, id) && id != failed
		if err != nil || aside != want {
			t.Errorf("attempt %s set aside = %t (%v), want %t", id, aside, err, want)
		}
	}

	if recorded, err := SetAsideContended(ctx, store, attempts, competing); err != nil || recorded != 3 {
		t.Fatalf("setting the same attempts aside again recorded %d (%v), want the same three and no failure", recorded, err)
	}
	if again, _ := read(); again.Value != cell.Value || again.Source != cell.Source {
		t.Fatalf("after the second setting aside the cell reads %v ms from %s, want it unchanged", again.Value, again.Source)
	}
	if recorded, err := SetAsideContended(ctx, store, nil, competing); err != nil || recorded != 0 {
		t.Fatalf("an empty attempt list recorded %d (%v), want none", recorded, err)
	}
}

// TestTheObservationsAContendedMeasurementPublishedAfterItAreSetAside holds the repair of the measurements that handed
// off their first attempt alone (SQA-739): an attempt set aside as measured beside other work gives its record to the
// observations its measurement published after it on the model it loaded. They are the observations of its recipe,
// introduced before the recipe's next load, that reused its session and started once it had ended: another recipe's
// reading, a user's request served between them, a reading started before the attempt ended and the next measurement's
// reading keep their timings. Every record is read before any is written: an attempt no record sets aside, a reading
// that timed no load and a contended attempt whose measurement published nothing after it are each refused with nothing
// written. A repeat records nothing new.
func TestTheObservationsAContendedMeasurementPublishedAfterItAreSetAside(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "measured-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "measured-environment")
	measured := testutil.ArtifactID(t, artifact.KindRecipe, "measured-recipe")
	other := testutil.ArtifactID(t, artifact.KindRecipe, "other-recipe")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "siblings/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: measured}, {ID: other}}}); err != nil {
		t.Fatal(err)
	}
	took := time.Millisecond
	clock := int64(0)
	// attempt publishes a success of the recipe that took a millisecond and started at started: one that loaded the
	// model, one timed again on the model it had loaded, or, neither, a request made on a model already served.
	attempt := func(served artifact.ID, started int64, loaded, reused bool) artifact.ID {
		t.Helper()
		observation := runrecord.ServingObservation{
			Model: model, Recipe: served, Environment: environment, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(took), SessionReused: reused,
		}
		if loaded {
			observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(took)}}
		}
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
	}
	// next is when an attempt starts that begins once the one before it ended.
	next := func() int64 {
		clock += int64(took)
		return clock
	}
	began := next()
	contended := attempt(measured, began, true, false)
	otherReading := attempt(other, next(), false, true)
	first := attempt(measured, next(), false, true)
	user := attempt(measured, next(), false, false)
	before := attempt(measured, began, false, true)
	second := attempt(measured, next(), false, true)
	nextMeasurement := attempt(measured, next(), true, false)
	nextReading := attempt(measured, next(), false, true)
	lonely := attempt(other, next(), true, false)
	competing := []string{"compile", "go"}
	if recorded, err := SetAsideContended(ctx, store, []artifact.ID{contended, lonely}, competing); err != nil || recorded != 2 {
		t.Fatalf("setting the measurements' first attempts aside recorded %d (%v), want both", recorded, err)
	}
	_, head := store.Head()
	for _, refused := range []struct {
		attempts []artifact.ID
		want     string
	}{
		{[]artifact.ID{contended, nextMeasurement}, "no record says " + nextMeasurement.String() + " was measured beside other work"},
		{[]artifact.ID{first}, first.String() + " timed no load"},
		{[]artifact.ID{contended, lonely}, "no observation " + lonely.String() + "'s measurement published after it is found"},
	} {
		if aside, err := SetAsideSiblings(ctx, store, refused.attempts); err == nil || !strings.Contains(err.Error(), refused.want) || aside != nil {
			t.Errorf("setting aside the siblings of %v answered %v (%v), want it refused: %s", refused.attempts, aside, err, refused.want)
		}
		if _, after := store.Head(); after != head {
			t.Fatalf("a refused repair of %v moved the store from %d to %d, want nothing written", refused.attempts, head, after)
		}
	}
	want := []ContendedSiblings{{Attempt: contended, Competing: competing, Observations: []artifact.ID{first, second}}}
	for repeat := range 2 {
		aside, err := SetAsideSiblings(ctx, store, []artifact.ID{contended})
		if err != nil || !slices.EqualFunc(aside, want, func(got, want ContendedSiblings) bool {
			return got.Attempt == want.Attempt && slices.Equal(got.Competing, want.Competing) && slices.Equal(got.Observations, want.Observations)
		}) {
			t.Fatalf("setting aside the siblings of %s answered %+v (%v), want %+v", contended, aside, err, want)
		}
		for _, id := range []artifact.ID{first, second, otherReading, user, before, nextMeasurement, nextReading} {
			if aside, err := judgedAside(ctx, store, id); err != nil || aside != (id == first || id == second) {
				t.Errorf("observation %s set aside = %t (%v), want %t", id, aside, err, id == first || id == second)
			}
		}
		_, after := store.Head()
		if repeat == 1 && after != head {
			t.Fatalf("a repeated repair moved the store from %d to %d, want nothing new recorded", head, after)
		}
		head = after
	}
}
