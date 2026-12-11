package main

import (
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAReadingIsItsOwnRunsMedian holds the passes a measurement run makes over the timed cells it measured to what
// reads and judges them (scorecard.OwnAttempts): after the run's other cells, a pass at a time, so a cell's attempts
// are a pass apart and not back to back, it measures each again until the run has taken as many attempts of it as its
// reading is the median of, three, or one of a training session or of a request at a person's size, and its cells hold
// five attempts of their own under the environment, which judge them. A cell an earlier run at other code measured five
// times, and this run once, is measured twice more, since its reading is this run's attempts alone; one this run took
// three of is measured no more. A training session and a request at a person's size, which this run took once after
// five of an earlier run, are measured no more, and a training session new to the environment is measured four times
// more, as a cell this run took once is, and one it took three of twice more. A cell whose attempts no cell of its own
// reads is measured no more. One measured again beside other work, whose attempt is set aside, and one whose measuring
// again fails, are measured once more and then no more, the failure recorded as the cell's. A run with no store
// measures nothing again.
func TestAReadingIsItsOwnRunsMedian(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Create(t, t.TempDir())
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "own-run-model")
	recipes := map[string]artifact.ID{}
	authorities := []artifact.Descriptor{{ID: model}}
	names := []string{"new", "older", "steady", "taken", "session", "new session", "sized", "unread", "contended", "failing"}
	for _, name := range names {
		recipes[name] = testutil.ArtifactID(t, artifact.KindRecipe, "own-run-recipe-"+name)
		authorities = append(authorities, artifact.Descriptor{ID: recipes[name]})
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "own-run/authorities", Artifacts: authorities}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Commit(ctx, testcheck.Must(environment.Batch("own-run/environment"))(t)); err != nil {
		t.Fatal(err)
	}
	earlier, now := strings.Repeat("e", 40), strings.Repeat("a", 40)
	started := int64(0)
	// attempt records one measured attempt of a recipe on a fresh load under this machine's environment, at the code a
	// run ran: a training session's for the sessions, and one at a person's size for the sized recipe.
	attempt := func(name, commit string) {
		t.Helper()
		started++
		observation := runrecord.ServingObservation{
			Model: model, Recipe: recipes[name], Environment: environment.ID, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(time.Second), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}},
			CodeCommit: commit, UserSize: name == "sized",
		}
		if strings.HasSuffix(name, "session") {
			observation.Task = recipe.TaskTraining
		}
		if _, err := runrecord.PublishServingObservation(ctx, store, observation); err != nil {
			t.Fatal(err)
		}
	}
	// What an earlier run at other code measured: five attempts of each cell it judges.
	for _, name := range []string{"steady", "taken", "session", "sized"} {
		for range 5 {
			attempt(name, earlier)
		}
	}
	// What this run measured before its passes: three attempts of two cells and one of each other.
	for name, count := range map[string]int{"new": 1, "older": 3, "steady": 1, "taken": 3, "session": 1, "new session": 1, "sized": 1, "contended": 1, "failing": 1} {
		for range count {
			attempt(name, now)
		}
	}
	var measured []string
	failure := errors.New("the model did not load")
	cell := func(name string) youngCell {
		return youngCell{subject: name, recipe: recipes[name], userSize: name == "sized", measure: func() (bool, error) {
			measured = append(measured, name)
			switch name {
			case "contended":
				return true, nil
			case "failing":
				return false, failure
			case "unread":
				return false, nil
			}
			attempt(name, now)
			return false, nil
		}}
	}
	var cells []youngCell
	for _, name := range names {
		cells = append(cells, cell(name))
	}
	var recorded []string
	var said strings.Builder
	err := measureYoung(ctx, &said, store, cells, func(subject string, err error) {
		if errors.Is(err, failure) {
			recorded = append(recorded, subject)
		}
	})
	testcheck.NoError(t, err)
	want := []string{
		"new", "older", "steady", "new session", "contended", "failing",
		"new", "older", "steady", "new session",
		"new", "new session",
		"new", "new session",
	}
	if !slices.Equal(measured, want) {
		t.Errorf("cells measured again = %v, want %v: in passes after the run's other cells, each until the run has taken three of it, or one of a session or at a person's size, and it holds five of its own", measured, want)
	}
	if want := []string{"failing, measured again"}; !slices.Equal(recorded, want) {
		t.Errorf("failures recorded = %v, want %v", recorded, want)
	}
	if !strings.Contains(said.String(), "contended was measured again beside other work") || !strings.Contains(said.String(), "steady, of which this run has taken 2 attempts") {
		t.Errorf("the run said:\n%s\nwant the contended cell's measuring named, and each cell's count in this run", said.String())
	}
	// A run with no store measures nothing again.
	measured = nil
	testcheck.NoError(t, measureYoung(ctx, &said, nil, []youngCell{cell("new")}, nil))
	if len(measured) != 0 {
		t.Errorf("a run with no store measured %v again, want none", measured)
	}
}
