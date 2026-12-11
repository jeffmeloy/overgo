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

// TestATimedCellIsMeasuredAgainAfterTheOthersUntilItsOwnAttemptsJudgeIt holds the passes a run makes over the timed
// cells it measured to what judges them (scorecard.OwnAttempts): a cell whose attempts under its environment are too few
// is measured again after the run's other cells, a pass at a time, so its attempts are taken apart and not back to back,
// until it holds five. A cell that holds one attempt of its own is measured four times more and one that holds three
// twice more, in turns. A cell that already holds five, and one whose attempts no cell of its own reads, are measured no
// more. One measured again beside other work, whose attempt is set aside, and one whose measuring again fails, are
// measured once more and then no more, the failure recorded as the cell's.
func TestATimedCellIsMeasuredAgainAfterTheOthersUntilItsOwnAttemptsJudgeIt(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Create(t, t.TempDir())
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "young-model")
	recipes := map[string]artifact.ID{}
	authorities := []artifact.Descriptor{{ID: model}}
	for _, name := range []string{"new", "older", "judged", "unread", "contended", "failing"} {
		recipes[name] = testutil.ArtifactID(t, artifact.KindRecipe, "young-recipe-"+name)
		authorities = append(authorities, artifact.Descriptor{ID: recipes[name]})
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "young/authorities", Artifacts: authorities}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Commit(ctx, testcheck.Must(environment.Batch("young/environment"))(t)); err != nil {
		t.Fatal(err)
	}
	started := int64(0)
	// attempt records one measured attempt of a recipe on a fresh load under this machine's environment.
	attempt := func(name string) {
		t.Helper()
		started++
		if _, err := runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
			Model: model, Recipe: recipes[name], Environment: environment.ID, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(time.Second), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}},
		}); err != nil {
			t.Fatal(err)
		}
	}
	// What the run measured before its passes: one attempt of the new recipe, three of the older, five of the judged,
	// and one each of the cells whose measuring again is set aside or fails.
	for name, count := range map[string]int{"new": 1, "older": 3, "judged": 5, "contended": 1, "failing": 1} {
		for range count {
			attempt(name)
		}
	}
	var measured []string
	failure := errors.New("the model did not load")
	cell := func(name string) youngCell {
		return youngCell{subject: name, recipe: recipes[name], measure: func() (bool, error) {
			measured = append(measured, name)
			switch name {
			case "contended":
				return true, nil
			case "failing":
				return false, failure
			case "unread":
				return false, nil
			}
			attempt(name)
			return false, nil
		}}
	}
	var recorded []string
	var said strings.Builder
	err := measureYoung(ctx, &said, store, []youngCell{cell("new"), cell("older"), cell("judged"), cell("unread"), cell("contended"), cell("failing")}, func(subject string, err error) {
		if errors.Is(err, failure) {
			recorded = append(recorded, subject)
		}
	})
	testcheck.NoError(t, err)
	if want := []string{"new", "older", "contended", "failing", "new", "older", "new", "new"}; !slices.Equal(measured, want) {
		t.Errorf("cells measured again = %v, want %v: in passes after the run's other cells, each until it holds five attempts of its own", measured, want)
	}
	if want := []string{"failing, measured again"}; !slices.Equal(recorded, want) {
		t.Errorf("failures recorded = %v, want %v", recorded, want)
	}
	if !strings.Contains(said.String(), "contended was measured again beside other work") || !strings.Contains(said.String(), "new, whose cells hold 4 attempts of their own") {
		t.Errorf("the run said:\n%s\nwant the contended cell's measuring named, and each cell's count", said.String())
	}
	// A run with no store measures nothing again.
	measured = nil
	testcheck.NoError(t, measureYoung(ctx, &said, nil, []youngCell{cell("new")}, nil))
	if len(measured) != 0 {
		t.Errorf("a run with no store measured %v again, want none", measured)
	}
}
