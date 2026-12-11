package main

import (
	"context"
	"errors"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/landing"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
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
// reads is measured no more, and one whose measuring again fails is measured once more and then no more, the failure
// recorded as the cell's. A cell measured again beside other work is held by TestATimedCellReachesItsAttempts. A run
// with no store measures nothing again.
func TestAReadingIsItsOwnRunsMedian(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Create(t, t.TempDir())
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "own-run-model")
	recipes := map[string]artifact.ID{}
	authorities := []artifact.Descriptor{{ID: model}}
	names := []string{"new", "older", "steady", "taken", "session", "new session", "sized", "unread", "failing"}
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
	for name, count := range map[string]int{"new": 1, "older": 3, "steady": 1, "taken": 3, "session": 1, "new session": 1, "sized": 1, "failing": 1} {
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
		"new", "older", "steady", "new session", "failing",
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
	if !strings.Contains(said.String(), "steady, of which this run has taken 2 attempts") || !strings.Contains(said.String(), "unread is measured no more") {
		t.Errorf("the run said:\n%s\nwant each cell's count in this run, and the cell whose attempts no cell reads named", said.String())
	}
	// A run with no store measures nothing again.
	measured = nil
	testcheck.NoError(t, measureYoung(ctx, &said, nil, []youngCell{cell("new")}, nil))
	if len(measured) != 0 {
		t.Errorf("a run with no store measured %v again, want none", measured)
	}
}

// TestATimedCellReachesItsAttempts holds each timed cell a cycle measured to the attempts that read and judge it
// (measureYoung), whatever comes between them (SQA-766). A cycle resumed at a newer commit is a new run of each cell it
// credited, whose count starts from one again: a cell credited with two attempts at the commit before is measured three
// times more, until the run at the newer commit holds three and its cells five, and a training session credited with
// one is measured four times more, until its cells hold five; both had been dropped after one. A measuring taken
// beside other work, whose attempt is set aside, is taken again on the next pass, so its cell reaches its attempts; a
// cell measured beside other work twice running fails by name (errMeasuredBesideWork) and is measured no more; one
// contended pass had dropped its cell with nothing said. A training proof hands off its session's observation, which
// its measurement sets aside when taken beside other work, as a serving cell's attempts are, and a proof whose verified
// run depends on no session is refused; a proof had handed off none, so its contended session stayed live.
func TestATimedCellReachesItsAttempts(t *testing.T) {
	t.Parallel()
	busy := []string{"compile"}
	t.Run("young cells", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		store := overgodbtest.Create(t, t.TempDir())
		environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
		model := testutil.ArtifactID(t, artifact.KindModel, "attempts-model")
		names := []string{"resumed", "resumed session", "contended once", "contended twice"}
		recipes := map[string]artifact.ID{}
		authorities := []artifact.Descriptor{{ID: model}}
		for _, name := range names {
			recipes[name] = testutil.ArtifactID(t, artifact.KindRecipe, "attempts-recipe-"+name)
			authorities = append(authorities, artifact.Descriptor{ID: recipes[name]})
		}
		testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "attempts/authorities", Artifacts: authorities}))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch("attempts/environment"))(t)))(t)
		before, now := strings.Repeat("b", 40), strings.Repeat("a", 40)
		started := int64(0)
		// attempt records one measured attempt of a cell on a fresh load under this machine's environment, at the code a
		// run ran: a training session's for the session.
		attempt := func(name, commit string) artifact.ID {
			t.Helper()
			started++
			observation := runrecord.ServingObservation{
				Model: model, Recipe: recipes[name], Environment: environment.ID, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
				StartedUnixNS: started, MeasuredNS: uint64(time.Second), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}},
				CodeCommit: commit,
			}
			if strings.HasSuffix(name, "session") {
				observation.Task = recipe.TaskTraining
			}
			return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
		}
		// What the cycle took before it was interrupted at the commit before, which credits the cells it resumes with:
		// two attempts of a cell and one of a session; and three of each contended cell at the commit it resumed at.
		for range 2 {
			attempt("resumed", before)
		}
		attempt("resumed session", before)
		for range 3 {
			attempt("contended once", now)
			attempt("contended twice", now)
		}
		measured := map[string]int{}
		var cells []youngCell
		for _, name := range names {
			cells = append(cells, youngCell{subject: name, recipe: recipes[name], measure: func() (bool, error) {
				measured[name]++
				taken := attempt(name, now)
				if name == "contended twice" || name == "contended once" && measured[name] == 1 {
					// As measureCell sets aside an attempt taken beside other work.
					testcheck.Must(scorecard.SetAsideContended(ctx, store, []artifact.ID{taken}, busy))(t)
					return true, nil
				}
				return false, nil
			}})
		}
		var beside []string
		var said strings.Builder
		testcheck.NoError(t, measureYoung(ctx, &said, store, cells, func(subject string, err error) {
			if !errors.Is(err, errMeasuredBesideWork) {
				t.Errorf("%s failed: %v", subject, err)
			}
			beside = append(beside, subject)
		}))
		if want := map[string]int{"resumed": 3, "resumed session": 4, "contended once": 3, "contended twice": 2}; !maps.Equal(measured, want) {
			t.Errorf("cells measured again = %v, want %v: a resumed cell until the run at its newer commit holds its quota and its cells five, and a contended measuring taken once more\n%s", measured, want, said.String())
		}
		if want := []string{"contended twice, measured again"}; !slices.Equal(beside, want) {
			t.Errorf("cells failed as measured beside other work = %v, want %v", beside, want)
		}
		if !strings.Contains(said.String(), "contended once was measured again beside other work, so the next pass takes that measuring again") ||
			!strings.Contains(said.String(), "contended twice was measured again beside other work both times") {
			t.Errorf("the run said:\n%s\nwant each contended measuring named, and the cell measured so twice", said.String())
		}
		testcheck.NoError(t, store.Refresh(ctx))
		own := testcheck.Must(scorecard.OwnAttempts(ctx, store))(t)
		for _, name := range names {
			if _, held, judged := own(recipes[name], false); judged != (name != "contended twice") {
				t.Errorf("%s: its cells judged = %t with %d attempts in its run, want every cell but the one measured beside other work twice judged", name, judged, held)
			}
		}
	})
	t.Run("training proof", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		root := t.TempDir()
		storeRoot := filepath.Join(root, "store")
		writer := overgodbtest.Create(t, storeRoot)
		trained := testutil.ArtifactID(t, artifact.KindRecipe, "trained")
		testcheck.Must(writer.Commit(ctx, artifact.Batch{Key: "recipes", Artifacts: []artifact.Descriptor{{ID: trained}}}))(t)
		reader := overgodbtest.OpenReadOnly(t, storeRoot)
		executable := testcheck.Must(os.Executable())(t)
		proved := ModelValidation{Recipe: trained, Location: filepath.Join(root, "model", "model.safetensors")}
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(proved.Location), 0o700))
		acquire := func(mode string) ([]artifact.ID, error) {
			return acquireTraining(ctx, io.Discard, root, reader, proved, executable,
				[]string{"-test.run=^TestTrainingProofChild$", "-out", filepath.Join(root, "shared", "checkpoint")},
				"OVERGO_TEST_PROOF_CHILD="+mode, "OVERGO_TEST_PROOF_STORE="+storeRoot, "OVERGO_TEST_PROOF_RECIPE="+trained.String())
		}
		beside := func(_ context.Context, _ io.Writer, run func() error) (landing.Reading, error) {
			return landing.Reading{Competing: busy}, run()
		}
		var session []artifact.ID
		contended, err := measureCell(ctx, io.Discard, storeRoot, reader, beside, func() ([]artifact.ID, error) {
			var err error
			session, err = acquire("fresh")
			return session, err
		})
		if !contended || err != nil || len(session) != 1 {
			t.Fatalf("a training proof measured beside other work = %t, %v, handing off %v: want contended, credited, and its session handed off", contended, err, session)
		}
		testcheck.NoError(t, reader.Refresh(ctx))
		if children, err := reader.Children(ctx, session[0]); err != nil || len(children) == 0 {
			t.Errorf("the session of a training proof measured beside other work has records %v (%v), want it set aside", children, err)
		}
		if attempts, err := acquire("sessionless"); err == nil || len(attempts) != 0 || !strings.Contains(err.Error(), "depends on no serving observation") {
			t.Errorf("a proof whose run depends on no session handed off %v (%v), want it refused", attempts, err)
		}
	})
}
