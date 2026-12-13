package main

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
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
	acquired := map[string]int{}
	cell := func(name string) youngCell {
		return youngCell{subject: name, recipe: recipes[name], userSize: name == "sized", acquired: func() { acquired[name]++ }, measure: func() (bool, error) {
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
	err := measureYoung(ctx, &said, store, cells, func(subject string, err error) bool {
		if errors.Is(err, failure) {
			recorded = append(recorded, subject)
		}
		return true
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
	// Each cell that owes no attempt more is counted among its model's once, and the one whose measuring failed is not.
	counted := map[string]int{}
	for _, name := range names {
		if name != "failing" {
			counted[name] = 1
		}
	}
	if !maps.Equal(acquired, counted) {
		t.Errorf("cells counted among their models' = %v, want %v: each once it owes no attempt more, and none that failed", acquired, counted)
	}
	// A run with no store measures nothing again, and counts the cell it measured.
	measured = nil
	testcheck.NoError(t, measureYoung(ctx, &said, nil, []youngCell{cell("new")}, nil))
	if len(measured) != 0 || acquired["new"] != 2 {
		t.Errorf("a run with no store measured %v again and counted its cell %d times in all, want none and twice", measured, acquired["new"])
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
			cells = append(cells, youngCell{subject: name, recipe: recipes[name], acquired: func() {}, measure: func() (bool, error) {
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
		testcheck.NoError(t, measureYoung(ctx, &said, store, cells, func(subject string, err error) bool {
			if !errors.Is(err, errMeasuredBesideWork) {
				t.Errorf("%s failed: %v", subject, err)
			}
			beside = append(beside, subject)
			return false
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
			if holds := own(recipes[name], false); holds.Judged != (name != "contended twice") {
				t.Errorf("%s: its cells judged = %t with %d attempts in its run, want every cell but the one measured beside other work twice judged", name, holds.Judged, holds.Held)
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

// youngStore is a store holding one model, a recipe for each name and this machine's environment, with attempt, which
// records one measured attempt of a recipe at the code a run ran as shape makes it.
func youngStore(t *testing.T, key string, names []string) (store *overgodb.Store, recipes map[string]artifact.ID, attempt func(name, commit string, shape func(*runrecord.ServingObservation)) artifact.ID) {
	t.Helper()
	ctx := t.Context()
	store = overgodbtest.Create(t, t.TempDir())
	environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, key+"-model")
	recipes = map[string]artifact.ID{}
	authorities := []artifact.Descriptor{{ID: model}}
	for _, name := range names {
		recipes[name] = testutil.ArtifactID(t, artifact.KindRecipe, key+"-recipe-"+name)
		authorities = append(authorities, artifact.Descriptor{ID: recipes[name]})
	}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: key + "/authorities", Artifacts: authorities}))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch(key+"/environment"))(t)))(t)
	started := int64(0)
	return store, recipes, func(name, commit string, shape func(*runrecord.ServingObservation)) artifact.ID {
		t.Helper()
		started++
		observation := runrecord.ServingObservation{
			Model: model, Recipe: recipes[name], Environment: environment.ID, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(time.Second), CodeCommit: commit,
		}
		shape(&observation)
		return testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t).ID
	}
}

// loaded makes an attempt one that timed its load apart, as a cycle's measurement of most recipes does.
func loaded(observation *runrecord.ServingObservation) {
	observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}}
}

// TestYoungCellWithoutLoadMakesProgress holds a timed cell whose requests time no load apart, as RxBrain's picture
// questions do, to the attempts every timed cell reaches (measureYoung, SQA-777): a run that took one of it measures
// it four times more, until its run holds its quota and its cells five, and counts it among its model's, as it does a
// cell that times its load; such a cell's run had held one attempt however many it took, so the run measured it
// without end. A cell whose run holds no more attempts after one was taken and read, here one whose every attempt ran
// another preset, fails by name after that measuring (errNoProgress), is measured no more and is not counted. A run
// cancelled as it measures takes no attempt more, returns why, and counts no cell it left young; it had returned
// nothing, as a run that took every attempt does.
func TestYoungCellWithoutLoadMakesProgress(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	names := []string{"no load", "loaded", "stalled"}
	store, recipes, attempt := youngStore(t, "no-load", names)
	now := strings.Repeat("a", 40)
	steps := 0
	// shape is how each cell's attempts are made: timing no load, timing it, and each under a preset of its own.
	shape := map[string]func(*runrecord.ServingObservation){
		"no load": func(*runrecord.ServingObservation) {},
		"loaded":  loaded,
		"stalled": func(observation *runrecord.ServingObservation) {
			steps++
			loaded(observation)
			observation.Preset = media.Preset{Width: 8, Height: 8, Steps: steps, Sampler: "euler"}
		},
	}
	measured, acquired := map[string]int{}, map[string]int{}
	var cells []youngCell
	for _, name := range names {
		attempt(name, now, shape[name])
		cells = append(cells, youngCell{subject: name, recipe: recipes[name], acquired: func() { acquired[name]++ }, measure: func() (bool, error) {
			// More measurings than a cell's window holds read no cell: the run is measuring without end.
			if measured[name]++; measured[name] > 9 {
				t.Fatalf("%s was measured %d times and counting, so its run never holds the attempts that judge it", name, measured[name])
			}
			attempt(name, now, shape[name])
			return false, nil
		}})
	}
	var said strings.Builder
	var stalled []string
	testcheck.NoError(t, measureYoung(ctx, &said, store, cells, func(subject string, err error) bool {
		if !errors.Is(err, errNoProgress) {
			t.Errorf("%s failed: %v", subject, err)
		}
		stalled = append(stalled, subject+": "+err.Error())
		return true
	}))
	if want := map[string]int{"no load": 4, "loaded": 4, "stalled": 1}; !maps.Equal(measured, want) {
		t.Errorf("cells measured again = %v, want %v: each until its cells hold five attempts, and the one whose run holds no more after a measuring once\n%s", measured, want, said.String())
	}
	if want := map[string]int{"no load": 1, "loaded": 1}; !maps.Equal(acquired, want) {
		t.Errorf("cells counted among their models' = %v, want %v", acquired, want)
	}
	if len(stalled) != 1 || !strings.HasPrefix(stalled[0], "stalled, measured again: ") || !strings.Contains(stalled[0], "1 before it and 1 after") {
		t.Errorf("cells failed as holding no more attempts = %q, want the stalled cell alone, with the count that stood still", stalled)
	}
	testcheck.NoError(t, store.Refresh(ctx))
	own := testcheck.Must(scorecard.OwnAttempts(ctx, store))(t)
	if holds := own(recipes["no load"], false); !holds.Judged || holds.Held != 5 {
		t.Errorf("the cell that times no load holds %d attempts of its run, judged %t, want five and judged", holds.Held, holds.Judged)
	}

	t.Run("cancelled", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		names := []string{"first", "second"}
		store, recipes, attempt := youngStore(t, "cancelled", names)
		measured, acquired := map[string]int{}, 0
		var cells []youngCell
		for _, name := range names {
			attempt(name, now, loaded)
			cells = append(cells, youngCell{subject: name, recipe: recipes[name], acquired: func() { acquired++ }, measure: func() (bool, error) {
				measured[name]++
				attempt(name, now, loaded)
				cancel()
				return false, nil
			}})
		}
		err := measureYoung(ctx, io.Discard, store, cells, func(subject string, err error) bool {
			t.Errorf("%s failed: %v", subject, err)
			return true
		})
		if !errors.Is(err, context.Canceled) {
			t.Errorf("a run cancelled as it measures returned %v, want the cancellation", err)
		}
		if want := map[string]int{"first": 1}; !maps.Equal(measured, want) || acquired != 0 {
			t.Errorf("a run cancelled after its first measuring measured %v and counted %d cells, want %v and none", measured, acquired, want)
		}
	})
}

// TestIncompleteServingAttemptsEarnNoCycleCredit holds a timed cell to complete evidence before a measurement run counts
// it among its model's (measureYoung, SQA-820): an attempt that lost part of its record (runrecord.ServingObservation.Lost)
// reads nothing, whether it lost a hardware sample, its serving policy, or names an attempt measured before it whose record
// was lost. A cell five such attempts of which it holds is not judged, where it had been, so it is measured again, and a
// measuring lost the same way fails it by name, saying what it lost, after that one measuring and never again: it is not
// counted. A cell whose newest attempt alone was lost is measured once more and counted once that measuring reads; a cycle
// resumed at a newer commit whose first measuring was lost owes its run every attempt still, that one counting as none.
func TestIncompleteServingAttemptsEarnNoCycleCredit(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	losses := map[string]string{
		"sample": "the finish hardware sample, which the device did not give: refused",
		"policy": "its serving policy, which could not be bound: unreadable",
		"before": "a inference attempt before this one, whose record failed: refused",
	}
	names := []string{"sample", "policy", "before", "recovers", "resumed"}
	store, recipes, attempt := youngStore(t, "incomplete", names)
	before, now := strings.Repeat("b", 40), strings.Repeat("a", 40)
	// lost makes an attempt that timed its load one that lost what name's cell loses, as the server records it.
	lost := func(name string) func(*runrecord.ServingObservation) {
		return func(observation *runrecord.ServingObservation) {
			loaded(observation)
			observation.Lost = []string{cmp.Or(losses[name], losses["sample"])}
		}
	}
	for name := range losses {
		for range 5 {
			attempt(name, now, lost(name))
		}
	}
	for range 4 {
		attempt("recovers", now, loaded)
	}
	attempt("recovers", now, lost("recovers"))
	for range 2 {
		attempt("resumed", before, loaded)
	}
	testcheck.NoError(t, store.Refresh(ctx))
	own := testcheck.Must(scorecard.OwnAttempts(ctx, store))(t)
	for _, name := range []string{"sample", "policy", "before", "recovers"} {
		if holds := own(recipes[name], false); holds.Judged {
			t.Errorf("%s: OwnAttempts judges a cell whose newest attempt lost part of its record, holding %d of its run: %+v", name, holds.Held, holds)
		}
	}
	measured, acquired := map[string]int{}, map[string]int{}
	var cells []youngCell
	for _, name := range names {
		cells = append(cells, youngCell{subject: name, recipe: recipes[name], acquired: func() { acquired[name]++ }, measure: func() (bool, error) {
			if measured[name]++; measured[name] > 9 {
				t.Fatalf("%s was measured %d times and counting", name, measured[name])
			}
			switch {
			case losses[name] != "" || name == "resumed" && measured[name] == 1:
				attempt(name, now, lost(name))
			default:
				attempt(name, now, loaded)
			}
			return false, nil
		}})
	}
	failed := map[string]string{}
	testcheck.NoError(t, measureYoung(ctx, io.Discard, store, cells, func(subject string, err error) bool {
		if !errors.Is(err, errNoProgress) {
			t.Errorf("%s failed: %v, want it failed as making no progress", subject, err)
		}
		failed[subject] = err.Error()
		return true
	}))
	if want := map[string]int{"sample": 1, "policy": 1, "before": 1, "recovers": 1, "resumed": 4}; !maps.Equal(measured, want) {
		t.Errorf("cells measured again = %v, want %v: a lost measuring adds no reading, so the cells it left owe theirs", measured, want)
	}
	if want := map[string]int{"recovers": 1, "resumed": 1}; !maps.Equal(acquired, want) {
		t.Errorf("cells counted among their models' = %v, want %v: none whose newest attempt lost part of its record", acquired, want)
	}
	for name, loss := range losses {
		if why := failed[name+", measured again"]; !strings.Contains(why, loss) {
			t.Errorf("%s failed as %q, want it failed by name, saying it lost %q", name, why, loss)
		}
	}
	if len(failed) != len(losses) {
		t.Errorf("cells failed = %v, want only the %d whose every measuring was lost", failed, len(losses))
	}
}

// TestFailedRepeatLeavesTrainedModelOwed holds a trained model's one measurement to every attempt its cells owe
// (measureYoung, measuredCells; SQA-777): of two trained models a run measured once each, the one whose repeat fails is
// not counted and stays owed, and the other, whose repeats pass, has had its measurement; a cell counted at its first
// measuring had stayed counted, so the model was marked measured over the failed repeat. A run after it, the repeat
// passing, measures the cell until its cells hold their attempts and the model has had its measurement, once.
func TestFailedRepeatLeavesTrainedModelOwed(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	names := []string{"failing", "passing"}
	store, recipes, attempt := youngStore(t, "repeat-credit", names)
	now := strings.Repeat("a", 40)
	failure := errors.New("the model did not load")
	fails := true
	var owed []Selected
	for _, name := range names {
		attempt(name, now, loaded)
		owed = append(owed, Selected{Owed: 1, ModelValidation: ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, "repeat-credit-trained-"+name), ModelName: name, Kind: recipe.TaskInference,
			Validation: servingValidation, Recipe: recipes[name], Trained: true,
		}})
	}
	// run is one run's passes over the cells it measured once, each counted as a run counts every cell it acquires
	// (modelCells.acquire), and the models that have had their one measurement after it with the cells that failed.
	run := func() (measured []string, failed []string) {
		acquiredOf := modelCells{}
		var cells []youngCell
		for _, sel := range owed {
			cell, again := acquiredOf.acquire(sel, sel.ModelName, func() (bool, error) {
				if sel.ModelName == "failing" && fails {
					return false, failure
				}
				attempt(sel.ModelName, now, loaded)
				return false, nil
			})
			if !again {
				t.Fatalf("%s: a serving cell is counted at its first measuring, before the attempts it owes", sel.ModelName)
			}
			cells = append(cells, cell)
		}
		testcheck.NoError(t, measureYoung(ctx, io.Discard, store, cells, func(subject string, err error) bool {
			if !errors.Is(err, failure) {
				t.Errorf("%s failed: %v", subject, err)
			}
			failed = append(failed, subject)
			return true
		}))
		for _, cell := range measuredCells(owed, acquiredOf) {
			measured = append(measured, cell.ModelName)
		}
		return measured, failed
	}
	measured, failed := run()
	if !slices.Equal(measured, []string{"passing"}) || !slices.Equal(failed, []string{"failing, measured again"}) {
		t.Fatalf("models measured = %v with %v failed, want the model whose repeats passed alone, and the failed repeat recorded", measured, failed)
	}
	// The measured model is marked, and the next run owes the other alone.
	owed[1].Measured = true
	fails = false
	if measured, failed := run(); !slices.Equal(measured, []string{"failing"}) || len(failed) != 0 {
		t.Errorf("after its repeat passed, models measured = %v with %v failed, want the model that was owed, once", measured, failed)
	}
	// A cell that is no time, and a projection proof, which records no attempt of its own, owe no attempt more.
	counted := modelCells{}
	for _, validation := range []string{guardValidation, projectionProof} {
		sel := owed[0]
		sel.Validation = validation
		if _, again := counted.acquire(sel, validation, nil); again || counted[sel.Model] == 0 {
			t.Errorf("a %s cell is measured again = %t and counted %d times, want it counted at once", validation, again, counted[sel.Model])
		}
	}
}

// TestCellProgressSurvivesResumeAndRepeats holds the cell progress a run's cells phase records (plan.CellProgress) to
// what its cells did, at each cell's start and end and each measuring again, which loop -status and plan -next read
// (SQA-776). While a cell measures the record names it with the cells ended before it; a cell measured beside other work
// and measured again after the others ends once, a failed cell counts as failed, and once the run returns no cell
// measures. A cycle resumed by a new run counts its credited cells as ended, measuring only the one that failed. A
// cell measured again for attempts the run lacks is the cell it was: the count of ended cells never grows, and the record
// names the pass and the attempts the cell holds of those that read and judge it (scorecard.Own). A cell whose measuring
// again fails, and one whose run holds no more attempts after one was taken (errNoProgress), count as failed.
func TestCellProgressSurvivesResumeAndRepeats(t *testing.T) {
	t.Parallel()
	// begin writes a new run's record with its cells phase running, as the loop begins one, and returns its path.
	begin := func(t *testing.T, progress *plan.CellProgress) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), "run.json")
		began := time.Now()
		phase := plan.MeasurementPhase{Name: "cells", Started: began}
		phase.Cells = progress
		testcheck.NoError(t, jsonfile.Write(path, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{phase}}, clioptions.PrivateFileMode))
		return path
	}
	progressOf := func(t *testing.T, path string) plan.CellProgress {
		t.Helper()
		var run plan.MeasurementRun
		testcheck.NoError(t, jsonfile.Decode(path, &run))
		if run.Phases[0].Cells == nil {
			t.Fatalf("the cells phase records no progress")
		}
		return *run.Phases[0].Cells
	}
	t.Run("cells and a resumed cycle", func(t *testing.T) {
		t.Parallel()
		credit := filepath.Join(t.TempDir(), "credit.json")
		cell := func(name string) Selected {
			return Selected{ModelValidation: ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name), ModelName: name, Kind: recipe.TaskInference, Validation: servingValidation, Location: "C:/models/" + name + ".gguf"}}
		}
		cells := Plan{Run: []Selected{cell("busy-once"), cell("quiet"), cell("failing")}}
		root := recipeModule(t)
		type answer struct {
			competing []string
			err       error
		}
		// run runs the cells under a new run's record, each measurement answering in turn, and returns the progress the
		// record held as each measured and once the run returned.
		run := func(answers []answer) ([]plan.CellProgress, plan.CellProgress) {
			t.Helper()
			record := begin(t, nil)
			ctx := withRecords(t.Context(), runRecords{record: record, credit: credit})
			var seen []plan.CellProgress
			measure := func(context.Context, io.Writer, func() error) (landing.Reading, error) {
				if len(seen) >= len(answers) {
					t.Fatalf("the run measured a cell a %dth time, want %d measurements", len(seen)+1, len(answers))
				}
				seen = append(seen, progressOf(t, record))
				return landing.Reading{Competing: answers[len(seen)-1].competing}, answers[len(seen)-1].err
			}
			var out bytes.Buffer
			_ = executeMeasured(ctx, &out, root, "C:/stores/selected", nil, cells, scopeCells, measure)
			if len(seen) != len(answers) {
				t.Fatalf("the run measured %d times, want %d\n%s", len(seen), len(answers), out.String())
			}
			return seen, progressOf(t, record)
		}
		failure := errors.New("the model did not load")
		seen, ended := run([]answer{{[]string{"compile"}, nil}, {nil, nil}, {nil, failure}, {nil, nil}})
		for index, want := range []struct {
			cell         string
			done, failed int
		}{{"busy-once", 0, 0}, {"quiet", 0, 0}, {"failing", 1, 0}, {"busy-once", 2, 1}} {
			if got := seen[index]; !strings.HasPrefix(got.Current, want.cell+" ") || got.Total != 3 || got.Done != want.done || got.Failed != want.failed || got.Pass != 0 {
				t.Errorf("measuring %d recorded %+v, want %s measuring with %d of 3 ended and %d failed", index+1, got, want.cell, want.done, want.failed)
			}
		}
		if ended.Total != 3 || ended.Done != 3 || ended.Failed != 1 || ended.Current != "" {
			t.Errorf("the run ended recording %+v, want 3 of 3 ended, 1 failed, none measuring", ended)
		}
		// The cycle resumed: a new run credits the cells that passed, and measures the failed one first.
		seen, ended = run([]answer{{nil, nil}})
		if got := seen[0]; !strings.HasPrefix(got.Current, "failing ") || got.Total != 3 || got.Done != 0 || got.Failed != 0 {
			t.Errorf("the resumed run measuring recorded %+v, want the failed cell measuring first, of 3", got)
		}
		if ended.Total != 3 || ended.Done != 3 || ended.Failed != 0 || ended.Current != "" {
			t.Errorf("the resumed run ended recording %+v, want its credited cells ended with the one it measured, none failed or measuring", ended)
		}
	})
	t.Run("repeats", func(t *testing.T) {
		t.Parallel()
		names := []string{"steady", "contended", "failing", "stalled"}
		store, recipes, attempt := youngStore(t, "progress", names)
		now := strings.Repeat("a", 40)
		steps := 0
		// shape is how each cell's attempts are made: the stalled cell's each under a preset of its own, so its run never
		// holds more than one.
		shape := func(name string) func(*runrecord.ServingObservation) {
			return func(observation *runrecord.ServingObservation) {
				loaded(observation)
				if name == "stalled" {
					steps++
					observation.Preset = media.Preset{Width: 8, Height: 8, Steps: steps, Sampler: "euler"}
				}
			}
		}
		// What the run's first measurings took: one attempt of each cell, all four ended.
		for _, name := range names {
			attempt(name, now, shape(name))
		}
		record := begin(t, &plan.CellProgress{Total: 4, Done: 4})
		ctx := withRecords(t.Context(), runRecords{record: record})
		failure := errors.New("the model did not load")
		measured := map[string]int{}
		var cells []youngCell
		for _, name := range names {
			cells = append(cells, youngCell{subject: name, recipe: recipes[name], acquired: func() {}, measure: func() (bool, error) {
				measured[name]++
				pass := measured[name]
				got := progressOf(t, record)
				if got.Current != name || got.Pass != pass || got.Done != 4 || got.Total != 4 ||
					pass == 1 && got.Attempts != (plan.RepeatAttempts{Held: 1, RunNeeds: 3, Readings: 1, ReadingsNeed: 5}) {
					t.Errorf("%s measuring again the %dth time recorded %+v, want it measuring on pass %d, 4 of 4 still ended, its run holding 1 of 3 attempts and its cells 1 of 5 on the first", name, pass, got, pass)
				}
				if name == "failing" {
					return false, failure
				}
				taken := attempt(name, now, shape(name))
				if name == "contended" && pass == 1 {
					testcheck.Must(scorecard.SetAsideContended(ctx, store, []artifact.ID{taken}, []string{"compile"}))(t)
					return true, nil
				}
				return false, nil
			}})
		}
		var said strings.Builder
		testcheck.NoError(t, measureYoung(ctx, &said, store, cells, func(_ string, err error) bool {
			return errors.Is(err, failure) || errors.Is(err, errNoProgress)
		}))
		if measured["steady"] < 2 || measured["contended"] <= measured["steady"] || measured["failing"] != 1 || measured["stalled"] != 1 {
			t.Errorf("cells measured again = %v, want each until its attempts, the contended one a pass more, the failing and the stalled one once\n%s", measured, said.String())
		}
		if got := progressOf(t, record); got.Done != 4 || got.Total != 4 || got.Failed != 2 || got.Current != "" {
			t.Errorf("the repeats ended recording %+v, want 4 of 4 ended, the failed and the stalled repeat counted, none measuring", got)
		}
	})
}

// TestAnInterruptedCellRecordsNoFailure holds the cells and their repeats to SQA-801: a cell whose measuring the run's
// stop ends, as SIGTERM ends a measuring process once it runs, is no failure: the run record names none for it, the
// cycle's credit keeps neither a failure nor a pass of it, so it stays due, its progress counts it neither ended nor
// failed, and no cell after it is measured; a cell that failed before the stop keeps its failure in both. A measuring
// again the stop ends leaves its cell young and owed: it is not counted among its model's, nor failed.
func TestAnInterruptedCellRecordsNoFailure(t *testing.T) {
	t.Parallel()
	// running writes a run record whose cells phase runs, as the loop begins one, and returns its path.
	running := func(t *testing.T, progress *plan.CellProgress) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), "run.json")
		began := time.Now()
		phase := plan.MeasurementPhase{Name: "cells", Started: began}
		phase.Cells = progress
		testcheck.NoError(t, jsonfile.Write(path, plan.MeasurementRun{Started: began, Phases: []plan.MeasurementPhase{phase}}, clioptions.PrivateFileMode))
		return path
	}
	kept := func(t *testing.T, path string) plan.MeasurementPhase {
		t.Helper()
		var run plan.MeasurementRun
		testcheck.NoError(t, jsonfile.Decode(path, &run))
		return run.Phases[0]
	}
	// stopped is what a measuring process the run's stop ended answers: it ends once the run's context has, and fails.
	stopped := func(ctx context.Context, stop context.CancelCauseFunc) error {
		stop(processcontrol.SignalError{Signal: syscall.SIGTERM})
		<-ctx.Done()
		return errors.New("signal: terminated")
	}
	t.Run("cells", func(t *testing.T) {
		t.Parallel()
		cell := func(name string) Selected {
			return Selected{ModelValidation: ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, "stopped-"+name), Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "stopped-"+name),
				ModelName: name, Kind: recipe.TaskInference, Validation: servingValidation, Location: "C:/models/" + name + ".gguf"}}
		}
		cells := []Selected{cell("failing"), cell("stopped"), cell("after")}
		root := recipeModule(t)
		credit, record := filepath.Join(t.TempDir(), "credit.json"), running(t, nil)
		ctx, stop := context.WithCancelCause(withRecords(t.Context(), runRecords{record: record, credit: credit}))
		defer stop(nil)
		failure := errors.New("the model did not load")
		var measured []string
		measure := func(ctx context.Context, _ io.Writer, _ func() error) (landing.Reading, error) {
			measured = append(measured, cells[len(measured)].ModelName)
			if len(measured) == 1 {
				return landing.Reading{}, failure
			}
			return landing.Reading{}, stopped(ctx, stop)
		}
		var said bytes.Buffer
		err := executeMeasured(ctx, &said, root, "C:/stores/selected", nil, Plan{Run: cells}, scopeCells, measure)
		if !slices.Equal(measured, []string{"failing", "stopped"}) {
			t.Errorf("the run measured %v; want the failing cell, the stopped one, and none after the stop\n%s", measured, said.String())
		}
		if err == nil || strings.Contains(err.Error(), "stopped "+servingValidation) {
			t.Errorf("the stopped run ended %v; want the failing cell's failure alone", err)
		}
		phase := kept(t, record)
		if len(phase.Failed) != 1 || !strings.Contains(phase.Failed[0], "failing") {
			t.Errorf("the run record names %v failed; want the cell that failed before the stop alone\n%s", phase.Failed, said.String())
		}
		if progress := phase.Cells; progress == nil || progress.Done != 1 || progress.Failed != 1 || progress.Current != "" {
			t.Errorf("the cells' progress is %+v; want the failing cell ended and failed, the stopped one neither, none measuring", progress)
		}
		read := testcheck.Must(cycleCellCredit(withRecords(t.Context(), runRecords{credit: credit}), root, "C:/stores/selected"))(t)
		for _, want := range []struct {
			cell           Selected
			passed, failed bool
		}{{cells[0], false, true}, {cells[1], false, false}, {cells[2], false, false}} {
			passed, failed, err := read.standing(want.cell.ModelValidation)
			if err != nil || passed != want.passed || failed != want.failed {
				t.Errorf("the credit keeps %s passed %t, failed %t (%v); want passed %t, failed %t", want.cell.ModelName, passed, failed, err, want.passed, want.failed)
			}
		}
	})
	t.Run("repeats", func(t *testing.T) {
		t.Parallel()
		store, recipes, attempt := youngStore(t, "stopped-repeat", []string{"stopped"})
		attempt("stopped", strings.Repeat("c", 40), loaded)
		record := running(t, &plan.CellProgress{Total: 1, Done: 1})
		ctx, stop := context.WithCancelCause(withRecords(t.Context(), runRecords{record: record}))
		defer stop(nil)
		acquired := false
		cells := []youngCell{{subject: "stopped", recipe: recipes["stopped"], acquired: func() { acquired = true }, measure: func() (bool, error) {
			return false, stopped(ctx, stop)
		}}}
		var broke []error
		err := measureYoung(ctx, io.Discard, store, cells, func(_ string, err error) bool {
			if !unfinished(err) {
				broke = append(broke, err)
			}
			return !unfinished(err)
		})
		if acquired || len(broke) > 0 || !errors.As(err, new(processcontrol.SignalError)) {
			t.Errorf("a repeat the stop ended counted its cell acquired %t, failed it with %v, and ended %v; want it owed, failed by nothing, the repeats ended by the stop", acquired, broke, err)
		}
		if progress := kept(t, record).Cells; progress.Failed != 0 || progress.Done != 1 {
			t.Errorf("the repeats' progress is %+v; want the stopped repeat counted neither ended nor failed", progress)
		}
	})
}
