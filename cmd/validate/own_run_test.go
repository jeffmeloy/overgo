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

// TestAReadingIsItsOwnRunsMedian checks the acquisition decision through the
// same path as a run. Old timings span 98..102 ms. A first reading at the
// allowance or past it needs a median, since one disturbed attempt reads as a
// loss of any size. A proof needs one complete attempt even at the boundary.
func TestAReadingIsItsOwnRunsMedian(t *testing.T) {
	t.Parallel()
	names := []string{"fresh", "steady", "border", "loss", "sized", "failing", "targeted-proof", trainingProof, "image-proof", "video-proof", "speech-proof", "specialized-proof", "vqa-proof"}
	store, recipes, attempt := youngStore(t, "own-run", names)
	earlier, now := strings.Repeat("e", 40), strings.Repeat("a", 40)
	acquired := modelCells{}
	counts := map[string]int{}
	var cells []youngCell
	failure := errors.New("the model did not load")
	for _, name := range names {
		validation := servingValidation
		switch {
		case name == "targeted-proof":
			validation = "specialized-proof"
		case strings.HasSuffix(name, "-proof"):
			validation = name
		case name == "sized":
			validation = videoUserSize
		}
		shape := func(ms int) func(*runrecord.ServingObservation) {
			return func(o *runrecord.ServingObservation) {
				o.MeasuredNS = uint64(time.Duration(ms) * time.Millisecond)
				o.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: o.MeasuredNS}}
				o.UserSize = name == "sized"
				if name == trainingProof {
					o.Task = recipe.TaskTraining
				}
			}
		}
		// The best three have median 99. Four equal steps give the bound
		// from the same independent, frozen noise rule as a filed target.
		levels := []float64{98, 99, 100, 101, 102}
		if name != "fresh" {
			for _, ms := range levels {
				attempt(name, earlier, shape(int(ms)))
			}
		}
		ms := 107 // 99 ms plus eight times the 1 ms consecutive spread
		switch name {
		case "steady":
			ms = 99
		case "loss":
			ms = 500
		}
		attempt(name, now, shape(ms))
		sel := Selected{ModelValidation: ModelValidation{Model: testutil.ArtifactID(t, artifact.KindModel, name), Validation: validation, Recipe: recipes[name]}}
		sel.targeted = name == "targeted-proof"
		cell, again := acquired.acquire(sel, name, func() (bool, error) {
			counts[name]++
			if name == "failing" {
				return false, failure
			}
			attempt(name, now, shape(99))
			return false, nil
		})
		if again {
			cells = append(cells, cell)
		}
	}
	var failures []string
	testcheck.NoError(t, measureYoung(t.Context(), io.Discard, store, cells, func(subject string, err error) bool {
		if errors.Is(err, failure) {
			failures = append(failures, subject)
		}
		return err != nil
	}))
	want := map[string]int{"border": 2, "loss": 2, "sized": 2, "failing": 1, "targeted-proof": 2}
	if !maps.Equal(counts, want) || !slices.Equal(failures, []string{"failing, measured again"}) || len(acquired) != len(names)-1 {
		t.Errorf("extra attempts %v, failures %v, acquired %d, want %v with only the failed repeat outstanding", counts, failures, len(acquired), want)
	}
}

// TestATimedCellReachesItsAttempts checks resumption at new code, isolated
// contention, repeated contention and handoff of a real training proof.
func TestATimedCellReachesItsAttempts(t *testing.T) {
	t.Parallel()
	busy := []string{"compile"}
	t.Run("young cells", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		names := []string{"resumed", "contended once", "contended twice"}
		store, recipes, attempt := youngStore(t, "attempts", names)
		before, now := strings.Repeat("b", 40), strings.Repeat("a", 40)
		for range 2 {
			attempt("resumed", before, loaded)
		}
		attempt("contended once", now, loaded)
		attempt("contended twice", now, loaded)
		measured := map[string]int{}
		var cells []youngCell
		for _, name := range names {
			cells = append(cells, youngCell{required: 3, subject: name, recipe: recipes[name], acquired: func() {}, measure: func() (bool, error) {
				measured[name]++
				taken := attempt(name, now, loaded)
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
		if want := map[string]int{"resumed": 3, "contended once": 3, "contended twice": 2}; !maps.Equal(measured, want) {
			t.Errorf("cells measured again = %v, want %v: a median at the newer commit, and a contended measuring taken once more\n%s", measured, want, said.String())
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
			if holds := own(recipes[name], false); (holds.Held == 3) != (name != "contended twice") || (holds.Readings == 5) != (name == "resumed") {
				t.Errorf("%s: want complete medians except after repeated contention and enough noise evidence only on resume, got %+v", name, holds)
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

// TestYoungCellWithoutLoadMakesProgress checks that even requests without a load phase finish an owed median
// (SQA-777). Krea's user-size requests switched between partly resident and dropped loads in one run.
// Only like starts count together. Changing preset forever must still stop, even across alternating starts.
func TestYoungCellWithoutLoadMakesProgress(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	names := []string{"no load", "loaded", "user size", "stalled"}
	store, recipes, attempt := youngStore(t, "no-load", names)
	now := strings.Repeat("a", 40)
	measured, acquired := map[string]int{}, map[string]int{}
	var cells []youngCell
	for _, name := range names {
		shape := func(observation *runrecord.ServingObservation) {
			if name == "no load" {
				return
			}
			loaded(observation)
			n := measured[name]
			switch name {
			case "user size":
				observation.UserSize = true
				observation.LoadCache.FileBytes = 32768
				if n == 0 || n == 3 {
					observation.LoadCache.ResidentBytes = 8192
				}
			case "stalled":
				observation.LoadCache = runrecord.LoadCache{FileBytes: 32768, ResidentBytes: uint64(n%2) * 8192}
				observation.Preset = media.Preset{Width: 8, Height: 8, Steps: n + 1, Sampler: "euler"}
			}
		}
		attempt(name, now, shape)
		cells = append(cells, youngCell{required: 3, subject: name, recipe: recipes[name], userSize: name == "user size", acquired: func() { acquired[name]++ }, measure: func() (bool, error) {
			// More measurings than a cell's window holds read no cell: the run is measuring without end.
			if measured[name]++; measured[name] > 9 {
				t.Fatalf("%s was measured %d times and counting, so its run never holds the attempts that judge it", name, measured[name])
			}
			attempt(name, now, shape)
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
	if want := map[string]int{"no load": 2, "loaded": 2, "user size": 4, "stalled": 2}; !maps.Equal(measured, want) {
		t.Errorf("cells measured again = %v, want %v: three like readings or a stall at the same start\n%s", measured, want, said.String())
	}
	if want := map[string]int{"no load": 1, "loaded": 1, "user size": 1}; !maps.Equal(acquired, want) {
		t.Errorf("cells counted among their models' = %v, want %v", acquired, want)
	}
	if len(stalled) != 1 || !strings.HasPrefix(stalled[0], "stalled, measured again: ") || !strings.Contains(stalled[0], "1 before it and 1 after") {
		t.Errorf("cells failed as holding no more attempts = %q, want the stalled cell alone, with the count that stood still", stalled)
	}
	testcheck.NoError(t, store.Refresh(ctx))
	own := testcheck.Must(scorecard.OwnAttempts(ctx, store))(t)
	if holds := own(recipes["no load"], false); holds.Readings != 3 || holds.Held != 3 {
		t.Errorf("the cell that times no load holds %+v, want three attempts", holds)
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
			cells = append(cells, youngCell{required: 3, subject: name, recipe: recipes[name], acquired: func() { acquired++ }, measure: func() (bool, error) {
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
		if holds := own(recipes[name], false); holds.Lost == "" {
			t.Errorf("%s: lost parts of the newest attempt went unreported: %+v", name, holds)
		}
	}
	measured, acquired := map[string]int{}, map[string]int{}
	var cells []youngCell
	for _, name := range names {
		cells = append(cells, youngCell{required: 3, subject: name, recipe: recipes[name], acquired: func() { acquired[name]++ }, measure: func() (bool, error) {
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
			cell.required = 3 // The first timing already called for a median.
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
			cells = append(cells, youngCell{required: 3, subject: name, recipe: recipes[name], acquired: func() {}, measure: func() (bool, error) {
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
		cells := []youngCell{{required: 3, subject: "stopped", recipe: recipes["stopped"], acquired: func() { acquired = true }, measure: func() (bool, error) {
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
