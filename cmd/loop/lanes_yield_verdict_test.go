package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAYieldPinsTheNextSweepAndKeepsNewerWork follows a yield and two landings during its successor.
func TestAYieldPinsTheNextSweepAndKeepsNewerWork(t *testing.T) {
	t.Parallel()
	root, commit := closingFixture(t, "")
	trunk := trunkAt(t, root)
	starts := 0
	start := func() error { starts++; return nil }
	land := func(name string) string {
		t.Helper()
		head := commit(name)
		testcheck.Must(lanesAfterLanding(trunk, name+"/do", head, start))(t)
		return head
	}
	first := land("first")
	var pinned, latest string
	var ran []string
	check := func(expected string, sweep bool, during func() error) {
		t.Helper()
		testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, func(checkout string) error {
			ran = append(ran, gitFixture(t, checkout, "rev-parse", "HEAD"))
			current, found, err := lastLanesRun(trunk)
			testcheck.NoError(t, err)
			if !found || current.Commit != expected || strings.Contains(current.said(time.Now()), "pinned") != sweep {
				t.Errorf("run %s, want %.12s pinned=%t", current.said(time.Now()), expected, sweep)
			}
			return during()
		}, start))
	}
	check(first, false, func() error {
		pinned = land("second")
		return toolExit(processcontrol.IncompleteRunExitCode)
	})
	check(pinned, true, func() error {
		land("third")
		latest = land("fourth")
		if starts != 2 {
			t.Errorf("started %d runners before the sweep finished", starts)
		}
		return nil
	})
	due, completed, err := lanesRecords(trunk)
	testcheck.NoError(t, err)
	if due.Commit != latest || !completed.passed() || completed.Commit != pinned || starts != 3 {
		t.Fatalf("due %s, completed %+v, starts %d", due.Commit, completed, starts)
	}
	check(latest, false, func() error { return nil })
	if !slices.Equal(ran, []string{first, pinned, latest}) || starts != len(ran) {
		t.Fatalf("ran %v with %d starts", ran, starts)
	}
}

// TestAYieldedRunSaysItsFailures holds the runner to saying how a run ended (SQA-437, lanes-record): a run that failed a
// test, before a yield or not, did not pass, its failure said; a run that only yielded, or passed, ended without a
// failure, each test it ran kept as it ended. The runner had said yielded alone whenever a yield record named its
// commit, the failed checkpoint left in the detailed log.
func TestAYieldedRunSaysItsFailures(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	gitFixture(t, root, "init", "-q", "-b", "master")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "notes.md"), []byte("fixture\n"), 0o644))
	gitFixture(t, root, "add", "notes.md")
	gitFixture(t, root, "commit", "-q", "-m", "fixture")
	commit := gitFixture(t, root, "rev-parse", "HEAD")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	checkout := filepath.Join(root, processlock.StateDirectory, processlock.Lanes.Name())
	ended := func(err error) string {
		var output bytes.Buffer
		testcheck.NoError(t, runLanesAt(t.Context(), trunkAt(t, root), checkout, lanesDue{Commit: commit}, "a fixture build", &output, func(string) error {
			return err
		}))
		return output.String()
	}
	if said := ended(errors.New("cycle lane models: TestMOSSSamplingCheckpoint failed")); !strings.Contains(said, "did not pass: cycle lane models: TestMOSSSamplingCheckpoint failed") {
		t.Errorf("a run that failed a checkpoint was said as:\n%s\nwant its failure", said)
	}
	if said := ended(nil); strings.Contains(said, "did not pass") || !strings.Contains(said, "ended without a failure") {
		t.Errorf("a run that passed was said as:\n%s\nwant it ended without a failure", said)
	}
	if said := ended(toolExit(processcontrol.IncompleteRunExitCode)); !strings.Contains(said, "stopped incomplete") || strings.Contains(said, "ended without a failure") {
		t.Errorf("a run that yielded incomplete was said as:\n%s\nwant it stopped incomplete", said)
	}
}

// TestYieldedLaneIsNeitherCreditedNorMarkedComplete holds the incomplete-run boundary:
// when validate exits with processcontrol.IncompleteRunExitCode (toolExit matching
// ErrIncompleteRun), runLanesAt withholds completed() (keeping the commit due in
// lanes_due.json rather than marking lanes_verdict.json), and measurePhases withholds
// state.Lanes credit and does not advance to cells.
func TestYieldedLaneIsNeitherCreditedNorMarkedComplete(t *testing.T) {
	t.Parallel()
	incomplete := toolExit(processcontrol.IncompleteRunExitCode)
	if !errors.Is(incomplete, processcontrol.ErrIncompleteRun) {
		t.Fatalf("toolExit(%d) does not match ErrIncompleteRun", processcontrol.IncompleteRunExitCode)
	}

	root, commitPlan := closingFixture(t, `{"models": "/tmp/fixture"}`)
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "closing/do", closed, func() error { return nil }))(t)

	var out bytes.Buffer
	nextCalled := 0
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &out, func(string) error {
		return incomplete
	}, func() error {
		nextCalled++
		return nil
	}))
	due, completed, err := lanesRecords(trunkAt(t, root))
	if err != nil || due.Commit != closed || completed.Commit == closed {
		t.Fatalf("lanesRecords after incomplete run = due:%s completed:%s err:%v; want commit still due", due.Commit, completed.Commit, err)
	}
	if nextCalled != 1 {
		t.Fatalf("laterDue next called %d times, want 1 so unfinished commit stays scheduled", nextCalled)
	}

	cycleRoot := t.TempDir()
	statePath := filepath.Join(cycleRoot, processlock.CycleState.Name())
	cellsCalled := false
	phaseErr := measureCyclePhases(t.Context(), statePath, "commit|store|obligations", io.Discard, nil, nil, func(_ context.Context, _ []string, args ...string) error {
		if slices.Contains(args, "-lanes") {
			return incomplete
		}
		if slices.Contains(args, "-cells") {
			cellsCalled = true
		}
		return nil
	})
	if !errors.Is(phaseErr, processcontrol.ErrIncompleteRun) {
		t.Fatalf("measureCyclePhases = %v; want ErrIncompleteRun", phaseErr)
	}
	if cellsCalled {
		t.Fatal("cells phase ran after an incomplete lanes phase")
	}
	var state cycleState
	if decodeErr := jsonfile.DecodeStrict(statePath, &state); decodeErr == nil && state.Lanes {
		t.Fatal("incomplete lanes phase was credited in cycle_state.json")
	}
}

// TestUnfinishedCellsKeepTheLanesAndWaitToPublish resumes on the same inputs
// after the timing collector discarded both attempts at a busy cell.
func TestUnfinishedCellsKeepTheLanesAndWaitToPublish(t *testing.T) {
	t.Parallel()
	trunk := trunkAt(t, t.TempDir())
	path := testcheck.Must(processlock.CycleState.Place(trunk))(t)
	var phases []string
	published := 0
	busy := true
	measure := func() error {
		return measureCyclePhases(t.Context(), path, "commit|store|obligations", io.Discard, func() error {
			published++
			return nil
		}, nil, func(_ context.Context, _ []string, args ...string) error {
			phases = append(phases, args[1])
			if busy && slices.Contains(args, "-cells") {
				return toolExit(processcontrol.IncompleteRunExitCode)
			}
			return nil
		})
	}
	err := measure()
	unfinished, readErr := (improvement{trunk: trunk}).unfinished()
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !unfinished || readErr != nil || published != 0 || !slices.Equal(phases, []string{"-preflight", "-lanes", "-cells"}) {
		t.Fatalf("unfinished %t, published %d, phases %v, errors %v %v", unfinished, published, phases, err, readErr)
	}
	busy, phases = false, nil
	testcheck.NoError(t, measure())
	if published != 1 || !slices.Equal(phases, []string{"-preflight", "-cells", "-publish"}) {
		t.Fatalf("quiet retry published %d times through %v", published, phases)
	}
}

// TestValidateToPreservesYieldExitCode holds SQA-644 end-to-end: validateTo
// builds cmd/validate from the checkout and runs the binary directly so child
// exit codes (IncompleteRunExitCode 76, ResourceBusyExitCode 75) reach toolExit
// instead of being masked to 1 by `go run`, and runLanesAt withholds writing a
// red verdict when validate exits 76.
func TestValidateToPreservesYieldExitCode(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	gitFixture(t, root, "init", "-q", "-b", "master")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/mediacapability/catalog.go", "package mediacapability\n\nimport _ \"fixture/internal/capabilityruntime\"\n")
	testcheck.WriteTextFile(t, root, "internal/capabilityruntime/runtime.go", "package capabilityruntime\n")
	testcheck.WriteTextFile(t, root, "cmd/validate/main.go", `package main
import (
	"os"
	"strconv"
)
func main() {
	code, _ := strconv.Atoi(os.Args[1])
	os.Exit(code)
}
`)
	gitFixture(t, root, "add", ".")
	gitFixture(t, root, "commit", "-q", "-m", "fixture validate")
	commit := gitFixture(t, root, "rev-parse", "HEAD")

	store := filepath.Join(t.TempDir(), "overgodb-store")
	testcheck.NoError(t, os.MkdirAll(store, 0o700))

	// Direct check: ResourceBusyExitCode (75) and IncompleteRunExitCode (76) survive validateTo.
	var busyOut bytes.Buffer
	if err := validateTo(t.Context(), &busyOut, root, store, nil, "75"); !errors.Is(err, processcontrol.ErrResourceBusy) {
		t.Fatalf("validateTo exit 75 = %v; want ErrResourceBusy", err)
	}

	// End-to-end through runLanesAt: a 76 yield completes no commit, which stays due.
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	state := filepath.Join(root, processlock.StateDirectory)
	due := lanesDue{Commit: commit}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(state, processlock.LanesDue.Name()), due, 0o600))
	checkout := filepath.Join(state, processlock.Lanes.Name())
	var log bytes.Buffer
	testcheck.NoError(t, runLanesAt(t.Context(), trunkAt(t, root), checkout, due, "fixture", &log, func(dir string) error {
		return validateTo(t.Context(), &log, dir, store, nil, "76")
	}))
	if _, completed, err := lanesRecords(trunkAt(t, root)); err != nil || completed.Commit == commit {
		t.Fatalf("a yield on exit 76 completed %+v (%v); want its commit left due", completed, err)
	}
	if !strings.Contains(log.String(), "stopped incomplete") || strings.Contains(log.String(), "did not pass") {
		t.Fatalf("unexpected yield log:\n%s", log.String())
	}
}

// TestPinnedSweepKeepsWatchingForRunnerChanges checks the handoff to
// validate and the next runner's checkout after a second yield.
func TestPinnedSweepKeepsWatchingForRunnerChanges(t *testing.T) {
	t.Parallel()
	root, commit := closingFixture(t, "")
	trunk := trunkAt(t, root)
	starts := 0
	start := func() error { starts++; return nil }
	land := func(row string) string {
		head := commit(row)
		testcheck.Must(lanesAfterLanding(trunk, row+"/do", head, start))(t)
		return head
	}
	wanted := land("initial")
	for i := range 3 {
		testcheck.NoError(t, runLanesDue(t.Context(), trunk, io.Discard, func(checkout string) error {
			current, found, err := lastLanesRun(trunk)
			testcheck.NoError(t, err)
			if !found || current.Pinned != (i > 0) || gitFixture(t, checkout, "rev-parse", "HEAD") != wanted {
				t.Fatal("wrong successor", current, wanted)
			}
			type watcher interface {
				watchEnvironment(processlock.Trunk) []string
			}
			watch, ok := any(current).(watcher)
			if !ok {
				t.Fatal("runner cannot pass a pin alongside its due file")
			}
			env := watch.watchEnvironment(trunk)
			if !slices.Contains(env, "OVERGO_LANES_DUE="+processlock.LanesDue.Path(trunk)) || slices.Contains(env, "OVERGO_LANES_PINNED=true") != current.Pinned {
				t.Fatal("lost due file or pin", env)
			}
			if i == 2 {
				return nil
			}
			wanted = land([]string{"product", "runner"}[i])
			return toolExit(processcontrol.IncompleteRunExitCode)
		}, start))
	}
	if starts != 3 {
		t.Fatal("expected exactly one restart per yield", starts)
	}
}
