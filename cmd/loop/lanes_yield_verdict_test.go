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

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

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
	testcheck.NoError(t, processlock.EnsureStateDirectory(root))
	checkout := filepath.Join(root, processlock.StateDirectory, lanesCheckout)
	ended := func(err error) string {
		var output bytes.Buffer
		testcheck.NoError(t, runLanesAt(root, checkout, lanesDue{Commit: commit, Rows: []string{"fixture"}}, "a fixture build", &output, func(string) error {
			return err
		}, nil))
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
	testcheck.Must(lanesOnClose(root, "closing/do", closed, func() error { return nil }))(t)

	var out bytes.Buffer
	nextCalled := 0
	testcheck.NoError(t, runLanesDue(root, &out, func(string) error {
		return incomplete
	}, func() error {
		nextCalled++
		return nil
	}))
	due, completed, err := lanesRecords(filepath.Join(root, processlock.StateDirectory))
	if err != nil || due.Commit != closed || completed.Commit == closed {
		t.Fatalf("lanesRecords after incomplete run = due:%s completed:%s err:%v; want commit still due", due.Commit, completed.Commit, err)
	}
	if nextCalled != 1 {
		t.Fatalf("laterDue next called %d times, want 1 so unfinished commit stays scheduled", nextCalled)
	}

	cycleRoot := t.TempDir()
	statePath := filepath.Join(cycleRoot, cycleStateFile)
	cellsCalled := false
	phaseErr := measurePhasesLimited(statePath, "commit|store|obligations", io.Discard, nil, nil, cycleRoot, 0, func(_ context.Context, _ []string, args ...string) error {
		if slices.Contains(args, "-lanes") {
			return incomplete
		}
		if slices.Contains(args, "-cells") {
			cellsCalled = true
		}
		return nil
	})
	if !errors.Is(phaseErr, processcontrol.ErrIncompleteRun) {
		t.Fatalf("measurePhasesLimited = %v; want ErrIncompleteRun", phaseErr)
	}
	if cellsCalled {
		t.Fatal("cells phase ran after an incomplete lanes phase")
	}
	var state cycleState
	if decodeErr := jsonfile.DecodeStrict(statePath, &state); decodeErr == nil && state.Lanes {
		t.Fatal("incomplete lanes phase was credited in cycle_state.json")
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

	// End-to-end through runLanesAt: a 76 yield writes no verdict and keeps the commit due.
	testcheck.NoError(t, processlock.EnsureStateDirectory(root))
	state := filepath.Join(root, processlock.StateDirectory)
	due := lanesDue{Commit: commit, Rows: []string{"fixture"}}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(state, lanesDueFile), due, 0o600))
	checkout := filepath.Join(state, lanesCheckout)
	completedCalled := false
	var log bytes.Buffer
	testcheck.NoError(t, runLanesAt(root, checkout, due, "fixture", &log, func(dir string) error {
		return validateTo(t.Context(), &log, dir, store, nil, "76")
	}, func(runErr error) error {
		completedCalled = true
		return landing.WriteLanesVerdict(root, landing.LanesVerdict{Commit: commit, Passed: runErr == nil})
	}))
	if completedCalled {
		t.Fatalf("completed callback ran on exit 76 yield:\n%s", log.String())
	}
	if _, present, err := landing.ReadLanesVerdict(root); err != nil || present {
		t.Fatalf("lanes_verdict.json written on yield (present=%t err=%v)", present, err)
	}
	if !strings.Contains(log.String(), "stopped incomplete") || strings.Contains(log.String(), "did not pass") {
		t.Fatalf("unexpected yield log:\n%s", log.String())
	}
}
