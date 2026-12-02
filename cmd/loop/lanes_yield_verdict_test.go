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

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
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
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, dataroot.ConfigFile), []byte(`{"models": "C:/fixture/models"}`), 0o600))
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
