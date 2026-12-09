package main

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheCommitDueIsNamedBeforeTheTurnGoes verifies that a landing names its commit due (lanes_due.json) before it
// gives back the commit-attempt turn it took before the gate took its own, so no re-test waiting on the turns starts a
// test against the commit before (SQA-658: the gate gave its turn back as it exited, and the due record was written
// only after the landing's clearing): the turn is taken before the gate and given back after the clearing and the
// runner's start, the due record naming the commit as it goes; a refused landing gives the turn back and names nothing.
func TestTheCommitDueIsNamedBeforeTheTurnGoes(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	state := filepath.Join(root, processlock.StateDirectory)
	const startCall = "start"

	refused := &fakeRowWorld{gate: "land: test: failed tests/packages: p"}
	outcome, err := landNamingDue(root, refused, "closing/do", "message.txt", func() error { return errors.New("a refused landing started the runner") })
	if _, statErr := os.Stat(filepath.Join(state, processlock.LanesDue.Name())); err != nil || outcome.Outcome != outcomeRefused ||
		!slices.Equal(refused.calls, []string{attemptCall, phaseGate, givenCall}) || !errors.Is(statErr, fs.ErrNotExist) {
		t.Fatalf("a refused landing ended %+v (%v) with calls %v and a due record (%v); want refused, the turn given back, nothing named", outcome, err, refused.calls, statErr)
	}

	world := &fakeRowWorld{commit: closed}
	var named string
	world.given = func() {
		due, _, readErr := lanesRecords(root)
		testcheck.NoError(t, readErr)
		named = due.Commit
	}
	outcome, err = landNamingDue(root, world, "closing/do", "message.txt", func() error {
		world.calls = append(world.calls, startCall)
		return nil
	})
	if err != nil || outcome.Outcome != outcomeReady || named != closed ||
		!slices.Equal(world.calls, []string{attemptCall, phaseGate, phaseLanded, clearedCall, startCall, givenCall}) {
		t.Fatalf("a landing ended %+v (%v) with calls %v, the due record naming %q as the turn went; want the commit %.12s named before the turn goes", outcome, err, world.calls, named, closed)
	}

	// A commit the gate published before something failed after it is named due as any landing's is (SQA-697: the
	// plan written during 2fa12ad07's landing left its deferred re-tests unnamed).
	testcheck.NoError(t, os.Remove(filepath.Join(state, processlock.LanesDue.Name())))
	after := &fakeRowWorld{commit: closed, after: "the plan could not follow"}
	outcome, err = landNamingDue(root, after, "closing/do", "message.txt", func() error { return nil })
	due, _, readErr := lanesRecords(root)
	if err != nil || readErr != nil || outcome.Outcome != outcomeReady || outcome.After == "" || due.Commit != closed {
		t.Fatalf("a landing with a failure after it ended %+v (%v), the due record naming %q (%v); want it landed and %.12s named due", outcome, err, due.Commit, readErr, closed)
	}
}
