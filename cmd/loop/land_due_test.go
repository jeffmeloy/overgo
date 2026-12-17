package main

import (
	"bytes"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// trunkAt is the trunk's checkout of the repository root is a checkout of, or root outside one (processlock.TrunkOf).
func trunkAt(t *testing.T, root string) processlock.Trunk {
	t.Helper()
	return testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
}

// TestTheCommitDueIsNamedBeforeTheTurnGoes verifies that a landing names its commit due (lanes_due.json) before it
// gives back the commit-attempt turn it took before the gate took its own, so no re-test waiting on the turns starts a
// test against the commit before (SQA-658: the gate gave its turn back as it exited, and the due record was written
// only after the landing's clearing): the turn is taken before the gate and given back after the runner's start
// and before clearing, the due record naming the commit as it goes; a refused landing gives the turn back and names nothing.
func TestTheCommitDueIsNamedBeforeTheTurnGoes(t *testing.T) {
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "closing")
	t.Chdir(root)
	// Observe the launcher's real reservation, including a mixed batch.
	// The fixture below separately checks a reserved turn's handover.
	w := &execRowWorld{ctx: t.Context(), trunk: trunkAt(t, root)}
	check := func(ref string, want bool) {
		t.Helper()
		release := testcheck.Must(w.Attempt(ref))(t)
		held := envsetting.UncachedNeutral(envsetting.TurnEnvironment, "observe only the fixture's inherited commit attempt")
		testcheck.NoError(t, release())
		if strings.Contains(held, landing.AttemptTurnsOf(root)) != want {
			t.Errorf("launcher held %q for %s, want priority %t", held, ref, want)
		}
	}
	check("closing/do", false)
	check(landing.PlanOnlyRef, false)
	path := filepath.Join(root, plan.Path)
	document := testcheck.Must(plan.Load(path))(t)
	document.Items[1].Steps[0].Verify = "go test -tags=modeltest ./closing -run '^TestDevice$'"
	testcheck.NoError(t, plan.Save(path, document))
	check("kept/do,closing/do", true)
	check("kept/do", false)
	closed := commitPlan("kept")
	state := filepath.Join(root, processlock.StateDirectory)
	const startCall = "start"

	refused := &fakeRowWorld{gate: "land: test: failed tests/packages: p"}
	outcome, err := landNamingDue(trunkAt(t, root), refused, "closing/do", "message.txt", func() error { return errors.New("a refused landing started the runner") })
	if _, statErr := os.Stat(filepath.Join(state, processlock.LanesDue.Name())); err != nil || outcome.Outcome != outcomeRefused ||
		!slices.Equal(refused.calls, []string{attemptCall, phaseGate, givenCall}) || !errors.Is(statErr, fs.ErrNotExist) {
		t.Fatalf("a refused landing ended %+v (%v) with calls %v and a due record (%v); want refused, the turn given back, nothing named", outcome, err, refused.calls, statErr)
	}

	world := &fakeRowWorld{commit: closed}
	var named string
	world.given = func() {
		due, _, readErr := lanesRecords(trunkAt(t, root))
		testcheck.NoError(t, readErr)
		named = due.Commit
	}
	outcome, err = landNamingDue(trunkAt(t, root), world, "closing/do", "message.txt", func() error {
		world.calls = append(world.calls, startCall)
		return nil
	})
	if err != nil || outcome.Outcome != outcomeReady || named != closed ||
		!slices.Equal(world.calls, []string{attemptCall, phaseGate, phaseLanded, startCall, givenCall, clearedCall}) {
		t.Fatalf("a landing ended %+v (%v) with calls %v, the due record naming %q as the turn went; want the commit %.12s named before the turn goes", outcome, err, world.calls, named, closed)
	}

	// A commit the gate published before something failed after it is named due as any landing's is (SQA-697: the
	// plan written during 2fa12ad07's landing left its deferred re-tests unnamed).
	testcheck.NoError(t, os.Remove(filepath.Join(state, processlock.LanesDue.Name())))
	after := &fakeRowWorld{commit: closed, after: "the plan could not follow"}
	outcome, err = landNamingDue(trunkAt(t, root), after, "closing/do", "message.txt", func() error { return nil })
	due, _, readErr := lanesRecords(trunkAt(t, root))
	if err != nil || readErr != nil || outcome.Outcome != outcomeReady || outcome.After == "" || due.Commit != closed {
		t.Fatalf("a landing with a failure after it ended %+v (%v), the due record naming %q (%v); want it landed and %.12s named due", outcome, err, due.Commit, readErr, closed)
	}

	startErr := errors.New("runner failed to start")
	stalled := &fakeRowWorld{commit: closed}
	outcome, err = landNamingDue(trunkAt(t, root), stalled, "closing/do", "", func() error { return startErr })
	if !errors.Is(err, startErr) || outcome.Outcome != outcomeReady || outcome.Cleared != clearedCall ||
		!slices.Equal(stalled.calls, []string{attemptCall, phaseGate, phaseLanded, givenCall, clearedCall}) {
		t.Fatalf("failed runner start lost the landing or its cleanup: %+v, %v, %v", outcome, err, stalled.calls)
	}
}

// TestALinkedWorktreeLandingStartsNoSecondRunner holds a landing the loop runs from a linked worktree to the trunk's
// process state (SQA-792): a confirmed landing names its commit due in the trunk's lanes_due.json and, while the
// trunk's runner holds the one lanes.lock, starts no runner of its own, which it starts once the lanes are free; a
// refused landing, its checker built in the trunk's process state, is recorded in the trunk's landing_refusals.json;
// and the linked worktree keeps no process state at all. Landings from linked worktrees had kept the due record, the
// checker and the refusals in each worktree, and started a second runner on a lanes.lock of its own beside the
// trunk's.
func TestALinkedWorktreeLandingStartsNoSecondRunner(t *testing.T) {
	// Serial: it changes the process's directory.
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "closing")
	closed := commitPlan("kept")
	linked := filepath.Join(t.TempDir(), "linked")
	gitFixture(t, root, "worktree", "add", "-q", "--detach", linked, closed)
	t.Chdir(linked)
	trunk := trunkAt(t, loopWorktree)
	state := filepath.Join(root, processlock.StateDirectory)
	testcheck.NoError(t, os.MkdirAll(state, 0o700))
	running := testcheck.Must(processlock.Acquire(filepath.Join(state, processlock.LanesLock.Name()), 0o600))(t)

	started := 0
	start := func() error { started++; return nil }
	outcome, err := landNamingDue(trunk, &fakeRowWorld{commit: closed}, "closing/do", "", start)
	var due lanesDue
	dueErr := jsonfile.Decode(filepath.Join(state, processlock.LanesDue.Name()), &due)
	if err != nil || outcome.Outcome != outcomeReady || dueErr != nil || due.Commit != closed || started != 0 {
		t.Fatalf("a landing from a linked worktree while the trunk's runner ran ended %+v (%v), the trunk's due record %+v (%v), %d runners started; want %.12s due there and no second runner", outcome, err, due, dueErr, started, closed)
	}
	testcheck.NoError(t, running.Close())
	if _, err := landNamingDue(trunk, &fakeRowWorld{commit: closed}, "closing/do", "", start); err != nil || started != 1 {
		t.Fatalf("a landing from a linked worktree with the trunk's lanes free started %d runners (%v), want the one", started, err)
	}

	// The fixture holds no command to build, so the checker refuses the landing.
	var said bytes.Buffer
	if err := landCommand(t.Context(), trunk, "closing/do", "", "", strings.NewReader(""), &said); err == nil {
		t.Fatalf("a landing whose checker cannot build landed: %s", said.String())
	}
	var refusals []landing.Refusal
	refusedErr := jsonfile.Decode(filepath.Join(state, processlock.LandingRefusals.Name()), &refusals)
	_, checkerErr := os.Stat(filepath.Join(state, processlock.Checker.Name(), ".git"))
	if refusedErr != nil || len(refusals) != 1 || refusals[0].Reference != "closing/do" || checkerErr != nil {
		t.Fatalf("the trunk's process state holds the refusals %+v (%v) and its checker (%v); want the refusal and the checker there", refusals, refusedErr, checkerErr)
	}
	if kept, err := os.ReadDir(filepath.Join(linked, processlock.StateDirectory)); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("the linked worktree keeps the process state %v (%v), want none", kept, err)
	}
}
