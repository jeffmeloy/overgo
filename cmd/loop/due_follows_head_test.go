package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestEveryCodeLandingMakesItsCommitDue verifies that every landing of code names its own commit due to the re-test,
// which runs there what the one rule finds not current (SQA-680: a commit was due only where the gate said it put tests
// off, which the loop read from the gate's standard output while the gate says it on its standard error, so a landing
// that put model tests off started no re-test); that one beside an unfinished re-test carries what the earlier commit
// still owes, so a runner on the earlier commit yields to the code that stands (SQA-660); that a plan-only landing moves
// nothing; and that one after a passing re-test is due as well.
func TestEveryCodeLandingMakesItsCommitDue(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept")
	first := commitPlan("kept", "x")
	planPath := filepath.Join(root, plan.Path)
	document := testcheck.Must(plan.Load(planPath))(t)
	document.Items = document.Items[:1]
	testcheck.NoError(t, plan.Save(planPath, document))
	gitFixture(t, root, "add", plan.Path)
	gitFixture(t, root, "commit", "-q", "-m", "Close a scorecard gap")
	metadata := gitFixture(t, root, "rev-parse", "HEAD")
	second := commitPlan("kept", "x", "y")
	third := commitPlan("kept", "x", "y", "z")
	starts := 0
	start := func() error { starts++; return nil }
	trunk := trunkAt(t, root)
	read := func() lanesDue {
		t.Helper()
		held, _, err := lanesRecords(trunk)
		testcheck.NoError(t, err)
		return held
	}

	testcheck.Must(lanesAfterLanding(trunk, "kept/do", first, start))(t)
	duePath := processlock.LanesDue.Path(trunk)
	before := testcheck.Must(os.Stat(duePath))(t)
	for _, ref := range []string{"closed-gap/do", landing.PlanOnlyRef} {
		said := testcheck.Must(lanesAfterLanding(trunk, ref, metadata, start))(t)
		after := testcheck.Must(os.Stat(duePath))(t)
		if said != "" || read().Commit != first || starts != 1 || !os.SameFile(before, after) || !before.ModTime().Equal(after.ModTime()) {
			t.Fatalf("%s changed the due record or started a runner: %q, %.12s due, %d starts", ref, said, read().Commit, starts)
		}
	}
	said := testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", second, start))(t)
	moved := read()
	if moved.Commit != second || !strings.Contains(said, "moving the unfinished re-test") {
		t.Fatalf("a landing beside an unfinished re-test said %q and left due %+v; want %.12s due", said, moved, second)
	}

	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n"), 0o644))
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &bytes.Buffer{}, func(string) error { return nil }, start))
	if said := testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", third, start))(t); !strings.Contains(said, "kept/do landed code") || read().Commit != third {
		t.Fatalf("after a passing re-test a landing of code said %q and left %.12s due; want %.12s due", said, read().Commit, third)
	}
	launched := starts
	before = testcheck.Must(os.Stat(duePath))(t)
	testcheck.Must(lanesAfterLanding(trunk, "kept/do", second, start))(t)
	if read().Commit != third || starts != launched || !os.SameFile(before, testcheck.Must(os.Stat(duePath))(t)) {
		t.Fatal("a delayed launcher displaced a newer landing")
	}
}
