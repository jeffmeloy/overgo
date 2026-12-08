package main

import (
	"bytes"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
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
	second := commitPlan("kept", "x", "y")
	third := commitPlan("kept", "x", "y", "z")
	start := func() error { return nil }
	read := func() lanesDue {
		t.Helper()
		held, _, err := lanesRecords(root)
		testcheck.NoError(t, err)
		return held
	}

	testcheck.Must(lanesAfterLanding(root, "kept/do", first, landing.DeferredLanes{"cuda": {"./internal/a"}}, start))(t)
	if said := testcheck.Must(lanesAfterLanding(root, landing.PlanOnlyRef, second, nil, start))(t); said != "" || read().Commit != first {
		t.Fatalf("a plan-only landing said %q and left %.12s due; want nothing said and %.12s due", said, read().Commit, first)
	}
	said := testcheck.Must(lanesAfterLanding(root, "kept/do", second, nil, start))(t)
	moved := read()
	if moved.Commit != second || !strings.Contains(said, "moving the unfinished re-test") ||
		!maps.EqualFunc(moved.Deferred, landing.DeferredLanes{"cuda": {"./internal/a"}}, slices.Equal) || !slices.Equal(moved.Rows, []string{"kept/do"}) {
		t.Fatalf("a landing beside an unfinished re-test said %q and left due %+v; want %.12s due with the cuda package it still owes", said, moved, second)
	}

	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n"), 0o644))
	testcheck.NoError(t, runLanesDue(root, &bytes.Buffer{}, func(string) error { return nil }, start))
	if said := testcheck.Must(lanesAfterLanding(root, "kept/do", third, nil, start))(t); !strings.Contains(said, "kept/do landed code") || read().Commit != third {
		t.Fatalf("after a passing re-test a landing of code said %q and left %.12s due; want %.12s due", said, read().Commit, third)
	}
}
