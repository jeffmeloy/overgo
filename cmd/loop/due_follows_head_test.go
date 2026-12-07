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
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestEveryLandingMovesAnUnfinishedDueToItsCommit verifies that a landing of code that closes no row and puts nothing
// off, while an earlier commit's re-test is unfinished, names its own commit due, carrying what the earlier one still
// owes and its rows, so a runner on the earlier commit yields to the code that stands (SQA-660); that a plan-only
// landing moves nothing; and that once the re-test at the due commit passed, a later such landing names nothing.
func TestEveryLandingMovesAnUnfinishedDueToItsCommit(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept")
	first := commitPlan("kept", "x")
	second := commitPlan("kept", "x", "y")
	third := commitPlan("kept", "x", "y", "z")
	start := func() error { return nil }
	due := filepath.Join(root, processlock.StateDirectory, lanesDueFile)
	read := func() lanesDue {
		t.Helper()
		held, _, err := lanesRecords(filepath.Dir(due))
		testcheck.NoError(t, err)
		return held
	}

	testcheck.Must(lanesAfterLanding(root, "kept/do", first, false, landing.DeferredLanes{"cuda": {"./internal/a"}}, start))(t)
	if said := testcheck.Must(lanesAfterLanding(root, landing.PlanOnlyRef, second, false, nil, start))(t); said != "" || read().Commit != first {
		t.Fatalf("a plan-only landing said %q and left %.12s due; want nothing said and %.12s due", said, read().Commit, first)
	}
	said := testcheck.Must(lanesAfterLanding(root, "kept/do", second, false, nil, start))(t)
	moved := read()
	if moved.Commit != second || !strings.Contains(said, "moved the unfinished re-test") ||
		!maps.EqualFunc(moved.Deferred, landing.DeferredLanes{"cuda": {"./internal/a"}}, slices.Equal) || !slices.Equal(moved.Rows, []string{"kept/do"}) {
		t.Fatalf("a landing beside an unfinished re-test said %q and left due %+v; want %.12s due with the cuda package it still owes", said, moved, second)
	}

	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n"), 0o644))
	testcheck.NoError(t, runLanesDue(root, &bytes.Buffer{}, func(string) error { return nil }, start))
	if said := testcheck.Must(lanesAfterLanding(root, "kept/do", third, false, nil, start))(t); said != "" || read().Commit != second {
		t.Fatalf("after a passing re-test a landing said %q and left %.12s due; want nothing said and %.12s due", said, read().Commit, second)
	}
}
