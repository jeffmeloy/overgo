package main

import (
	"bytes"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAChangeLandsBeforeItsReachedGPUTests verifies cmd/loop's post-commit
// re-test half of slow-tests-after-commit/do: a non-closing landing with
// deferred GPU/model tests schedules and runs the re-test runner via
// lanesAfterLanding and records pass/fail verdicts in lanes_verdict.json.
func TestAChangeLandsBeforeItsReachedGPUTests(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "other")
	first := commitPlan("kept")
	second := commitPlan("kept", "third")

	starts := 0
	start := func() error { starts++; return nil }

	// Without deferred tests and without closing a row, nothing starts.
	said := testcheck.Must(lanesAfterLanding(root, "kept/do", first, false, nil, start))(t)
	if said != "" || starts != 0 {
		t.Fatalf("non-closing landing without deferred tests said %q starts=%d; want empty and 0", said, starts)
	}

	// With deferred GPU/model tests, the post-commit re-test starts even when the row stays open.
	said = testcheck.Must(lanesAfterLanding(root, "kept/do", first, true, nil, start))(t)
	if starts != 1 || !strings.Contains(said, "deferred GPU/model tests") || !strings.Contains(said, first[:12]) {
		t.Fatalf("deferred landing said %q starts=%d; want deferred re-test at %s", said, starts, first[:12])
	}

	// A failing re-test records a RED verdict with failing targets in lanes_verdict.json.
	var log bytes.Buffer
	testcheck.NoError(t, runLanesDue(root, &log, func(string) error {
		return errors.New("failed tests/packages: overgo/internal/latentvideo: TestWan, overgo/internal/latentvideo")
	}, start))
	verdict, ok, err := landing.ReadLanesVerdict(root)
	testcheck.NoError(t, err)
	if !ok || !verdict.IsRed() || verdict.Commit != first {
		t.Fatalf("verdict after red re-test = %+v (ok=%v); want red at %s", verdict, ok, first)
	}
	if !verdict.FailedPackages()["./internal/latentvideo"] {
		t.Fatalf("verdict.Failed = %v; want ./internal/latentvideo", verdict.Failed)
	}

	// A subsequent passing re-test turns lanes_verdict.json green.
	testcheck.Must(lanesAfterLanding(root, "kept/do", second, true, nil, start))(t)
	testcheck.NoError(t, runLanesDue(root, &log, func(string) error { return nil }, start))
	verdict, ok, err = landing.ReadLanesVerdict(root)
	testcheck.NoError(t, err)
	if !ok || verdict.IsRed() || !verdict.Passed || verdict.Commit != second {
		t.Fatalf("verdict after green re-test = %+v (ok=%v); want passed at %s", verdict, ok, second)
	}

	// Verify lanesRecords still sees due == completed after verdict write.
	due, completed, err := lanesRecords(filepath.Join(root, processlock.StateDirectory))
	testcheck.NoError(t, err)
	if due.Commit != second || completed.Commit != second {
		t.Fatalf("due=%s completed=%s; want both %s", due.Commit, completed.Commit, second)
	}

	// Verify status laneStandings records LastPassed when a lane passed.
	now := time.Now()
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: second, Ended: now}, plan.LaneTest("models")))
	found := false
	for _, s := range laneStandings(root) {
		if s.Lane == "models" {
			found = true
			if s.LastPassed != second {
				t.Fatalf("models LastPassed = %q; want %q", s.LastPassed, second)
			}
		}
	}
	if !found {
		t.Fatal("models lane missing from laneStandings")
	}
}
