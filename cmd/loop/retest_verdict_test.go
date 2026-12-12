package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAChangeLandsBeforeItsReachedGPUTests verifies cmd/loop's post-commit
// re-test half of slow-tests-after-commit/do: a non-closing landing of code
// schedules and runs the re-test runner via lanesAfterLanding, which runs the
// GPU/model tests the gate put off, and the run record says how each run ended.
func TestAChangeLandsBeforeItsReachedGPUTests(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "other")
	first := commitPlan("kept")
	second := commitPlan("kept", "third")

	starts := 0
	start := func() error { starts++; return nil }

	// The post-commit re-test starts even when the row stays open.
	said := testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", first, start))(t)
	if starts != 1 || !strings.Contains(said, "landed code") || !strings.Contains(said, first[:12]) {
		t.Fatalf("a landing of code said %q starts=%d; want the re-test at %s", said, starts, first[:12])
	}

	// A failing re-test completes its commit, not passing, in the run record.
	var log bytes.Buffer
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &log, func(string) error {
		return errors.New("failed tests/packages: overgo/internal/latentvideo: TestWan, overgo/internal/latentvideo")
	}, start))
	if _, completed, err := lanesRecords(trunkAt(t, root)); err != nil || completed.Commit != first || completed.passed() {
		t.Fatalf("the run record after a failing re-test reads %+v (%v); want %s completed, not passing", completed, err, first)
	}

	// A subsequent passing re-test completes its commit passing.
	testcheck.Must(lanesAfterLanding(trunkAt(t, root), "kept/do", second, start))(t)
	testcheck.NoError(t, runLanesDue(t.Context(), trunkAt(t, root), &log, func(string) error { return nil }, start))
	due, completed, err := lanesRecords(trunkAt(t, root))
	testcheck.NoError(t, err)
	if !completed.passed() {
		t.Fatalf("the run record after a passing re-test reads %+v; want it passed", completed)
	}
	if due.Commit != second || completed.Commit != second {
		t.Fatalf("due=%s completed=%s; want both %s", due.Commit, completed.Commit, second)
	}

	// Verify status laneStandings records LastPassed when a lane passed.
	now := time.Now()
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("models"): plan.TestResult{Commit: second, Ended: now}}))
	found := false
	for _, s := range testcheck.Must(laneStandings(t.Context(), trunkAt(t, root)))(t) {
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
