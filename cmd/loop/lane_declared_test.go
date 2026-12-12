package main

import (
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestTheStatusReadsTheDeclaredLanesAlone holds the status to each of the
// cycle's declared lanes from its own plan.LaneTest record (SQA-608): gate
// test-stage passes for a lane's packages do not count as a lane run, a lane
// that has not finished says never run, and undeclared lanes go unread.
func TestTheStatusReadsTheDeclaredLanesAlone(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	newest := time.Now()
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("model-journey"): plan.TestResult{Commit: "c1", Ended: newest.Add(-time.Hour)}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{"overgo/internal/inference TestA": {Commit: "c2", Ended: newest}, "overgo/cmd/loop TestB": {Commit: "c2", Ended: newest}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{"overgo/internal/latentimage TestC": plan.TestResult{Commit: "c2", Failed: true, Ended: newest}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("passes"): plan.TestResult{Commit: "c2", Ended: newest}}))
	said := map[string]string{}
	for _, standing := range testcheck.Must(laneStandings(t.Context(), trunkAt(t, root)))(t) {
		said[standing.Lane] = standing.String()
	}
	if len(said) != len(landing.RetestLaneNames(t.Context())) || said["passes"] != "" {
		t.Fatalf("the status reads %v; want the %d declared lanes and no other", said, len(landing.RetestLaneNames(t.Context())))
	}
	if said["models"] != "lane models: what it owes is not read yet; never run" ||
		!strings.HasPrefix(said["model-journey"], "lane model-journey: what it owes is not read yet; last passed whole at c1") {
		t.Fatalf("the status says %q and %q", said["models"], said["model-journey"])
	}
}

// TestLaneStandingsReadsLaneOwnRecordOnly verifies SQA-608: a lane's standing
// comes solely from plan.LaneTest(lane.Name), never from gate test-stage
// package results that happen to share packages with the models lane.
func TestLaneStandingsReadsLaneOwnRecordOnly(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	now := time.Now()
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{"overgo/internal/inference TestFast": plan.TestResult{Commit: "gate1", Ended: now}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("models"): plan.TestResult{Commit: "lane1", Failed: true, Ended: now.Add(-time.Hour)}}))
	said := map[string]string{}
	for _, standing := range testcheck.Must(laneStandings(t.Context(), trunkAt(t, root)))(t) {
		said[standing.Lane] = standing.String()
	}
	if !strings.HasPrefix(said["models"], "lane models: what it owes is not read yet; never passed whole; its last run failed at lane1") {
		t.Fatalf("models standing = %q; want its own lane record at lane1, ignoring gate1 package pass", said["models"])
	}
}

// TestLaneStatusDistinguishesYieldedFromFailed verifies SQA-618: a yielded
// lane reports yielded rather than 0 passed, 1 failed.
func TestLaneStatusDistinguishesYieldedFromFailed(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	now := time.Now()
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("models"): plan.TestResult{Commit: "yield1", Yielded: true, Ended: now}}))
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("model-journey"): plan.TestResult{Commit: "fail1", Failed: true, Ended: now}}))
	said := map[string]string{}
	for _, standing := range testcheck.Must(laneStandings(t.Context(), trunkAt(t, root)))(t) {
		said[standing.Lane] = standing.String()
	}
	if !strings.Contains(said["models"], "; its last run yielded at yield1") || strings.Contains(said["models"], "failed") {
		t.Fatalf("yielded models standing = %q; want yielded at yield1", said["models"])
	}
	if !strings.Contains(said["model-journey"], "; its last run failed at fail1") || strings.Contains(said["model-journey"], "yielded") {
		t.Fatalf("failed model-journey standing = %q; want failed at fail1", said["model-journey"])
	}
}
