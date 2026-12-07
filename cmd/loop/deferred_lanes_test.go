package main

import (
	"bytes"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestEveryDeferredLaneRunsInItsRetest verifies that the lanes landings put off that the cycle's own lanes do not run
// are kept in the due record until a run at their commit passes: a second landing's due holds the first's with its
// own, so the run at the newest commit runs them all; a red verdict there, which stops at the first failing lane, keeps
// for the next landing's run what that run did not pass (SQA-650, SQA-651); and once a run passes, the next landing's
// due holds only its own.
func TestEveryDeferredLaneRunsInItsRetest(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "other")
	first := commitPlan("kept")
	second := commitPlan("kept", "third")
	third := commitPlan("kept", "fourth")
	fourth := commitPlan("kept", "fifth")
	start := func() error { return nil }
	due := filepath.Join(root, processlock.StateDirectory, lanesDueFile)

	testcheck.Must(lanesAfterLanding(root, "kept/do", first, false, landing.DeferredLanes{"cuda": {"./internal/a"}}, start))(t)
	testcheck.Must(lanesAfterLanding(root, "kept/do", second, false, landing.DeferredLanes{"cuda": {"./internal/b"}, "device": {"kernels/k.cu"}}, start))(t)
	want := landing.DeferredLanes{"cuda": {"./internal/a", "./internal/b"}, "device": {"kernels/k.cu"}}
	if held := testcheck.Must(landing.ReadDeferredLanes(due))(t); !maps.EqualFunc(held, want, slices.Equal) {
		t.Fatalf("the due record after a run that reached no verdict holds %v, want %v", held, want)
	}

	// The run at the second commit passed ./internal/a, failed in ./internal/b and stopped before the device lane: what it
	// passed leaves, the rest is carried (SQA-651).
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n"), 0o644))
	_ = runLanesDue(root, &bytes.Buffer{}, func(string) error {
		testcheck.NoError(t, plan.RecordLaneInventory(root, second, "cuda", []plan.LaneTestEntry{{Package: "./internal/a", Name: "TestA"}, {Package: "./internal/b", Name: "TestB"}}))
		testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: second, Ended: time.Now()}, plan.PassedTest("overgo/internal/a", "TestA")))
		testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: second, Failed: true, Ended: time.Now()}, plan.PassedTest("overgo/internal/b", "TestB")))
		return errors.New("the first lane failed")
	}, start)
	if verdict, _, err := landing.ReadLanesVerdict(root); err != nil || verdict.Commit != second || !verdict.IsRed() {
		t.Fatalf("the verdict after a failing lane is %+v (%v), want red at %.12s", verdict, err, second)
	}
	testcheck.Must(lanesAfterLanding(root, "kept/do", third, false, landing.DeferredLanes{"cuda": {"./internal/c"}}, start))(t)
	want = landing.DeferredLanes{"cuda": {"./internal/b", "./internal/c"}, "device": {"kernels/k.cu"}}
	if held := testcheck.Must(landing.ReadDeferredLanes(due))(t); !maps.EqualFunc(held, want, slices.Equal) {
		t.Fatalf("the due record after a red verdict holds %v, want %v", held, want)
	}

	testcheck.NoError(t, runLanesDue(root, &bytes.Buffer{}, func(string) error { return nil }, start))
	testcheck.Must(lanesAfterLanding(root, "kept/do", fourth, false, landing.DeferredLanes{"cuda": {"./internal/d"}}, start))(t)
	if held := testcheck.Must(landing.ReadDeferredLanes(due))(t); !maps.EqualFunc(held, landing.DeferredLanes{"cuda": {"./internal/d"}}, slices.Equal) {
		t.Fatalf("the due record after a passing verdict holds %v, want only the newest landing's", held)
	}
}
