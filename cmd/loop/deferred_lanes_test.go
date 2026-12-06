package main

import (
	"bytes"
	"maps"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestEveryDeferredLaneRunsInItsRetest verifies that the lanes landings put off that the cycle's own lanes do not run
// are kept in the due record until a run reaches a verdict: a second landing's due holds the first's with its own, so
// the run at the newest commit runs them all, and once that run's verdict is written a third landing's due holds only
// its own.
func TestEveryDeferredLaneRunsInItsRetest(t *testing.T) {
	t.Parallel()
	root, commitPlan := closingFixture(t, "")
	commitPlan("kept", "other")
	first := commitPlan("kept")
	second := commitPlan("kept", "third")
	third := commitPlan("kept", "fourth")
	start := func() error { return nil }
	due := filepath.Join(root, processlock.StateDirectory, lanesDueFile)

	testcheck.Must(lanesAfterLanding(root, "kept/do", first, false, landing.DeferredLanes{"cuda": {"./internal/a"}}, start))(t)
	testcheck.Must(lanesAfterLanding(root, "kept/do", second, false, landing.DeferredLanes{"cuda": {"./internal/b"}, "device": {"kernels/k.cu"}}, start))(t)
	want := landing.DeferredLanes{"cuda": {"./internal/a", "./internal/b"}, "device": {"kernels/k.cu"}}
	if held := testcheck.Must(landing.ReadDeferredLanes(due))(t); !maps.EqualFunc(held, want, slices.Equal) {
		t.Fatalf("the due record after a run that reached no verdict holds %v, want %v", held, want)
	}

	testcheck.NoError(t, runLanesDue(root, &bytes.Buffer{}, func(string) error { return nil }, start))
	testcheck.Must(lanesAfterLanding(root, "kept/do", third, false, landing.DeferredLanes{"cuda": {"./internal/c"}}, start))(t)
	if held := testcheck.Must(landing.ReadDeferredLanes(due))(t); !maps.EqualFunc(held, landing.DeferredLanes{"cuda": {"./internal/c"}}, slices.Equal) {
		t.Fatalf("the due record after a run's verdict holds %v, want only the newest landing's", held)
	}
}
