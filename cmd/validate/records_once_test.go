package main

import (
	"io"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestTheReTestWritesItsRecordsOncePerPackage holds a run's results and reaches to one writing of each record a
// package, where they had been rewritten whole after each test, 11.4 MB a test and 26.6% of the cuda lane's time at
// 1168e7186 (SQA-711): what a test keeps waits until the run flushes, as its package, the lane or the run ends, and then
// stands in the records together.
func TestTheReTestWritesItsRecordsOncePerPackage(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	commitFixture(t, root, "the module")
	kept := t.TempDir()
	keep, flush, err := resultKeeper(t.Context(), io.Discard, root, kept, true)
	testcheck.NoError(t, err)
	reaches := testcheck.Must(reachKeeper(t.Context(), io.Discard, root, kept, true))(t)
	keep(plan.TestResult{Lane: "cuda", Wall: time.Second}, testKey("./internal/card", "TestOne"), testKey("./internal/card", "TestTwo"))
	reaches.keep("./internal/card", "TestOne", landing.LaneTestRun{Reach: plan.ExecutedReach{Machine: plan.MachineIdentity(), Functions: []string{"internal/card/card.go Value"}}})
	if results := testcheck.Must(plan.ReadTestResults(kept))(t); len(results) != 0 {
		t.Fatalf("a package's results were written before it ended: %v", results)
	}
	if known := testcheck.Must(plan.ReadTestReach(kept))(t); len(known) != 0 {
		t.Fatalf("a package's reaches were written before it ended: %v", known)
	}
	flush()
	reaches.flush()
	results := testcheck.Must(plan.ReadTestResults(kept))(t)
	if len(results) != 2 || results[testKey("./internal/card", "TestTwo")].Wall != time.Second {
		t.Fatalf("the package's results stand as %v; want both tests with their wall", results)
	}
	if known := testcheck.Must(plan.ReadTestReach(kept))(t); len(known[testKey("./internal/card", "TestOne")].Functions) != 1 {
		t.Fatalf("the package's reach stands as %v; want the test's function", known)
	}
}
