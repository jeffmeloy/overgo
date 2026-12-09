package main

import (
	"slices"
	"testing"
	"time"

	"overgo/internal/plan"
)

// TestTheReTestRunsAPackagesFastestTestFirst holds the re-test's order within a package to failed tests first, then
// those never run, then the fastest its last run measured, and keeps the packages themselves oldest-run first so slow
// packages are not starved across yields (SQA-710: the re-test of 1168e7186 ran 71 min of Wan tests in
// internal/latentvideo before a 1.33 s failure beside them, which had ended last in the run before).
func TestTheReTestRunsAPackagesFastestTestFirst(t *testing.T) {
	t.Parallel()
	now := time.Now()
	steps := []laneStep{
		{path: "./internal/latentvideo", pkg: 0, test: "TestWanSlow"},
		{path: "./internal/latentvideo", pkg: 0, test: "TestClipFast"},
		{path: "./internal/latentvideo", pkg: 0, test: "TestNew"},
		{path: "./internal/latentvideo", pkg: 0, test: "TestBroke"},
		{path: "./internal/older", pkg: 1, test: "TestOld"},
	}
	results := map[string]plan.TestResult{
		testKey("./internal/latentvideo", "TestWanSlow"):  {Ended: now.Add(-3 * time.Hour), Wall: 71 * time.Minute},
		testKey("./internal/latentvideo", "TestClipFast"): {Ended: now.Add(-time.Hour), Wall: 1330 * time.Millisecond},
		testKey("./internal/latentvideo", "TestBroke"):    {Ended: now.Add(-2 * time.Hour), Failed: true, Wall: time.Minute},
		testKey("./internal/older", "TestOld"):            {Ended: now.Add(-4 * time.Hour), Wall: time.Second},
	}
	var order []string
	for _, step := range orderStepsOldestPackageFirst(steps, results) {
		order = append(order, step.test)
	}
	// The latentvideo package leads by its failed test, then its never-run test, then its fastest; the older package's
	// one test, run before any of them, follows the package whose failure leads.
	want := []string{"TestBroke", "TestNew", "TestClipFast", "TestWanSlow", "TestOld"}
	if !slices.Equal(order, want) {
		t.Fatalf("the re-test orders %v; want %v", order, want)
	}
}
