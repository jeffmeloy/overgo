package main

import (
	"bytes"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestASlowRunMissingARequiredTestDidNotPass holds -lanes-passed-at to every test the lanes require (slow-whole,
// SQA-517): a lane passes where each test its packages list has a pass current at the commit named, a listed test with
// no result is no pass beside the others' passes, a result of a test no package lists any more is not read, and a lane
// that found no package has nothing to run. Counted from the record's keys, one current pass had passed a lane missing
// a required result, and a deleted test's failure had kept one red.
func TestASlowRunMissingARequiredTestDidNotPass(t *testing.T) {
	t.Parallel()
	tree := t.TempDir()
	testcheck.WriteTextFile(t, tree, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, tree, "inference/a_test.go", "package inference\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {}\n")
	testcheck.WriteTextFile(t, tree, "evaluate/b_test.go", "package evaluate\n\nimport \"testing\"\n\nfunc TestB(t *testing.T) {}\n\nfunc TestC(t *testing.T) {}\n")
	lanes := []landing.CycleLane{{Name: "audio"}, {Name: "models", Command: []string{"test"}, Packages: []string{"./inference", "./evaluate"}}}
	held := map[string]bool{testKey("./inference", "TestA"): true, testKey("./evaluate", "TestB"): true}
	current := func(_, _, key string) bool { return held[key] }
	var output bytes.Buffer
	if err := lanesPassedAt(&output, tree, lanes, "c1", current); err == nil || !strings.HasSuffix(err.Error(), ": models") ||
		!strings.Contains(output.String(), "models: 2 listed tests passed and current at c1, 1 not") || !strings.Contains(output.String(), "audio: nothing to run") {
		t.Fatalf("a listed test with no result beside current passes: %v\n%s", err, output.String())
	}
	held[testKey("./evaluate", "TestC")], held[testKey("./evaluate", "TestGone")] = true, false
	output.Reset()
	if err := lanesPassedAt(&output, tree, lanes, "c1", current); err != nil {
		t.Fatalf("every listed test current, a test no package lists failed: %v\n%s", err, output.String())
	}
}

// TestATestsPassSinceACommitIsReadFromTheKeptPasses holds -passed-since to the results kept per test
// (plan.RecordEachTestResult): a test whose last pass is at the commit named or after it answers, one whose last pass is
// before it, whose last result failed, or that has none kept is named in the error, and a name that is not
// <package>.<Test> is refused.
func TestATestsPassSinceACommitIsReadFromTheKeptPasses(t *testing.T) {
	t.Parallel()
	ended := time.Date(2026, 11, 21, 9, 0, 0, 0, time.UTC)
	results := map[string]plan.TestResult{
		plan.PassedTest("overgo/internal/inference", "TestAfter"):  {Commit: "c2", Ended: ended},
		plan.PassedTest("overgo/internal/inference", "TestAt"):     {Commit: "c1", Ended: ended},
		plan.PassedTest("overgo/internal/inference", "TestBefore"): {Commit: "c0", Ended: ended},
		plan.PassedTest("overgo/internal/inference", "TestBroke"):  {Commit: "c2", Failed: true, Ended: ended},
	}
	// The history is c0 → c1 → c2.
	since := func(earlier, later string) bool { return earlier <= later }
	var output bytes.Buffer
	if err := testsPassedSince(&output, results, "c1", []string{"overgo/internal/inference.TestAfter", "overgo/internal/inference.TestAt"}, since); err != nil {
		t.Fatalf("tests that passed at and after the commit: %v\n%s", err, output.String())
	}
	output.Reset()
	err := testsPassedSince(&output, results, "c1",
		[]string{"overgo/internal/inference.TestBefore", "overgo/internal/inference.TestMissing", "overgo/internal/inference.TestBroke"}, since)
	if err == nil || !strings.HasSuffix(err.Error(), "TestBefore, overgo/internal/inference.TestMissing, overgo/internal/inference.TestBroke") {
		t.Fatalf("a pass before the commit, a test with none kept and a failure are named: %v\n%s", err, output.String())
	}
	if err := testsPassedSince(&output, results, "c1", []string{"TestAt"}, since); err == nil {
		t.Fatal("a name that is not <package>.<Test> was admitted")
	}
}
