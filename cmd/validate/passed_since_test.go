package main

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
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
	if err := landing.LanesPassedAt(&output, tree, lanes, "c1", current); err == nil || !strings.HasSuffix(err.Error(), ": models") ||
		!strings.Contains(output.String(), "models: 2 listed tests passed and current at c1, 1 not") || !strings.Contains(output.String(), "audio: nothing to run") {
		t.Fatalf("a listed test with no result beside current passes: %v\n%s", err, output.String())
	}
	held[testKey("./evaluate", "TestC")], held[testKey("./evaluate", "TestGone")] = true, false
	output.Reset()
	if err := landing.LanesPassedAt(&output, tree, lanes, "c1", current); err != nil {
		t.Fatalf("every listed test current, a test no package lists failed: %v\n%s", err, output.String())
	}
}

// TestATestsPassSinceACommitIsReadFromTheKeptPasses holds -passed-since to the results kept per test
// (plan.RecordEachTestResult) and to the rule a re-test reads of them (landing.CurrentPasses): a test whose last pass is
// at the commit named or after it answers while nothing it ran, read or ran on changed since; one whose last pass is
// before it, whose last result failed, that has none kept, or whose pass was on another machine is named in the error,
// and so is one once a file it read changes, and all once the code they ran does. A later change to code none of them
// ran names none. The commit alone had been read, so passes of an older driver and FFmpeg answered for the new ones
// (SQA-937). A name that is not <package>.<Test> is refused.
func TestATestsPassSinceACommitIsReadFromTheKeptPasses(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	commit := func(used, unused string) string {
		testcheck.WriteTextFile(t, root, "internal/lib/lib.go", "package lib\n\nfunc Used() int { return "+used+" }\n\nfunc Unused() int { return "+unused+" }\n")
		return commitFixture(t, root, "lib")
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	source := "package app\n\nimport (\n\t\"testing\"\n\n\t\"fixture/internal/lib\"\n)\n"
	for _, name := range []string{"TestAfter", "TestAt", "TestReads", "TestBefore", "TestBroke", "TestElsewhere"} {
		source += "\nfunc " + name + "(t *testing.T) { _ = lib.Used() }\n"
	}
	testcheck.WriteTextFile(t, root, "internal/app/app_test.go", source)
	before, at, after := commit("1", "2"), commit("1", "3"), commit("1", "4")
	read := filepath.Join(t.TempDir(), "model.bin")
	testcheck.NoError(t, os.WriteFile(read, []byte("weights"), 0o644))
	for name, kept := range map[string]struct {
		result  plan.TestResult
		machine string
	}{
		"TestAfter":     {plan.TestResult{Commit: after}, plan.MachineIdentity()},
		"TestAt":        {plan.TestResult{Commit: at}, plan.MachineIdentity()},
		"TestReads":     {plan.TestResult{Commit: after, Reads: map[string]string{read: plan.DataReadDigest(read)}}, plan.MachineIdentity()},
		"TestBefore":    {plan.TestResult{Commit: before}, plan.MachineIdentity()},
		"TestBroke":     {plan.TestResult{Commit: after, Failed: true}, plan.MachineIdentity()},
		"TestElsewhere": {plan.TestResult{Commit: after}, "another driver"},
	} {
		key := plan.PassedTest("fixture/internal/app", name)
		kept.result.Ended = time.Date(2026, 11, 21, 9, 0, 0, 0, time.UTC)
		if kept.result.Reads == nil {
			kept.result.Reads = map[string]string{}
		}
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: kept.result}))
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: kept.result.Commit, Machine: kept.machine, Functions: []string{"internal/lib/lib.go Used"}}}))
	}
	// refused are the tests of names the query names in its error, in the order asked.
	refused := func(names ...string) []string {
		t.Helper()
		asked := make([]string, len(names))
		for index, name := range names {
			asked[index] = "fixture/internal/app." + name
		}
		var said bytes.Buffer
		err := answerPassedSince(t.Context(), &said, root, at, asked)
		if err == nil {
			return nil
		}
		_, listed, _ := strings.Cut(err.Error(), " for ")
		return strings.Split(strings.ReplaceAll(listed, "fixture/internal/app.", ""), ", ")
	}
	if got := refused("TestAfter", "TestAt", "TestReads"); got != nil {
		t.Fatalf("of tests that passed at and after the commit the query refuses %q; want none", got)
	}
	if got, want := refused("TestBefore", "TestMissing", "TestBroke", "TestElsewhere", "TestAt"), []string{"TestBefore", "TestMissing", "TestBroke", "TestElsewhere"}; !slices.Equal(got, want) {
		t.Fatalf("the query refuses %q; want the pass before the commit, the test with none kept, the failure and the pass on another machine, %q", got, want)
	}
	commit("1", "5")
	testcheck.NoError(t, os.WriteFile(read, []byte("other weights"), 0o644))
	if got := refused("TestAfter", "TestAt", "TestReads"); !slices.Equal(got, []string{"TestReads"}) {
		t.Fatalf("after a change to code none ran and to a file one read the query refuses %q; want the reader alone", got)
	}
	commit("6", "5")
	if got := refused("TestAfter", "TestAt"); !slices.Equal(got, []string{"TestAfter", "TestAt"}) {
		t.Fatalf("after a change to the code they ran the query refuses %q; want both passes", got)
	}
	if err := answerPassedSince(t.Context(), io.Discard, root, at, []string{"TestAt"}); err == nil {
		t.Fatal("a name that is not <package>.<Test> was admitted")
	}
}
