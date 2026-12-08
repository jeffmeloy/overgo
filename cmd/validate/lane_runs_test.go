package main

import (
	"io"
	"os/exec"
	"overgo/internal/landing"
	"path/filepath"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestADirectLaneRunRecordsEachLanesPass holds a run of the cycle's lanes to keeping each test's result where it is told
// to, with the commit it ran at (lane-passes/do, lane-record/do, lanes-record): tests that pass and fail in a worktree of
// the trunk are kept in the trunk's checkout, each with that commit and whether it failed, and the worktree keeps none.
func TestADirectLaneRunRecordsEachLanesPass(t *testing.T) {
	t.Parallel()
	trunk, head := fixtureRepository(t)
	worktree := filepath.Join(t.TempDir(), "lanes")
	add := exec.CommandContext(t.Context(), "git", "worktree", "add", "-q", "--detach", worktree, head)
	add.Dir = trunk
	if output, err := add.CombinedOutput(); err != nil {
		t.Fatalf("git worktree add: %v: %s", err, output)
	}
	keep := testcheck.Must(resultKeeper(t.Context(), io.Discard, worktree, trunkCheckout(t.Context(), worktree), true))(t)
	keep(plan.TestResult{}, "overgo/internal/audioparity TestPasses")
	keep(plan.TestResult{Failed: true}, "overgo/internal/audioparity TestFails")
	results := plan.ReadTestResults(trunk)
	passed, failed := results["overgo/internal/audioparity TestPasses"], results["overgo/internal/audioparity TestFails"]
	if passed.Commit != head || passed.Failed || failed.Commit != head || !failed.Failed || passed.Ended.IsZero() {
		t.Fatalf("the trunk keeps %+v and %+v; want a pass and a failure, both at %s", passed, failed, head)
	}
	if kept := plan.ReadTestResults(worktree); len(kept) != 0 {
		t.Fatalf("the worktree the lanes ran in keeps %+v; want the trunk's checkout to keep them", kept)
	}
}

// TestARunKeepsADeclaredInapplicableOutcome holds a lane run to keeping a test that declares itself inapplicable where it
// ran as such (SQA-672): beside the passes of its package, its result is kept as declared inapplicable, current until
// what it reads changes and no pass, where it had been kept as nothing and so ran again on every run to skip again.
func TestARunKeepsADeclaredInapplicableOutcome(t *testing.T) {
	t.Parallel()
	const probes = "./internal/testevidence/testdata/probefixture"
	kept := t.TempDir()
	lanes := Plan{Suites: []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{probes}}}, LanesKept: kept}
	testcheck.NoError(t, executeRun(t.Context(), io.Discard, testcheck.RepoRoot(t), "C:/stores/selected", nil, lanes, scopeLanes))
	results := plan.ReadTestResults(kept)
	module := "overgo/internal/testevidence/testdata/probefixture"
	if elsewhere := results[plan.PassedTest(module, "TestElsewhere")]; !elsewhere.Inapplicable || elsewhere.Passed() {
		t.Errorf("the test that declared itself inapplicable is kept as %+v; want inapplicable and no pass", elsewhere)
	}
	if existing := results[plan.PassedTest(module, "TestExisting")]; !existing.Passed() {
		t.Errorf("the test that passed beside it is kept as %+v; want a pass", existing)
	}
}
