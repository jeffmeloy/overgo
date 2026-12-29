package main

import (
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

// TestADirectLaneRunRecordsEachLanesPass holds a run of the cycle's lanes to keeping each test's result where it is told
// to, with the commit it ran at (lane-passes/do, lane-record/do, lanes-record): tests that pass and fail in a worktree of
// the trunk are kept in the trunk's checkout, the Trunk resolved from the worktree (processlock.TrunkOf), each with
// that commit and whether it failed.
func TestADirectLaneRunRecordsEachLanesPass(t *testing.T) {
	t.Parallel()
	trunk, head := fixtureRepository(t)
	worktree := filepath.Join(t.TempDir(), "lanes")
	add := exec.CommandContext(t.Context(), "git", "worktree", "add", "-q", "--detach", worktree, head)
	add.Dir = trunk
	if output, err := add.CombinedOutput(); err != nil {
		t.Fatalf("git worktree add: %v: %s", err, output)
	}
	keep, flush, err := resultKeeper(t.Context(), io.Discard, worktree, testcheck.Must(processlock.TrunkOf(t.Context(), worktree))(t), []string{"audio"}, &laneProgress{})
	testcheck.NoError(t, err)
	keep(plan.TestResult{}, "overgo/internal/audioparity TestPasses")
	keep(plan.TestResult{Failed: true}, "overgo/internal/audioparity TestFails")
	flush()
	results := testcheck.Must(plan.ReadTestResults(testcheck.Must(processlock.TrunkOf(t.Context(), trunk))(t)))(t)
	passed, failed := results["overgo/internal/audioparity TestPasses"], results["overgo/internal/audioparity TestFails"]
	if passed.Commit != head || passed.Failed || failed.Commit != head || !failed.Failed || passed.Ended.IsZero() {
		t.Fatalf("the trunk keeps %+v and %+v; want a pass and a failure, both at %s", passed, failed, head)
	}
}

// TestARunKeepsADeclaredInapplicableOutcome holds a lane run to keeping a test that declares itself inapplicable where it
// ran as such (SQA-672): beside the passes of its package, its result is kept as declared inapplicable, current until
// what it reads changes and no pass, where it had been kept as nothing and so ran again on every run to skip again; and
// its reach is kept as what it executed, its guard, on the machine it ran on, which a driver, toolkit or cuDNN change
// owes it by, where it had kept none and stood on any machine (SQA-769), and then the machine alone, so its lane's
// package reach judged it (SQA-817).
func TestARunKeepsADeclaredInapplicableOutcome(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "probes/guard.go", "package probes\n\nimport \"testing\"\n\n// Require declares the test another lane's.\n"+
		fmt.Sprintf("func Require(t testing.TB) {\n\tt.Attr(%q, %q)\n\tt.Skip(%q)\n}\n", testskip.Key, testskip.KindInapplicable, testskip.Inapplicable+": a fixture of another lane"))
	testcheck.WriteTextFile(t, root, "probes/probes_test.go", "package probes\n\nimport \"testing\"\n\nfunc TestExisting(t *testing.T) {}\n\nfunc TestElsewhere(t *testing.T) { Require(t) }\n")
	commitFixture(t, root, "the fixture's probes")
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	lanes := Plan{Suites: []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./probes"}}}, LanesKept: trunk}
	testcheck.NoError(t, executeRun(t.Context(), io.Discard, root, "C:/stores/selected", nil, lanes, scopeLanes))
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	if elsewhere := results[testKey("./probes", "TestElsewhere")]; !elsewhere.Inapplicable || elsewhere.Passed() {
		t.Errorf("the test that declared itself inapplicable is kept as %+v; want inapplicable and no pass", elsewhere)
	}
	if existing := results[testKey("./probes", "TestExisting")]; !existing.Passed() {
		t.Errorf("the test that passed beside it is kept as %+v; want a pass", existing)
	}
	if reach := testcheck.Must(plan.ReadTestReach(trunk))(t)[testKey("./probes", "TestElsewhere")]; reach.Commit != results[testKey("./probes", "TestElsewhere")].Commit ||
		reach.Machine != plan.MachineIdentity() || reach.Spawns || !slices.Equal(slices.Collect(reach.Functions()), []string{"probes/guard.go Require"}) {
		t.Errorf("the test that declared itself inapplicable keeps the reach %+v; want its guard and the machine it ran on, at its result's commit", reach)
	}
}

// A changed caller input can invalidate a prediction. Rerun even the
// predicted misses, and keep the result of the run in every case.
func TestOperationPredictionReplaysTheTest(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "ops/op_test.go", `package ops
import ("testing"; "os")
func TestOperation(t *testing.T) {
	if Pick(os.Getenv("FIXTURE_OPERATION")) < 0 { t.Fatal("bad operation") }
}
`)
	lanes := Plan{LanesKept: trunk, Suites: []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./ops"}}}}
	for index, tc := range []struct {
		input, want string
		value       int
	}{
		{"a", "", 1}, {"a", "case missed and test passed", 2}, {"b", "case executed", 3}, {"a", "", 4}, {"b", "test failed", -1},
	} {
		testcheck.WriteTextFile(t, root, "ops/op.go", fmt.Sprintf(`package ops
const (a="a"; b="b")
func Pick(v string) int {
	switch v {
	case a: return 0
	case b: return %d
	}
	return -1
}
`, tc.value))
		head := commitFixture(t, root, fmt.Sprintf("operation %d", index))
		lanes.Standing = testcheck.Must(reachedStanding(t.Context(), root, trunk))(t)
		lanes.Suites[0].Environment = []string{"FIXTURE_OPERATION=" + tc.input}
		var out strings.Builder
		err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
		result := testcheck.Must(plan.ReadTestResults(trunk))(t)["overgo/ops TestOperation"]
		if index > 0 && !strings.Contains(out.String(), "models 0/1 current, 0 failing, 1 due (1 previous passes") {
			t.Errorf("missing previous pass in rerun summary: %s", out.String())
		}
		if result.Commit != head || result.Failed != (tc.value < 0) || (err != nil) != result.Failed ||
			strings.Contains(out.String(), "predicted miss") != (tc.want != "") || (tc.want != "" && !strings.Contains(out.String(), "observed "+tc.want)) {
			t.Fatalf("step %d: %+v, %v\n%s", index, result, err, out.String())
		}
	}
}
