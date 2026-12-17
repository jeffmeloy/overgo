package main

import (
	"fmt"
	"io"
	"os/exec"
	"path/filepath"
	"slices"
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
