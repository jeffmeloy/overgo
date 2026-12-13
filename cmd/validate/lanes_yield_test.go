package main

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestALanesRunYieldsAtAPackageToANewerClose holds a run of the lanes a runner starts to yielding, as a lane turns to
// another package, to a newer commit named due (lanes-first/yield): a lane of two fixture packages whose newer commit
// is named due once the first has run runs the first and not the second, keeps the first's test's pass as it ended and
// nothing of the second (lanes-record), and ends without a failure; and
// a runner's yield reads the due file against the run's own commit. moss-attention/do landed at 00:46 on 2026-11-19
// while a run at an older commit ran on for 11 hours.
func TestALanesRunYieldsAtAPackageToANewerClose(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	for _, pkg := range []string{"first", "second"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte("package "+pkg+"\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n"), 0o644))
	}
	lanes := Plan{
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./first", "./second"}}},
		LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
	}
	yieldAfterTest(&lanes)
	var out bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !strings.Contains(out.String(), "yields to newer") || strings.Contains(out.String(), "./second\n") {
		t.Errorf("a run told after its first package that a newer commit is due ended %v; want ErrIncompleteRun, its second package not run\n%s", err, out.String())
	}
	first := results["fixture/first TestRuns"]
	lane := results[plan.LaneTest("models")]
	if first.Commit != head || first.Failed || lane.Commit != head || lane.Failed || !lane.Yielded || len(results) != 2 {
		t.Errorf("a run that yielded after its first package kept %+v; want the first package's test's pass and the yielded lane's Yielded=true record at %s", results, head)
	}

	due := filepath.Join(t.TempDir(), "lanes_due.json")
	yield := yieldTo(t.Context(), root, due)
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":"`+head+`"}`), 0o644))
	if to, yields, err := yield.yields(); err != nil || yields {
		t.Errorf("a run yielded to %q (%v), its own commit named due; want it to run on", to, err)
	}
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":"a-newer-close"}`), 0o644))
	if to, yields, err := yield.yields(); err != nil || !yields || to != "a-newer-close" {
		t.Errorf("a run with a newer commit named due yielded %t to %q (%v); want it yielded to that commit", yields, to, err)
	}
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":`), 0o644))
	if to, yields, err := yield.yields(); err == nil || yields {
		t.Errorf("a run whose due file does not decode yielded %t to %q (%v); want why the commit due is unread", yields, to, err)
	}
}

// TestARunYieldsBetweenTests verifies that a run of the lanes yields to a newer commit due between two tests of one
// package, keeping the first's pass and running neither the second nor any after it, where it had asked only as it
// turned to another package and stayed in cmd/evaluate's 80 minutes on a stale commit (SQA-655).
func TestARunYieldsBetweenTests(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "only"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "only", "only_test.go"), []byte("package only\n\nimport \"testing\"\n\nfunc TestFirst(t *testing.T) {}\n\nfunc TestSecond(t *testing.T) {}\n"), 0o644))
	lanes := Plan{
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./only"}}},
		LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
	}
	yieldAfterTest(&lanes)
	var out bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	first, firstKept := results["fixture/only TestFirst"]
	_, secondKept := results["fixture/only TestSecond"]
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !firstKept || first.Commit != head || first.Failed || secondKept {
		t.Fatalf("a run told after its first test that a newer commit is due ended %v, kept %+v; want it yielded before the second test, the first's pass kept\n%s", err, results, out.String())
	}
}

// yieldAfterTest names a newer commit once the first test returns, independently of how often the run checks.
func yieldAfterTest(lanes *Plan) {
	finished := false
	lanes.SharesMachine = func(_ string, work func() error) error {
		err := work()
		finished = true
		return err
	}
	lanes.Yields = func() (string, bool, error) { return "newer", finished, nil }
}
