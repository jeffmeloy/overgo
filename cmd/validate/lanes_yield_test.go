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
	"overgo/internal/testcheck"
)

// TestALanesRunYieldsAtAPackageToANewerClose holds a run of the lanes a runner starts to yielding, as a lane turns to
// another package, to a newer commit named due (lanes-first/yield): a lane of two fixture packages whose newer commit
// is named due once the first has run runs the first and not the second, keeps the first's test's pass as it ended and
// the first as finished in its lane, and nothing of the second (lanes-record, SQA-657), and ends without a failure; and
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
	asked := 0
	lanes := Plan{
		Suites: []SelectedSuite{{Lane: "models", Arguments: []string{"test", "-count=1", "./first", "./second"},
			Each: [][]string{{"test", "-count=1", "./first"}, {"test", "-count=1", "./second"}}}},
		LanesKept: t.TempDir(),
		Yields: func() (string, bool) {
			asked++
			return "newer", asked > 1
		},
	}
	var out bytes.Buffer
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := plan.ReadTestResults(lanes.LanesKept)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !strings.Contains(out.String(), "yields to newer") || strings.Contains(out.String(), "./second\n") {
		t.Errorf("a run told after its first package that a newer commit is due ended %v; want ErrIncompleteRun, its second package not run\n%s", err, out.String())
	}
	first := results["fixture/first TestRuns"]
	lane, finished := results[plan.LaneTest("models")], results[landing.LanePackageKey("models", "./first")]
	if first.Commit != head || first.Failed || lane.Commit != head || lane.Failed || !lane.Yielded || finished.Commit != head || finished.Failed || len(results) != 3 {
		t.Errorf("a run that yielded after its first package kept %+v; want the first package's test's pass, the first package finished in its lane and the yielded lane's Yielded=true record at %s", results, head)
	}

	due := filepath.Join(t.TempDir(), "lanes_due.json")
	yield := yieldTo(t.Context(), root, due)
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":"`+head+`","rows":["fixture"]}`), 0o644))
	if to, yields := yield.yields(); yields {
		t.Errorf("a run yielded to %q, its own commit named due; want it to run on", to)
	}
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":"a-newer-close","rows":["fixture"]}`), 0o644))
	if to, yields := yield.yields(); !yields || to != "a-newer-close" {
		t.Errorf("a run with a newer commit named due yielded %t to %q; want it yielded to that commit", yields, to)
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
	asked := 0
	lanes := Plan{
		Suites:    []SelectedSuite{{Lane: "models", Arguments: []string{"test", "-count=1", "./only"}, Each: [][]string{{"test", "-count=1", "./only"}}}},
		LanesKept: t.TempDir(),
		Yields: func() (string, bool) {
			asked++
			return "newer", asked > 1
		},
	}
	var out bytes.Buffer
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := plan.ReadTestResults(lanes.LanesKept)
	first, firstKept := results["fixture/only TestFirst"]
	_, secondKept := results["fixture/only TestSecond"]
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !firstKept || first.Commit != head || first.Failed || secondKept || asked != 2 {
		t.Fatalf("a run told after its first test that a newer commit is due ended %v, kept %+v and asked %d times; want it yielded before the second test, the first's pass kept\n%s", err, results, asked, out.String())
	}
}
