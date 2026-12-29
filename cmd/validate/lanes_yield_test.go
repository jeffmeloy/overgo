package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

func readLanesOwed(trunk processlock.Trunk) (map[string]plan.LaneOwed, error) {
	_, owed, _, err := plan.ReadCoverage(trunk)
	return owed, err
}

// TestALanesRunYieldsAtAPackageToANewerClose holds a run of the lanes a runner starts to yielding, as a lane turns to
// another package, to a newer commit named due (lanes-first/yield): a lane of two fixture packages whose newer commit,
// one the run cannot read, is named due once the first has run runs the first and passes over the second, keeps the
// first's test's pass as it ended and nothing of the second (lanes-record), and ends without a failure; and a run
// takes its yield from the due file its runner names in plan.LanesDueEnvironment, read against the run's own commit,
// and none where no runner named one. moss-attention/do landed at 00:46 on 2026-11-19 while a run at an older commit
// ran on for 11 hours.
func TestALanesRunYieldsAtAPackageToANewerClose(t *testing.T) {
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
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !strings.Contains(out.String(), "passes over each test newer reaches") || strings.Contains(out.String(), "./second\n") {
		t.Errorf("a run told after its first package that a newer commit is due ended %v; want ErrIncompleteRun, its second package not run\n%s", err, out.String())
	}
	first := results["fixture/first TestRuns"]
	lane := results[plan.LaneTest("models")]
	if first.Commit != head || first.Failed || lane.Commit != head || lane.Failed || !lane.Yielded || len(results) != 2 {
		t.Errorf("a run that yielded after its first package kept %+v; want the first package's test's pass and the yielded lane's Yielded=true record at %s", results, head)
	}

	t.Setenv(plan.LanesDueEnvironment, "")
	if yield, _ := lanesYield(t.Context(), root); yield != nil {
		t.Errorf("a run whose runner named no due file is given a yield; want none, so it runs to its end")
	}
	due := filepath.Join(t.TempDir(), "lanes_due.json")
	t.Setenv(plan.LanesDueEnvironment, due)
	yield, _ := lanesYield(t.Context(), root)
	if yield == nil {
		t.Fatalf("a run whose runner named its due file in %s is given no yield", plan.LanesDueEnvironment)
	}
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":"`+head+`"}`), 0o644))
	if to, yields, err := yield(); err != nil || yields {
		t.Errorf("a run yielded to %q (%v), its own commit named due; want it to run on", to, err)
	}
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":"a-newer-close"}`), 0o644))
	if to, yields, err := yield(); err != nil || !yields || to != "a-newer-close" {
		t.Errorf("a run with a newer commit named due yielded %t to %q (%v); want it yielded to that commit", yields, to, err)
	}
	testcheck.NoError(t, os.WriteFile(due, []byte(`{"commit":`), 0o644))
	if to, yields, err := yield(); err == nil || yields {
		t.Errorf("a run whose due file does not decode yielded %t to %q (%v); want why the commit due is unread", yields, to, err)
	}
}

// TestARunYieldsBetweenTests verifies that a run of the lanes yields to a newer commit due between two tests of one
// package, keeping the first's pass and passing over the second, which the commit, unread, reaches, where it had asked
// only as it turned to another package and stayed in cmd/evaluate's 80 minutes on a stale commit (SQA-655).
func TestARunYieldsBetweenTests(t *testing.T) {
	t.Parallel()
	root, head := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n\ngo 1.26\n"), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "only"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "only", "only_test.go"), []byte("package only\n\nimport \"testing\"\n\nfunc TestFirst(t *testing.T) {}\n\nfunc TestSecond(t *testing.T) {}\n"), 0o644))
	lanes := Plan{
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./only"}}},
		LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
		Standing:  func(string, string, string) landing.Standing { return landing.Standing{} },
	}
	yieldAfterTest(&lanes)
	var out bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	first, firstKept := results["overgo/only TestFirst"]
	_, secondKept := results["overgo/only TestSecond"]
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || !firstKept || first.Commit != head || first.Failed || secondKept {
		t.Fatalf("a run told after its first test that a newer commit is due ended %v, kept %+v; want it yielded before the second test, the first's pass kept\n%s", err, results, out.String())
	}
	// A new runner learns of another relevant commit before either test.
	// Only the one it skipped last time must run. Its result belongs to
	// the checkout under test, and the next revision still owes that test.
	testcheck.WriteTextFile(t, root, "only/change.go", "package only\n\nvar Changed = 1\n")
	newer := commitFixture(t, root, "move the package again")
	if data, err := exec.Command("git", "-C", root, "checkout", "-q", head).CombinedOutput(); err != nil {
		t.Fatalf("checkout: %v %s", err, data)
	}
	lanes.Yields = func() (string, bool, error) { return newer, true, nil }
	lanes.SharesMachine = nil
	out.Reset()
	err = executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results = testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	second := results["overgo/only TestSecond"]
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || second.Commit != head || !second.Passed() || !results["overgo/only TestFirst"].Ended.Equal(first.Ended) {
		t.Fatalf("repeated skip at %s: %v %+v\n%s", head, err, results, out.String())
	}
}

// TestAnUnrelatedCommitKeepsTheLaneRunning holds a run of the lanes to passing over only a test a newer commit due
// reaches, or every test where the commit's changes cannot be read (SQA-824): 62 of 67 runs on 2026-12-13 yielded to
// every newer close, 11 before their first test, d993e9694 among them though it changed only the plan and
// internal/landing's tests. A run told of two newer commits in turn, one changing a document and one adding a package
// none of its packages imports, runs its three tests at its own commit, says each commit once, and ends whole, and
// the passes stand at the newer commit, as its re-test reads them. A re-test told of a commit that changes the first
// package's code passes over that package's test, which keeps its result and stays owed, runs the test of the package
// after it in its lane and the later lane's test, and ends incomplete. One with nothing owed ends whole beside that
// commit; told of a commit it cannot read, a run yields before planning.
func TestAnUnrelatedCommitKeepsTheLaneRunning(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, pkg := range []string{"first", "second", "later"} {
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+".go", "package "+pkg+"\n\n// Value is the package's value.\nfunc Value() int { return 1 }\n")
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+"_test.go", "package "+pkg+"\n\nimport \"testing\"\n\nfunc TestValue(t *testing.T) {\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n")
	}
	own := commitFixture(t, root, "the lanes' packages")
	testcheck.WriteTextFile(t, root, "notes.md", "the plan moved on\n")
	document := commitFixture(t, root, "a document")
	testcheck.WriteTextFile(t, root, "third/third.go", "package third\n\n// Value is the package's value.\nfunc Value() int { return 3 }\n")
	unimported := commitFixture(t, root, "a package no lane package imports")
	testcheck.WriteTextFile(t, root, "first/first.go", "package first\n\n// Value is the package's value.\nfunc Value() int { return 2 - 1 }\n")
	relevant := commitFixture(t, root, "the first package's code")
	checkout := func(commit string) {
		t.Helper()
		if output, err := exec.Command("git", "-C", root, "checkout", "-q", commit).CombinedOutput(); err != nil {
			t.Fatalf("git checkout %s: %v: %s", commit, err, output)
		}
	}
	checkout(own)
	turns := 0
	run := func(kept processlock.Trunk, standing func(lane, pkg, test string) landing.Standing, due func() string) (string, error) {
		turns = 0
		lanes := Plan{
			Suites: []landing.CycleLane{
				{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./first", "./second"}},
				{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./later"}},
			},
			LanesKept:     kept,
			Standing:      standing,
			SharesMachine: func(_ string, work func() error) error { turns++; return work() },
			Yields:        func() (string, bool, error) { named := due(); return named, named != "", nil },
		}
		var out bytes.Buffer
		err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
		return out.String(), err
	}
	first, second, later := "overgo/first TestValue", "overgo/second TestValue", "overgo/later TestValue"

	kept := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	said, err := run(kept, nil, func() string {
		if turns > 1 {
			return unimported
		}
		return document
	})
	results := testcheck.Must(plan.ReadTestResults(kept))(t)
	if err != nil || turns != 3 || results[first].Commit != own || results[first].Failed || results[second].Commit != own || results[second].Failed ||
		results[later].Commit != own || results[later].Failed || results[plan.LaneTest("models")].Yielded || strings.Count(said, "does not reach the test the run comes to") != 2 {
		t.Errorf("a run told of a document's commit and then of an unimported package's ran %d tests, kept %+v, ended %v; want its three tests passed at %.12s, each commit said once, the run whole\n%s", turns, results, err, own, said)
	}

	checkout(unimported)
	standing := testcheck.Must(landing.StandingResults(t.Context(), root, kept, results))(t)
	for pkg, key := range map[string]string{"./first": first, "./second": second} {
		if stands := standing("models", pkg, key); !stands.Holds || stands.Failed {
			t.Errorf("the pass of %s kept at %.12s stands at the newer %.12s as %+v; want it current there", key, own, unimported, stands)
		}
	}
	checkout(own)

	owes := func(string, string, string) landing.Standing { return landing.Standing{} }
	said, err = run(kept, owes, func() string { return relevant })
	owed := testcheck.Must(readLanesOwed(kept))(t)
	again := testcheck.Must(plan.ReadTestResults(kept))(t)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || turns != 2 || !strings.Contains(said, "passes over each test "+relevant[:12]+" reaches") ||
		!strings.Contains(said, "cycle lane models passed over 1 of the 2 tests it owed") ||
		!again[first].Ended.Equal(results[first].Ended) || !again[second].Ended.After(results[second].Ended) || !again[later].Ended.After(results[later].Ended) ||
		again[first].Failed || again[plan.LaneTest("models")].Failed || !again[plan.LaneTest("models")].Yielded || !again[plan.LaneTest("host")].Passed() ||
		owed["models"].Owed != 1 || owed["models"].Tests != 2 || owed["host"].Owed != 0 {
		t.Errorf("a re-test told of a commit that changes the first package's code ran %d tests, ended %v, kept %+v and owes %+v; want the first package's test passed over, its result as it was and it alone owed, the second package's and the later lane's run, and the run incomplete\n%s", turns, err, again, owed, said)
	}

	// A targeted check finished on the repaired code while the old
	// lane was waiting. The skip from its last sweep must not force
	// the old test to run again, or turn the yield into a pass.
	newer := again[first]
	newer.Commit = relevant
	testcheck.NoError(t, plan.RecordEachTestResult(kept, map[string]plan.TestResult{first: newer}))
	said, err = run(kept, owes, func() string { return relevant })
	after := testcheck.Must(plan.ReadTestResults(kept))(t)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || turns != 2 || after[first].Commit != relevant || !after[plan.LaneTest("models")].Yielded {
		t.Fatalf("newer pass: turns=%d result=%s err=%v\n%s", turns, after[first].Commit, err, said)
	}
	// A pass before the change is no substitute. Run the skipped test.
	newer.Commit = unimported
	testcheck.NoError(t, plan.RecordEachTestResult(kept, map[string]plan.TestResult{first: newer}))
	said, err = run(kept, owes, func() string { return relevant })
	if err != nil || turns != 3 {
		t.Fatalf("stale pass: turns=%d err=%v\n%s", turns, err, said)
	}

	current := func(string, string, string) landing.Standing { return landing.Standing{Holds: true} }
	said, err = run(kept, current, func() string { return relevant })
	if err != nil || turns != 0 || strings.Contains(said, "passes over") {
		t.Errorf("a re-test owing nothing beside a commit that reaches its lane ran %d tests and ended %v; want it whole, nothing run\n%s", turns, err, said)
	}

	unread := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	said, err = run(unread, nil, func() string { return "a-commit-no-one-can-read" })
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || turns != 0 || len(testcheck.Must(plan.ReadTestResults(unread))(t)) != 0 {
		t.Errorf("a run told of a commit it cannot read ran %d tests and ended %v; want a yield before planning, nothing kept\n%s", turns, err, said)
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
