package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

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

// TestAnUnrelatedCommitKeepsTheLaneRunning holds a run of the lanes to yielding only to a newer commit that reaches the
// test it comes to, or whose changes cannot be read (SQA-824): 62 of 67 runs on 2026-12-13 yielded to every newer close,
// 11 before their first test, d993e9694 among them though it changed only the plan and internal/landing's tests. A run
// told of two newer commits in turn, one changing a document and one adding a package neither of its packages imports,
// runs both its tests at its own commit, says each commit once, and ends whole, and both passes stand at the newer
// commit, as its re-test reads them; a re-test told of one that changes the second package's code runs the first
// package's test, the reach that test's last run kept untouched, yields before the second's and leaves it alone owed;
// one with nothing owed ends whole beside that commit; told of a commit it cannot read, a run yields before planning.
func TestAnUnrelatedCommitKeepsTheLaneRunning(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	for _, pkg := range []string{"first", "second"} {
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+".go", "package "+pkg+"\n\n// Value is the package's value.\nfunc Value() int { return 1 }\n")
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+"_test.go", "package "+pkg+"\n\nimport \"testing\"\n\nfunc TestValue(t *testing.T) {\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n")
	}
	own := commitFixture(t, root, "the lane's packages")
	testcheck.WriteTextFile(t, root, "notes.md", "the plan moved on\n")
	document := commitFixture(t, root, "a document")
	testcheck.WriteTextFile(t, root, "third/third.go", "package third\n\n// Value is the package's value.\nfunc Value() int { return 3 }\n")
	unimported := commitFixture(t, root, "a package no lane package imports")
	testcheck.WriteTextFile(t, root, "second/second.go", "package second\n\n// Value is the package's value.\nfunc Value() int { return 2 - 1 }\n")
	relevant := commitFixture(t, root, "the second package's code")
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
			Suites:        []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./first", "./second"}}},
			LanesKept:     kept,
			Standing:      standing,
			SharesMachine: func(_ string, work func() error) error { turns++; return work() },
			Yields:        func() (string, bool, error) { named := due(); return named, named != "", nil },
		}
		var out bytes.Buffer
		err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
		return out.String(), err
	}
	first, second := "overgo/first TestValue", "overgo/second TestValue"

	kept := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
	said, err := run(kept, nil, func() string {
		if turns > 1 {
			return unimported
		}
		return document
	})
	results := testcheck.Must(plan.ReadTestResults(kept))(t)
	if err != nil || turns != 2 || results[first].Commit != own || results[first].Failed || results[second].Commit != own || results[second].Failed ||
		results[plan.LaneTest("models")].Yielded || strings.Count(said, "reaches none of the tests asked of it") != 2 {
		t.Errorf("a run told of a document's commit and then of an unimported package's ran %d tests, kept %+v, ended %v; want both tests passed at %.12s, each commit said once, the run whole\n%s", turns, results, err, own, said)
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
	owed := testcheck.Must(plan.ReadLanesOwed(kept))(t)["models"]
	if !errors.Is(err, processcontrol.ErrIncompleteRun) || turns != 1 || !strings.Contains(said, "yields to "+relevant[:12]) || owed.Owed != 1 || owed.Tests != 2 {
		t.Errorf("a re-test told of a commit that changes the second package's code ran %d tests, ended %v and owes %+v; want the first package's test run, a yield before the second's and that one owed\n%s", turns, err, owed, said)
	}

	current := func(string, string, string) landing.Standing { return landing.Standing{Holds: true} }
	said, err = run(kept, current, func() string { return relevant })
	if err != nil || turns != 0 || strings.Contains(said, "yields to") {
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

// pinnedEdit is one newer commit a pinned sweep is told of: the fixture's file it writes, and whether the sweep yields
// to it. One of no file names a commit no one can read.
type pinnedEdit struct {
	file, content string
	yields        bool
}

// A fixture command starts the runner and reads its contract in the sweep's file, which a second file serves; a
// sibling mode imports the product it checks.
const (
	pinnedEntry  = "package main\nimport _ \"overgo/internal/lanerunner\"\nimport \"strings\"\nfunc main(){ var line strings.Builder; _ = line.String(); sweep() }\n"
	pinnedSweep  = "package main\nimport (\n\"os\"\n\"overgo/internal/plan\"\n)\nfunc sweep() string { return os.Getenv(plan.LanesDueEnvironment) + turn() }\n"
	pinnedTurn   = "package main\nfunc turn() string { return \"\" }\n"
	pinnedParity = "package main\nimport \"overgo/product\"\nfunc parity() int { return product.Value() }\n"
	pinnedLanes  = "package lanerunner\nimport _ \"overgo/internal/watch\"\n"
)

// pinnedSweeps runs a pinned sweep of a fixture checkout once for each edit, committed alone over the sweep's own
// commit and named due as the sweep's first test ends, and holds each to yielding before its second test or to
// running on through it.
func pinnedSweeps(t *testing.T, edits []pinnedEdit) {
	t.Helper()
	root, prior := fixtureRepository(t)
	base := map[string]string{
		"go.mod":                       "module overgo\n\ngo 1.26\n",
		"cmd/validate/main.go":         pinnedEntry,
		"cmd/validate/sweep.go":        pinnedSweep,
		"cmd/validate/turn.go":         pinnedTurn,
		"cmd/validate/parity.go":       pinnedParity,
		"cmd/loop/main.go":             pinnedEntry,
		"cmd/loop/sweep.go":            pinnedSweep,
		"cmd/loop/turn.go":             pinnedTurn,
		"cmd/loop/status.go":           "package main\ntype status int\nfunc (status) String() string { return \"quiet\" }\n",
		"internal/plan/plan.go":        "package plan\nconst LanesDueEnvironment = \"OVERGO_LANES_DUE\"\n",
		"internal/lanerunner/lanes.go": pinnedLanes,
		"internal/watch/watch.go":      "package watch\nimport _ \"overgo/internal/turn\"\n",
		"internal/turn/turn.go":        "package turn\nconst Foreground = false\n",
		"product/product.go":           "package product\nfunc Value() int {return 1}\n",
		"product/product_test.go": `package product
import "testing"
func TestFirst(t *testing.T) { if Value()!=1{t.Fatal(Value())} }
func TestSecond(t *testing.T) { if Value()!=1{t.Fatal(Value())} }
`,
	}
	for file, content := range base {
		testcheck.WriteTextFile(t, root, file, content)
	}
	own := commitFixture(t, root, "initial sweep")
	checkout := func(commit string) {
		t.Helper()
		if out, err := exec.Command("git", "-C", root, "checkout", "-q", commit).CombinedOutput(); err != nil {
			t.Fatal(err, string(out))
		}
	}
	due := make([]string, len(edits))
	for index, edit := range edits {
		if due[index] = "unreadable"; edit.file == "" {
			continue
		}
		testcheck.WriteTextFile(t, root, edit.file, edit.content)
		due[index] = commitFixture(t, root, edit.file)
		checkout(own)
	}
	t.Setenv(plan.LanesPinnedEnvironment, "true")
	for index, edit := range edits {
		kept := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
		// Only oldest-first selection runs the slower first test before yielding.
		testcheck.NoError(t, plan.RecordEachTestResult(kept, map[string]plan.TestResult{
			"overgo/product TestFirst":  {Commit: prior, Ended: time.Unix(1, 0), Wall: time.Hour},
			"overgo/product TestSecond": {Commit: prior, Ended: time.Unix(2, 0), Wall: time.Second},
		}))
		t.Setenv(plan.LanesDueEnvironment, processlock.LanesDue.Path(kept))
		selected := Plan{
			Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./product"}}},
			LanesKept: kept,
			Standing:  func(_, _, _ string) landing.Standing { return landing.Standing{} },
			SharesMachine: func(_ string, work func() error) error {
				err := work()
				testcheck.NoError(t, landing.NameLanesDue(kept, due[index]))
				return err
			},
		}
		selected.Yields, selected.due = lanesYield(t.Context(), root)
		var out bytes.Buffer
		err := executeRun(t.Context(), &out, root, "", nil, selected, scopeLanes)
		results := testcheck.Must(plan.ReadTestResults(kept))(t)
		first, second := results["overgo/product TestFirst"], results["overgo/product TestSecond"]
		complete := err == nil && second.Commit == own
		yielded := errors.Is(err, processcontrol.ErrIncompleteRun) && second.Commit == prior
		if first.Commit != own || first.Failed || second.Failed || edit.yields && !yielded || !edit.yields && !complete {
			t.Errorf("due %s, an edit of %q: want yield %t after first pass, got %v, commits %q and %q\n%s", due[index], edit.file, edit.yields, err, first.Commit, second.Commit, out.String())
		}
	}
}

// TestPinnedSweepYieldsForRunnerChangesOnly exercises both sides of a pin
// using a product edit, a transitive runner edit and an unreadable commit.
func TestPinnedSweepYieldsForRunnerChangesOnly(t *testing.T) {
	// Serial: the runner passes its due file and pin in the environment.
	entered := strings.Replace(pinnedEntry, "sweep() }", "sweep(); println(1) }", 1)
	pinnedSweeps(t, []pinnedEdit{
		{"product/product.go", "package product\nfunc Value() int {return 2}\n", false},
		{"internal/turn/turn.go", "package turn\nconst Foreground = true\n", true},
		{"internal/lanerunner/lanes.go", pinnedLanes + "const Pinned = true\n", true},
		{"cmd/loop/main.go", entered, true},
		{"cmd/validate/main.go", entered, true},
		{"", "", true},
	})
}

// TestASiblingCommandEditYieldsNoPinnedSweep holds a pinned sweep to running on through an edit of a command's other
// mode, where every file of cmd/validate and cmd/loop had counted as the runner (SQA-930): an edit of the validator's
// parity or of the loop's status yields nothing, though the parity imports the product under test; an edit of the
// file that reads the runner's contract, of one that file's code reaches, and a file a newer commit adds to a command,
// which no reading of the sweep's own commit places, each yield.
func TestASiblingCommandEditYieldsNoPinnedSweep(t *testing.T) {
	// Serial: the runner passes its due file and pin in the environment.
	pinnedSweeps(t, []pinnedEdit{
		{"cmd/validate/parity.go", pinnedParity + "func parities() int { return 2 * parity() }\n", false},
		{"cmd/loop/status.go", "package main\ntype status int\nfunc (status) String() string { return \"busy\" }\n", false},
		{"cmd/validate/turn.go", strings.Replace(pinnedTurn, `""`, `"next"`, 1), true},
		{"cmd/loop/sweep.go", strings.Replace(pinnedSweep, "+ turn()", "+ turn() + turn()", 1), true},
		{"cmd/validate/added.go", "package main\nfunc added() {}\n", true},
	})
}
