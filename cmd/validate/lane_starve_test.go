package main

import (
	"bytes"
	"fmt"
	"slices"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAMovedReTestRunsTheLaneThatHasWaitedLongestFirst runs the re-test over a sequence of landings, each arriving while
// the run's first test runs, so every run is moved before its second (retest-no-lane-starves). Every landing changes the
// cuda lane's package and the core package the journey and host lanes execute, so each lane owes a run at every commit,
// as e85d9d0e3 owed 445 of the cuda lane's 494 tests. The lanes run, from the records alone and nothing kept of the runs
// before, the lane whose owed tests waited longest first. Every other test skipped last time must also run,
// so the host and CUDA suites finish together on alternate sweeps. Under the earlier cost ordering the CUDA lane
// went first at all 15 landings of 2026-12-12 02:54 to 04:50, and model-journey was
// never reached. A lane owing a test that last failed goes ahead of the older passes, and the passing lanes rotate by
// their oldest pass after it (SQA-797): the one order had lost the failed-first rule (SQA-720), and a fix in cuda waited
// behind hours of models' older passes.
func TestAMovedReTestRunsTheLaneThatHasWaitedLongestFirst(t *testing.T) {
	t.Parallel()
	t.Run("passing lanes rotate by their oldest owed pass", func(t *testing.T) {
		t.Parallel()
		lanes := movedReTestFixture(t)
		lanes.run(t, false, false)
		want := slices.Repeat([]string{"journey", "host"}, len(lanes.gpuTests))
		for index, lane := range want {
			lanes.land(t, true)
			lanes.wantMovedRun(t, fmt.Sprintf("run %d of %d", index+1, len(want)), lane)
		}
	})
	t.Run("a lane owing a test that last failed goes ahead of older passes", func(t *testing.T) {
		t.Parallel()
		lanes := movedReTestFixture(t)
		lanes.run(t, false, false)
		// The cuda lane alone owes at the next commit, which breaks one of its tests: the run fails it, and its last
		// pass is newer than the journey and host lanes' passes.
		lanes.breaks = true
		lanes.land(t, false)
		lanes.run(t, false, true)
		// The fix moves the core package too: every lane owes, the journey and host lanes' passes the oldest, and the
		// cuda lane's failed test is judged first; once it passes, the passing lanes take their turns oldest first.
		lanes.breaks = false
		for index, lane := range []string{"cuda", "journey", "cuda"} {
			lanes.land(t, true)
			lanes.wantMovedRun(t, fmt.Sprintf("run %d after the fix", index+1), lane)
		}
	})
}

// TestNewChecksInAMixedLaneRunBeforeOlderPasses exercises a new CUDA check
// alongside previously passed kernels across two interrupted re-tests.
func TestNewChecksInAMixedLaneRunBeforeOlderPasses(t *testing.T) {
	t.Parallel()
	t.Run("only outstanding checks contribute prior time", func(t *testing.T) {
		steps := []laneStep{{path: "./gpu", test: "TestDone"}, {path: "./gpu", test: "TestDeferred"}, {path: "./gpu", test: "TestNew"}}
		results := map[string]plan.TestResult{
			testKey("./gpu", "TestDone"):     {Commit: "old", Wall: time.Minute},
			testKey("./gpu", "TestDeferred"): {Commit: "old", Wall: 3 * time.Second},
		}
		lane := dueLane{skipped: map[string]bool{testKey("./gpu", "TestDeferred"): true}}
		trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
		for i, want := range []time.Duration{63 * time.Second, 3 * time.Second} {
			done := i == 1
			owed := lane.owes(results, steps, []bool{done}, []error{nil})
			testcheck.NoError(t, plan.RecordResults(trunk, nil, map[string]plan.LaneOwed{"cuda": owed}))
			var record struct {
				Lanes map[string]struct {
					Timed int           `json:"timed"`
					Wall  time.Duration `json:"prior_wall_ns"`
				} `json:"lanes"`
			}
			testcheck.NoError(t, jsonfile.Decode(processlock.TestResults.Path(trunk), &record))
			got := record.Lanes["cuda"]
			if got.Timed != 2-i || got.Wall != want {
				t.Errorf("done %t, expected only timed, outstanding work in %+v, got %+v", done, owed, got)
			}
		}
	})
	t.Run("only missing named results count as new", func(t *testing.T) {
		old := plan.TestResult{Commit: "old", Ended: time.Unix(1, 0)}
		results := map[string]plan.TestResult{
			testKey("./gpu", "TestOld"):      old,
			testKey("./gpu", "TestYield"):    {Commit: "current", Yielded: true},
			testKey("./gpu", "TestExcluded"): {Commit: "current", Inapplicable: true},
			testKey("./gpu", "TestFailed"):   {Commit: "current", Failed: true},
		}
		steps := []laneStep{{path: "./gpu", test: "TestOld"}, {path: "./gpu", test: "TestYield"}, {path: "./gpu", test: "TestExcluded"}, {path: "./gpu"}}
		lane := dueLane{}
		prior := lane.owes(results, steps, nil, nil)
		steps = append(steps, laneStep{path: "./gpu", test: "TestNew"})
		mixed := lane.owes(results, steps, nil, nil)
		failed := lane.owes(results, []laneStep{{path: "./gpu", test: "TestFailed"}}, nil, nil)
		answered := make([]bool, len(steps))
		answered[len(steps)-1] = true
		remaining := lane.owes(results, steps, answered, make([]error, len(steps)))
		if prior.Owed != 4 || mixed.Owed != 5 || mixed.OldestPass != old.LastPassed() ||
			plan.CompareWaited(mixed, prior) >= 0 || plan.CompareWaited(failed, mixed) >= 0 ||
			remaining.Owed != prior.Owed || plan.CompareWaited(remaining, prior) != 0 {
			t.Fatalf("priority or prior pass lost: failed %+v, mixed %+v, prior %+v", failed, mixed, prior)
		}
	})
	lanes := movedReTestFixture(t)
	lanes.run(t, false, false)
	pass := lanes.head
	testcheck.WriteTextFile(t, lanes.root, "gpu/added_test.go", "package gpu\nimport \"testing\"\nfunc TestAdded(t *testing.T) { _ = Value() }\n")
	lanes.land(t, true)
	lanes.wantMovedRun(t, "new kernel beside older kernels", "cuda")
	results := testcheck.Must(plan.ReadTestResults(lanes.kept))(t)
	if result := results[testKey("./gpu", "TestAdded")]; result.Commit != lanes.head || !result.Passed() {
		t.Fatalf("wanted the new test first, got %+v", result)
	}
	owed := testcheck.Must(readLanesOwed(lanes.kept))(t)["cuda"]
	if owed.Owed != len(lanes.gpuTests) || owed.OldestPass.Commit != pass {
		t.Fatalf("yield lost the older kernels: %+v", owed)
	}
	lanes.land(t, true)
	lanes.wantMovedRun(t, "new kernel answered", "journey")
}

// movedReTest is the fixture of TestAMovedReTestRunsTheLaneThatHasWaitedLongestFirst: a repository holding a journey
// and a host lane that execute its core package and a cuda lane of its own package, the record of their results, and
// how many landings it took; a landing while breaks holds fails the cuda lane's first test.
type movedReTest struct {
	root, head string
	previous   string
	kept       processlock.Trunk
	gpuTests   []string
	suites     []landing.CycleLane
	landings   int
	breaks     bool
}

// movedReTestFixture writes and commits the fixture's lanes, every test passing.
func movedReTestFixture(t *testing.T) *movedReTest {
	t.Helper()
	root, _ := fixtureRepository(t)
	lanes := &movedReTest{root: root, kept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)}
	for index := range 6 {
		lanes.gpuTests = append(lanes.gpuTests, fmt.Sprintf("TestKernel%d", index))
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	lanes.write(t, 0, true)
	gpuSource := "package gpu\n\nimport \"testing\"\n"
	for index, test := range lanes.gpuTests {
		body := "_ = Value()"
		if index == 0 {
			body = "if Broken {\n\t\tt.Fatal(\"broken\")\n\t}\n\t" + body
		}
		gpuSource += "\nfunc " + test + "(t *testing.T) {\n\t" + body + "\n}\n"
	}
	testcheck.WriteTextFile(t, root, "gpu/gpu_test.go", gpuSource)
	reader := func(pkg string) string {
		return "// Package " + pkg + " is a fixture.\npackage " + pkg + "\n\nimport \"overgo/core\"\n\n// Value is the fixture's value.\nfunc Value() int { return core.Value() }\n"
	}
	for _, pkg := range []string{"journey", "host"} {
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+".go", reader(pkg))
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+"_test.go", "package "+pkg+"\n\nimport \"testing\"\n\nfunc TestReads(t *testing.T) { _ = Value() }\n")
	}
	lanes.head = commitFixture(t, root, "the fixture's lanes")
	lanes.suites = []landing.CycleLane{
		{Name: "journey", Command: []string{"test", "-count=1"}, Packages: []string{"./journey"}},
		{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./host"}},
		{Name: "cuda", Command: []string{"test", "-count=1"}, Packages: []string{"./gpu"}},
	}
	return lanes
}

// write writes the cuda lane's package at value, broken while breaks holds, and the core package at value where core.
func (lanes *movedReTest) write(t *testing.T, value int, core bool) {
	t.Helper()
	source := func(pkg string, extra string) string {
		return fmt.Sprintf("// Package %s is a fixture.\npackage %s\n\n// Value is the fixture's value.\nfunc Value() int { return %d }\n%s", pkg, pkg, value, extra)
	}
	testcheck.WriteTextFile(t, lanes.root, "gpu/gpu.go", source("gpu", fmt.Sprintf("\n// Broken fails the first kernel test.\nconst Broken = %t\n", lanes.breaks)))
	if core {
		testcheck.WriteTextFile(t, lanes.root, "core/core.go", source("core", ""))
	}
}

// land commits a landing that changes the cuda lane's package, and the core package where core.
func (lanes *movedReTest) land(t *testing.T, core bool) {
	t.Helper()
	lanes.landings++
	lanes.write(t, lanes.landings, core)
	lanes.head = commitFixture(t, lanes.root, fmt.Sprintf("landing %d changes the cuda lane's package", lanes.landings))
}

// run runs the re-test at head, a newer commit due before each test after the first when moved, a failure expected
// where fails, and answers the lanes a test of which it ran.
func (lanes *movedReTest) run(t *testing.T, moved, fails bool) []string {
	t.Helper()
	selected := Plan{Suites: lanes.suites, LanesKept: lanes.kept, Standing: testcheck.Must(reachedStanding(t.Context(), lanes.root, lanes.kept))(t)}
	if moved {
		yieldAfterTest(&selected)
	}
	var out bytes.Buffer
	if err := executeRun(t.Context(), &out, lanes.root, "C:/stores/selected", nil, selected, scopeLanes); (err != nil) != fails && !moved {
		t.Fatalf("the unmoved run of the lanes ended %v, want a failure %t\n%s", err, fails, out.String())
	}
	var reached []string
	for _, result := range testcheck.Must(plan.ReadTestResults(lanes.kept))(t) {
		if result.Commit == lanes.head && result.Lane != "" && !slices.Contains(reached, result.Lane) {
			reached = append(reached, result.Lane)
		}
	}
	slices.Sort(reached)
	return reached
}

// Check both the first lane and the exact set of outstanding skips.
// These commits touch every test. No test can miss two sweeps.
func (lanes *movedReTest) wantMovedRun(t *testing.T, said, lane string) {
	t.Helper()
	reached := lanes.run(t, true, false)
	results := testcheck.Must(plan.ReadTestResults(lanes.kept))(t)
	var first plan.TestResult
	for key, result := range results {
		if result.Lane == "" {
			continue
		}
		ran := result.Commit == lanes.head
		if ran && (first.Ended.IsZero() || result.Ended.Before(first.Ended)) {
			first = result
		}
		if !ran && lanes.previous != "" && result.Commit != lanes.previous {
			t.Fatalf("%s: %s missed two sweeps", said, key)
		}
	}
	lanes.previous = lanes.head
	if first.Lane != lane {
		t.Fatalf("%s ran %v starting with %s, want %s", said, reached, first.Lane, lane)
	}
}
