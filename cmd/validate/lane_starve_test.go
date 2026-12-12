package main

import (
	"bytes"
	"fmt"
	"slices"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestAMovedReTestRunsTheLaneThatHasWaitedLongestFirst runs the re-test over a sequence of landings, each arriving while
// the run's first test runs, so every run is moved before its second (retest-no-lane-starves). Every landing changes the
// cuda lane's package and the core package the journey and host lanes execute, so each lane owes a run at every commit,
// as e85d9d0e3 owed 445 of the cuda lane's 494 tests. The lanes run, from the records alone and nothing kept of the runs
// before, the lane whose owed tests have waited longest for a verdict first (plan.CompareWaited): the journey lane, whose
// pass is the oldest, then the host lane, then the cuda lane until none of its passes from before is left, one test a
// run, then the journey and host lanes again, the cuda lane after them. Ordered by an edit and the walls per test, the
// cuda lane, edited at each landing, went first at all 15 landings of 2026-12-12 02:54 to 04:50, and model-journey was
// never reached.
func TestAMovedReTestRunsTheLaneThatHasWaitedLongestFirst(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	var gpuTests []string
	for index := range 6 {
		gpuTests = append(gpuTests, fmt.Sprintf("TestKernel%d", index))
	}
	value := func(pkg string, value int) string {
		return fmt.Sprintf("// Package %s is a fixture.\npackage %s\n\n// Value is the fixture's value.\nfunc Value() int { return %d }\n", pkg, pkg, value)
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "core/core.go", value("core", 0))
	testcheck.WriteTextFile(t, root, "gpu/gpu.go", value("gpu", 0))
	gpuSource := "package gpu\n\nimport \"testing\"\n"
	for _, test := range gpuTests {
		gpuSource += "\nfunc " + test + "(t *testing.T) { _ = Value() }\n"
	}
	testcheck.WriteTextFile(t, root, "gpu/gpu_test.go", gpuSource)
	reader := func(pkg string) string {
		return "// Package " + pkg + " is a fixture.\npackage " + pkg + "\n\nimport \"overgo/core\"\n\n// Value is the fixture's value.\nfunc Value() int { return core.Value() }\n"
	}
	for _, pkg := range []string{"journey", "host"} {
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+".go", reader(pkg))
		testcheck.WriteTextFile(t, root, pkg+"/"+pkg+"_test.go", "package "+pkg+"\n\nimport \"testing\"\n\nfunc TestReads(t *testing.T) { _ = Value() }\n")
	}
	head := commitFixture(t, root, "the fixture's lanes")
	kept := t.TempDir()
	suites := []landing.CycleLane{
		{Name: "journey", Command: []string{"test", "-count=1"}, Packages: []string{"./journey"}},
		{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./host"}},
		{Name: "cuda", Command: []string{"test", "-count=1"}, Packages: []string{"./gpu"}},
	}
	// run runs the re-test at head, the root's HEAD, a newer commit due before each test after the first when moved,
	// and answers the lanes a test of which it ran.
	run := func(head string, moved bool) []string {
		t.Helper()
		lanes := Plan{Suites: suites, LanesKept: kept, Standing: testcheck.Must(reachedStanding(t.Context(), root, kept))(t)}
		if moved {
			asked := 0
			lanes.Yields = func() (string, bool) { asked++; return "the next landing", asked > 1 }
		}
		var out bytes.Buffer
		if err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes); err != nil && !moved {
			t.Fatalf("the first run of the lanes ended %v\n%s", err, out.String())
		}
		var reached []string
		for _, result := range testcheck.Must(plan.ReadTestResults(kept))(t) {
			if result.Commit == head && result.Lane != "" && !slices.Contains(reached, result.Lane) {
				reached = append(reached, result.Lane)
			}
		}
		slices.Sort(reached)
		return reached
	}
	run(head, false)
	want := append([]string{"journey", "host"}, slices.Repeat([]string{"cuda"}, len(gpuTests))...)
	want = append(want, "journey", "host", "cuda")
	for index, lane := range want {
		testcheck.WriteTextFile(t, root, "gpu/gpu.go", value("gpu", index+1))
		testcheck.WriteTextFile(t, root, "core/core.go", value("core", index+1))
		head = commitFixture(t, root, fmt.Sprintf("landing %d changes the cuda lane's package and the core package", index+1))
		if reached := run(head, true); !slices.Equal(reached, []string{lane}) {
			t.Fatalf("run %d of %d, moved by a landing during its first test, ran tests of %v; want the %s lane's alone, its owed tests waiting longest\nowed: %+v",
				index+1, len(want), reached, lane, testcheck.Must(plan.ReadLanesOwed(kept))(t))
		}
	}
}
