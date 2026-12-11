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

// TestNoLaneIsStarvedByOneThatYields runs the re-test over a sequence of landings, each arriving while the run's first
// test runs, so every run yields before its second (SQA-763). The cuda lane's six tests of 50 ms owe a run for a change
// to their package; the journey lane's one test of 150 ms owes one for a change to its own package and, with the host
// lane's one quick test, to the core package both execute; each later landing changes core alone. Ordered by the walls
// their due tests last took, summed, the journey lane, dearer per test, ran first at every landing and the cuda lane
// was never reached, as model-journey yielded at five landings in a row while the cuda tests of two changes to the
// CUDA driver waited. The lanes run, from the records alone and nothing kept of the runs before:
//   - the cuda lane first at every landing until it owes nothing, its owed tests one fewer each run: a yield loses no
//     finished work, since a pass at an earlier commit stays current where the later landings reach nothing it executed;
//     so it is paid within as many runs as it has tests;
//   - then the journey lane, which holds a package edited since its test last ran, before the host lane, cheaper but
//     holding none;
//   - then the host lane, cheaper per test than the journey lane, neither holding an edited package once the journey
//     lane passed;
//
// and the journey lane's debt stays in sight while the cuda lane runs: one test owed, its last pass the first run's.
func TestNoLaneIsStarvedByOneThatYields(t *testing.T) {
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
	gpuSource := "package gpu\n\nimport (\n\t\"testing\"\n\t\"time\"\n)\n"
	for _, test := range gpuTests {
		gpuSource += "\nfunc " + test + "(t *testing.T) {\n\ttime.Sleep(50 * time.Millisecond)\n\t_ = Value()\n}\n"
	}
	testcheck.WriteTextFile(t, root, "gpu/gpu_test.go", gpuSource)
	reader := func(pkg string) string {
		return "// Package " + pkg + " is a fixture.\npackage " + pkg + "\n\nimport \"overgo/core\"\n\n// Value is the fixture's value.\nfunc Value() int { return core.Value() }\n"
	}
	testcheck.WriteTextFile(t, root, "journey/journey.go", reader("journey"))
	testcheck.WriteTextFile(t, root, "journey/journey_test.go", "package journey\n\nimport (\n\t\"testing\"\n\t\"time\"\n)\n\n"+
		"func TestJourney(t *testing.T) {\n\ttime.Sleep(150 * time.Millisecond)\n\t_ = Value()\n}\n")
	testcheck.WriteTextFile(t, root, "host/host.go", reader("host"))
	testcheck.WriteTextFile(t, root, "host/host_test.go", "package host\n\nimport \"testing\"\n\nfunc TestHost(t *testing.T) { _ = Value() }\n")
	first := commitFixture(t, root, "the fixture's lanes")
	kept := t.TempDir()
	suites := []landing.CycleLane{
		{Name: "journey", Command: []string{"test", "-count=1"}, Packages: []string{"./journey"}},
		{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./host"}},
		{Name: "cuda", Command: []string{"test", "-count=1"}, Packages: []string{"./gpu"}},
	}
	// run runs the re-test at head, the root's HEAD, a newer commit due before each test after the first when yields,
	// and answers the lanes a test of which it ran.
	run := func(head string, yields bool) []string {
		t.Helper()
		lanes := Plan{Suites: suites, LanesKept: kept, Standing: testcheck.Must(reachedStanding(t.Context(), root, kept))(t)}
		if yields {
			asked := 0
			lanes.Yields = func() (string, bool) { asked++; return "the next landing", asked > 1 }
		}
		var out bytes.Buffer
		if err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes); err != nil && !yields {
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
	run(first, false)
	testcheck.WriteTextFile(t, root, "gpu/gpu.go", value("gpu", 1))
	testcheck.WriteTextFile(t, root, "core/core.go", value("core", 1))
	testcheck.WriteTextFile(t, root, "journey/journey.go", reader("journey")+"\n// Edited is a change to the journey lane's package.\nconst Edited = true\n")
	head := commitFixture(t, root, "a landing changes the cuda, journey and core packages")
	want := slices.Repeat([]string{"cuda"}, len(gpuTests))
	want = append(want, "journey", "host")
	for index, lane := range want {
		reached := run(head, true)
		owed := testcheck.Must(plan.ReadLanesOwed(kept))(t)
		if !slices.Equal(reached, []string{lane}) {
			t.Fatalf("run %d of %d, a landing arriving during its first test, ran tests of %v; want the %s lane's alone\nowed: %+v", index+1, len(want), reached, lane, owed)
		}
		if index < len(gpuTests) {
			if cuda := owed["cuda"]; cuda.Owed != len(gpuTests)-index-1 {
				t.Errorf("after run %d the cuda lane owes %d of its %d tests; want %d, what it ran before kept", index+1, cuda.Owed, len(gpuTests), len(gpuTests)-index-1)
			}
			if journey := owed["journey"]; journey.Owed != 1 || journey.OldestPass.Commit != first {
				t.Errorf("after run %d the journey lane's debt reads %+v; want its one test owed, its oldest pass at %.12s", index+1, journey, first)
			}
		}
		testcheck.WriteTextFile(t, root, "core/core.go", value("core", index+2))
		head = commitFixture(t, root, fmt.Sprintf("landing %d changes the core package", index+2))
	}
}
