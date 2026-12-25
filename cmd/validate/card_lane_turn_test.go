package main

import (
	"bytes"
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestACardLaneRunsInTheCardsTurn holds a run of the cycle's lanes to holding the card's turn while a lane on the card
// runs, and only then (cycle-lanes/lane-turn): a direct run of the lanes beside a Wan render held none, so each of its
// card tests created its context in the turn alone and waited out one of the render's pictures, every diffusionimage
// test about four minutes of it. The turn is one test's (card-after-each-test): a lane with a second card test owed
// gives it up as its first test ends, where a run that waits takes it.
func TestACardLaneRunsInTheCardsTurn(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	passingPackages(t, root, "card", "again", "host")
	commitFixture(t, root, "the fixture's packages")
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	var out bytes.Buffer
	var held []string
	lanes := Plan{
		LanesKept: trunk,
		Standing:  func(_, _, _ string) landing.Standing { return landing.Standing{} },
		Suites: []landing.CycleLane{
			{Name: "card", Command: []string{"test", "-count=1"}, Packages: []string{"./card", "./again"}, Environment: []string{"OVERGO_CUDA_TEST=1"}},
			{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./host"}},
		},
		HoldsCard: func(request processcontrol.TurnRequest, work func() error) error {
			err := work()
			held = append(held, fmt.Sprintf("%s until %d of its tests passed", request.Purpose, strings.Count(out.String(), "pass\t")))
			return err
		},
	}
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes))
	want := []string{"the cycle lane card until 1 of its tests passed", "the cycle lane card until 2 of its tests passed"}
	if !slices.Equal(held, want) {
		t.Fatalf("the card was held by %q; want %q: the card lane's turn alone, given up after each test\n%s", held, want, out.String())
	}
}

// TestCycleCardTurnFollowsExecutedWork checks a mixed package in a clean re-test.
// Each step takes the machine and, but for the step that used only the CPU, a turn of the card, and every step runs
// once.
func TestCycleCardTurnFollowsExecutedWork(t *testing.T) {
	t.Parallel()
	root, previous := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "mixed/host.go", "package mixed\nfunc Run() int { return 1 }\n")
	names := []string{"TestDevice", "TestHost", "TestInitOnly", "TestMissing", "TestOldCommit", "TestSpawn", "TestStale"}
	source := "package mixed\nimport \"testing\"\n"
	for _, name := range names {
		source += "func " + name + "(t *testing.T) { Run() }\n"
	}
	testcheck.WriteTextFile(t, root, "mixed/mixed_test.go", source)
	head := commitFixture(t, root, "mixed package")
	machine := plan.MachineIdentity()
	const pkg = "./mixed"
	results := map[string]plan.TestResult{}
	reaches := map[string]plan.ExecutedReach{}
	for _, name := range names {
		key := testKey(pkg, name)
		results[key] = plan.TestResult{Commit: head, Lane: "models"}
		reach := plan.ExecutedReach{Commit: head, Machine: machine, Functions: []string{"internal/cuda/cublas/cublas_cuda.go init", "mixed/host.go Run"}}
		switch name {
		case "TestDevice":
			reach.Functions = append(reach.Functions, "internal/cuda/driver/driver_cuda.go Library.ContextCreate")
		case "TestInitOnly":
			reach.Functions = reach.Functions[:1]
		case "TestMissing":
			continue
		case "TestOldCommit":
			reach.Commit = previous
		case "TestSpawn":
			reach.Spawns = true
		case "TestStale":
			reach.Machine = "another machine"
		}
		reaches[key] = reach
	}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, results))
	testcheck.NoError(t, plan.RecordTestReaches(trunk, reaches))
	var turns []bool
	selected := Plan{
		LanesKept: trunk,
		Standing:  func(_, _, _ string) landing.Standing { return landing.Standing{} },
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{pkg}, Environment: []string{"OVERGO_CUDA_TEST=1"}}},
		SharesMachine: func(_ string, work func() error) error {
			turns = append(turns, false)
			return work()
		},
		HoldsCard: func(_ processcontrol.TurnRequest, work func() error) error {
			turns[len(turns)-1] = true
			return work()
		},
	}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "", nil, selected, scopeLanes))
	if want := []bool{true, false, true, true, true, true, true}; !slices.Equal(turns, want) {
		t.Fatalf("card turns = %v, want %v: every step except TestHost on the card\n%s", turns, want, out.String())
	}
	// go test names a package by its import path, and the results set above stand under the lane's own spelling.
	passed := 0
	for _, name := range names {
		if result := testcheck.Must(plan.ReadTestResults(trunk))(t)["overgo/mixed "+name]; result.Commit == head && !result.Failed {
			passed++
		}
	}
	if ran := strings.Count(out.String(), "pass\tovergo/mixed"); passed != len(names) || ran != len(names) {
		t.Errorf("%d of %d tests are kept as passes and %d ran, want each once", passed, len(names), ran)
	}
	kept := testcheck.Must(plan.ReadTestReach(trunk))(t)
	if got := slices.Collect(kept[testKey(pkg, "TestHost")].Functions()); !slices.Equal(got, []string{"mixed/host.go Run"}) {
		t.Fatalf("CPU re-test recorded %v\n%s", got, out.String())
	}
}
