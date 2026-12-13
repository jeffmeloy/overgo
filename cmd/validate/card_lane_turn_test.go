package main

import (
	"bytes"
	"slices"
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
// test about four minutes of it, where a landing's lanes hold the turn once.
func TestACardLaneRunsInTheCardsTurn(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	passingPackages(t, root, "card", "host")
	var held []string
	lanes := Plan{
		Suites: []landing.CycleLane{
			{Name: "card", Command: []string{"test", "-count=1"}, Packages: []string{"./card"}, Environment: []string{"OVERGO_CUDA_TEST=1"}},
			{Name: "host", Command: []string{"test", "-count=1"}, Packages: []string{"./host"}},
		},
		HoldsCard: func(request processcontrol.TurnRequest, work func() error) error {
			held = append(held, request.Purpose)
			return work()
		},
	}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes))
	if !slices.Equal(held, []string{"the cycle lane card"}) {
		t.Fatalf("the run held the card's turn for %q; want the card lane's alone", held)
	}
}

// TestCycleCardTurnFollowsExecutedWork checks a mixed package in a clean re-test.
// Each step still takes the machine, including the one that used only the CPU.
func TestCycleCardTurnFollowsExecutedWork(t *testing.T) {
	t.Parallel()
	root, previous := fixtureRepository(t)
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "mixed/host.go", "package mixed\nfunc Run() int { return 1 }\n")
	names := []string{"TestCPU", "TestDevice", "TestInitOnly", "TestMissing", "TestOldCommit", "TestSpawn", "TestStale"}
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
	if !slices.Equal(turns, []bool{false, true, true, true, true, true, true}) {
		t.Fatalf("card turns = %v, want every step except TestCPU to hold one\n%s", turns, out.String())
	}
	kept := testcheck.Must(plan.ReadTestReach(trunk))(t)
	if got := slices.Collect(kept[testKey(pkg, "TestCPU")].Functions()); !slices.Equal(got, []string{"mixed/host.go Run"}) {
		t.Fatalf("CPU re-test recorded %v\n%s", got, out.String())
	}
}
