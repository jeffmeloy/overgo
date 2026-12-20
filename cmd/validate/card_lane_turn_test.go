package main

import (
	"bytes"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// oneTestATurn is a turn of the card that goes on to no further test, as one nobody had to wait for (goesOn).
func oneTestATurn(time.Duration) bool { return false }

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
		HoldsCard: func(request processcontrol.TurnRequest, work func(func(time.Duration) bool) error) error {
			held = append(held, request.Purpose)
			return work(oneTestATurn)
		},
	}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes))
	if !slices.Equal(held, []string{"the cycle lane card"}) {
		t.Fatalf("the run held the card's turn for %q; want the card lane's alone", held)
	}
}

// TestCycleCardTurnFollowsExecutedWork checks a mixed package in a clean re-test.
// Each turn still takes the machine, including the one of the step that used only the CPU. A turn that may go on runs
// the card's steps that follow in it, up to the step that uses only the CPU, and every step runs once either way
// (SQA-935). It goes on until it has held the card as long as it waited, and never past the lane's
// longest test on record.
func TestCycleCardTurnFollowsExecutedWork(t *testing.T) {
	t.Parallel()
	const longest = 5 * time.Minute
	if goesOn(time.Hour, 0, 0) {
		t.Error("a turn of a lane with no test on record goes on")
	}
	for _, tc := range []struct {
		waited, held time.Duration
		goes         bool
	}{{0, time.Millisecond, false}, {time.Minute, time.Second, true}, {time.Minute, time.Minute, false}, {time.Hour, longest - 1, true}, {time.Hour, longest, false}} {
		if goesOn(tc.waited, tc.held, longest) != tc.goes {
			t.Errorf("a turn held %v after a wait of %v goes on: %t, want %t", tc.held, tc.waited, !tc.goes, tc.goes)
		}
	}
	t.Run("one test a turn", func(t *testing.T) { cardTurns(t, oneTestATurn, []bool{true, false, true, true, true, true, true}) })
	t.Run("a turn goes on", func(t *testing.T) { cardTurns(t, func(time.Duration) bool { return true }, []bool{true, false, true}) })
}

// cardTurns runs the mixed package's lane with a turn of the card that goes on as more says, and checks which turns of
// the machine took the card.
func cardTurns(t *testing.T, more func(time.Duration) bool, want []bool) {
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
		HoldsCard: func(_ processcontrol.TurnRequest, work func(func(time.Duration) bool) error) error {
			turns[len(turns)-1] = true
			return work(more)
		},
	}
	var out bytes.Buffer
	testcheck.NoError(t, executeRun(t.Context(), &out, root, "", nil, selected, scopeLanes))
	if !slices.Equal(turns, want) {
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
