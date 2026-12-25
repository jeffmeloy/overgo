package main

import (
	"bytes"
	"errors"
	"os"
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

// TestAYieldTakesNoMoreTurns checks for a newer commit before planning and on either side of each resource wait.
// Only work finished before the yield earns a result (SQA-438, SQA-805).
func TestAYieldTakesNoMoreTurns(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	tests := map[string]string{"first": "func TestOne(t *testing.T) {}\n", "second": "func TestTwo(t *testing.T) {}\n\nfunc TestThree(t *testing.T) {}\n"}
	for pkg, body := range tests {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(root, pkg), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, pkg, pkg+"_test.go"), []byte("package "+pkg+"\n\nimport \"testing\"\n\n"+body), 0o644))
	}
	commitFixture(t, root, "the fixture's packages")
	for _, tc := range []struct {
		due                              string
		planned, machines, cards, passed int
	}{
		{"entry", 0, 0, 0, 0},
		{"planning", 1, 0, 0, 0},
		{"machine", 3, 1, 0, 0},
		{"card", 3, 1, 1, 0},
		{"finished", 3, 1, 1, 1},
	} {
		t.Run(tc.due, func(t *testing.T) {
			due := tc.due == "entry"
			planned, machines, cards := 0, 0, 0
			lanes := Plan{
				LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
				Yields:    func() (string, bool, error) { return "newer", due, nil },
				Standing: func(lane, pkg, test string) landing.Standing {
					planned++
					due = due || tc.due == "planning"
					return landing.Standing{}
				},
				SharesMachine: func(_ string, work func() error) error {
					machines++
					due = due || tc.due == "machine"
					return work()
				},
				HoldsCard: func(_ processcontrol.TurnRequest, work func(func(time.Duration) bool) error) error {
					cards++
					due = due || tc.due == "card"
					err := work(oneTestATurn)
					due = due || tc.due == "finished"
					return err
				},
			}
			for _, pkg := range []string{"first", "second"} {
				lanes.Suites = append(lanes.Suites, landing.CycleLane{Name: pkg, Command: []string{"test", "-count=1"}, Packages: []string{"./" + pkg}, Environment: []string{"OVERGO_CUDA_TEST=1"}})
			}
			var out bytes.Buffer
			err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
			results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
			if planned != tc.planned || machines != tc.machines || cards != tc.cards || !errors.Is(err, processcontrol.ErrIncompleteRun) || len(results) != 2*tc.passed {
				t.Fatalf("planned %d, machine %d, card %d, results %+v, ended %v, want %+v and incomplete\n%s", planned, machines, cards, results, err, tc, out.String())
			}
			// A lane says the commit it passes tests over for once, however many it passes over: the second lane passes over two.
			if said, want := strings.Count(out.String(), "passes over each test newer reaches"), 2*tc.machines-tc.passed; said != want {
				t.Errorf("the lanes said the commit they pass tests over for %d times; want once a lane that passes any over, %d\n%s", said, want, out.String())
			}
		})
	}
}

// TestYieldAfterCommitAttemptSkipsCardTurn covers a newer commit arriving inside card admission (SQA-805).
func TestYieldAfterCommitAttemptSkipsCardTurn(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	passingPackages(t, root, "card")
	commitFixture(t, root, "the card lane")
	due := false
	queued := 0
	lanes := Plan{
		LanesKept: testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t),
		Suites:    []landing.CycleLane{{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./card"}, Environment: []string{"OVERGO_CUDA_TEST=1"}}},
		Yields:    func() (string, bool, error) { return "newer", due, nil },
		HoldsCard: func(request processcontrol.TurnRequest, work func(func(time.Duration) bool) error) error {
			due = true
			release, _, err := request.TakeCardShare(processcontrol.CardTurnPrefix + testcheck.MachineName("yield-attempt"))
			if err != nil {
				return err
			}
			queued++
			return errors.Join(work(oneTestATurn), release())
		},
	}
	var out bytes.Buffer
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	if !due || queued != 0 || !errors.Is(err, processcontrol.ErrIncompleteRun) || len(results) != 0 {
		t.Fatalf("due %t, queued %d times, results %+v, ended %v, want yield before queue with no credit\n%s", due, queued, results, err, out.String())
	}
}
