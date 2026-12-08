package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"overgo/internal/landing"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

const laneWaiterHelperEnv = "OVERGO_LANE_WAITER_HELPER"

// TestAHandoffKeepsTheRunningTestsResult holds a lane run that holds a turn to running its test to the end though
// another process waits for the turn (long-runs-resume-by-case): the test that runs as the waiter comes ends and is kept
// as it ended, the turn passes to the waiter between tests, and the next test runs after it, the lane finishing. The
// running test had been stopped at once and left due (SQA-589), and run again from its start, four GPU judge tests on
// 2026-12-06 among them.
func TestAHandoffKeepsTheRunningTestsResult(t *testing.T) {
	if turnName := os.Getenv(laneWaiterHelperEnv); turnName != "" {
		release := testcheck.Must(processcontrol.TakeTurn(turnName, "waiting landing", io.Discard))(t)
		testcheck.NoError(t, release())
		return
	}
	origTurns, hadTurns := syscall.Getenv(processcontrol.TurnEnvironment)
	testcheck.NoError(t, os.Unsetenv(processcontrol.TurnEnvironment))
	t.Cleanup(func() {
		if hadTurns {
			_ = os.Setenv(processcontrol.TurnEnvironment, origTurns)
		} else {
			_ = os.Unsetenv(processcontrol.TurnEnvironment)
		}
	})
	root, head := fixtureRepository(t)
	noopStop := testcheck.Must(processcontrol.WatchTurnWaiters(func() {}))(t)
	noopStop()
	listener := testcheck.Must(net.Listen("tcp", "127.0.0.1:0"))(t)
	defer listener.Close()

	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "slow"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "slow", "slow_test.go"), []byte(fmt.Sprintf(`package slow

import (
	"net"
	"testing"
)

func TestRunsAsTheWaiterComes(t *testing.T) {
	t.Parallel()
	conn, err := net.Dial("tcp", %q)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_, _ = conn.Read(make([]byte, 1))
}
`, listener.Addr().String())), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "fast"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "fast", "fast_test.go"), []byte(`package fast

import "testing"

func TestRunsAfterWaiter(t *testing.T) {}
`), 0o644))

	const turnName = "overgo-test-lane-waiter"
	exe := testcheck.Must(os.Executable())(t)
	waiterDone := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			waiterDone <- err
			return
		}
		// The running test ends once the waiter waits, as a long test's work ends while a commit waits for the turn.
		stop, err := processcontrol.WatchTurnWaiters(func() { _ = conn.Close() })
		if err != nil {
			waiterDone <- err
			return
		}
		defer stop()
		var out bytes.Buffer
		childEnv := slices.DeleteFunc(os.Environ(), func(v string) bool { return strings.HasPrefix(v, processcontrol.TurnEnvironment+"=") })
		receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
			Path:   exe,
			Args:   []string{"-test.run=^TestAHandoffKeepsTheRunningTestsResult$"},
			Env:    append(childEnv, laneWaiterHelperEnv+"="+turnName),
			Stdout: &out,
			Stderr: &out,
		})
		if err != nil {
			waiterDone <- fmt.Errorf("%w: %s", err, out.String())
			return
		}
		if receipt.ExitCode != 0 {
			waiterDone <- fmt.Errorf("exit %d: %s", receipt.ExitCode, out.String())
			return
		}
		waiterDone <- nil
	}()

	lanes := Plan{
		Suites: []landing.CycleLane{{
			Name:    "models",
			Command: []string{"test", "-count=1"}, Packages: []string{"./slow", "./fast"},
		}},
		LanesKept: t.TempDir(),
		TakesTurns: func(purpose string, outer func(func() error) error, steps []func() error) error {
			for index, step := range steps {
				err := outer(func() error {
					release, err := processcontrol.TakeTurn(turnName, fmt.Sprintf("%s, %d of %d", purpose, index+1, len(steps)), io.Discard)
					if err != nil {
						return err
					}
					ran := step()
					return errors.Join(ran, processcontrol.YieldTurn(turnName, release))
				})
				if err != nil {
					return err
				}
			}
			return nil
		},
	}

	var out bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	testcheck.NoError(t, <-waiterDone)
	if err != nil {
		t.Fatalf("a lane run handing its turn to a waiter between tests ended %v; want it finished\n%s", err, out.String())
	}
	results := testcheck.Must(plan.ReadTestResults(lanes.LanesKept))(t)
	for _, key := range []string{"fixture/slow TestRunsAsTheWaiterComes", "fixture/fast TestRunsAfterWaiter", plan.LaneTest("models")} {
		if result, kept := results[key]; !kept || result.Failed || result.Yielded || result.Commit != head {
			t.Errorf("%s is kept as %+v (kept %t); want a pass at %s", key, result, kept, head)
		}
	}
}
