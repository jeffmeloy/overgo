package main

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

const laneWaiterHelperEnv = "OVERGO_LANE_WAITER_HELPER"

// TestCycleLanePausesRunningTestForTurnWaiter holds SQA-589: when a cycle lane runs a long test
// holding a turn and another process waits for that turn, the lane stops the running test at once,
// leaves that test due in test_passes.json (neither passed nor failed), yields the turn to the
// waiter, and takes the turn again for the next test afterwards.
func TestCycleLanePausesRunningTestForTurnWaiter(t *testing.T) {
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

func TestBlocksUntilPaused(t *testing.T) {
	t.Parallel()
	conn, err := net.Dial("tcp", %q)
	if err != nil {
		t.Fatal(err)
	}
	_ = conn.Close()
	<-t.Context().Done()
}
`, listener.Addr().String())), 0o644))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "fast"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "fast", "fast_test.go"), []byte(`package fast

import "testing"

func TestRunsAfterWaiter(t *testing.T) {}
`), 0o644))

	turnName := fmt.Sprintf("overgo-test-lane-waiter-%d-%d", os.Getpid(), time.Now().UnixNano())
	exe := testcheck.Must(os.Executable())(t)
	waiterDone := make(chan error, 1)
	go func() {
		conn, err := listener.Accept()
		if err != nil {
			waiterDone <- err
			return
		}
		_ = conn.Close()
		var out bytes.Buffer
		childEnv := slices.DeleteFunc(os.Environ(), func(v string) bool { return strings.HasPrefix(v, processcontrol.TurnEnvironment+"=") })
		receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
			Path:   exe,
			Args:   []string{"-test.run=^TestCycleLanePausesRunningTestForTurnWaiter$"},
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
		Suites: []SelectedSuite{{
			Lane:      "models",
			Arguments: []string{"test", "-count=1", "./slow", "./fast"},
			Each:      [][]string{{"test", "-count=1", "./slow"}, {"test", "-count=1", "./fast"}},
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
	err := executeRun(t.Context(), &out, root, "C:/stores/selected", nil, lanes, scopeLanes)
	testcheck.NoError(t, <-waiterDone)
	if !errors.Is(err, processcontrol.ErrIncompleteRun) {
		t.Fatalf("paused lane returned %v; want ErrIncompleteRun\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "pauses TestBlocksUntilPaused for a waiter on the turn, leaving it due") {
		t.Fatalf("expected pause message in output:\n%s", out.String())
	}
	results := plan.ReadTestResults(lanes.LanesKept)
	if _, recorded := results["fixture/slow TestBlocksUntilPaused"]; recorded {
		t.Fatalf("paused test was recorded in test_passes.json: %+v; want it left due", results)
	}
	fast, ok := results["fixture/fast TestRunsAfterWaiter"]
	if !ok || fast.Failed || fast.Commit != head {
		t.Fatalf("second test after waiter = %+v (ok=%t), want passing at %s", fast, ok, head)
	}
	lane, ok := results[plan.LaneTest("models")]
	if !ok || lane.Failed || !lane.Yielded || lane.Commit != head {
		t.Fatalf("yielded lane record = %+v (ok=%t), want Yielded=true Failed=false at %s", lane, ok, head)
	}
}
