package processcontrol

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

const waiterWatchHelperEnv = "OVERGO_TURN_WAITER_WATCH_HELPER"

// TestWatchTurnWaitersNotifiesHolder holds WatchTurnWaiters to event-driven notification (SQA-589):
// while a parent holds a named turn, WatchTurnWaiters fires as soon as a child process attempts
// TakeTurn on that turn, and once the holder gives the turn up the child takes it and exits cleanly.
func TestWatchTurnWaitersNotifiesHolder(t *testing.T) {
	if name := os.Getenv(waiterWatchHelperEnv); name != "" {
		release := testcheck.Must(TakeTurn(name, "waiter helper", io.Discard))(t)
		testcheck.NoError(t, release())
		return
	}
	testcheck.SetenvUnlogged(t, envsetting.TurnEnvironment, "")
	turnName := testcheck.MachineName("waiter-watch")
	release := testcheck.Must(TakeTurn(turnName, "holder", io.Discard))(t)
	defer func() { _ = release() }()

	waited := make(chan struct{})
	stop := testcheck.Must(WatchTurnWaiters(func() { close(waited) }))(t)
	defer stop()

	exe := testcheck.Must(os.Executable())(t)
	childEnv := slices.DeleteFunc(os.Environ(), func(v string) bool { return strings.HasPrefix(v, envsetting.TurnEnvironment+"=") })
	childDone := make(chan error, 1)
	go func() {
		var out bytes.Buffer
		receipt, runErr := Run(t.Context(), Command{
			Path:   exe,
			Args:   []string{"-test.run=^TestWatchTurnWaitersNotifiesHolder$"},
			Env:    append(childEnv, waiterWatchHelperEnv+"="+turnName),
			Stdout: &out,
			Stderr: &out,
		})
		if runErr != nil {
			childDone <- fmt.Errorf("%w: %s", runErr, out.String())
			return
		}
		if receipt.ExitCode != 0 {
			childDone <- fmt.Errorf("exit %d: %s", receipt.ExitCode, out.String())
			return
		}
		childDone <- nil
	}()

	select {
	case <-waited:
	case childErr := <-childDone:
		t.Fatalf("waiter child exited before WatchTurnWaiters fired: %v", childErr)
	case <-t.Context().Done():
		t.Fatal("WatchTurnWaiters did not notify holder before context ended")
	}
	stop()
	testcheck.NoError(t, release())
	testcheck.NoError(t, <-childDone)
}
