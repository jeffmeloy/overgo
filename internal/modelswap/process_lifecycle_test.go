package modelswap

import (
	"os"
	"testing"
	"time"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestExternalProcessLifecycle proves the launcher child type rides
// the shared supervisor: a long-running child under containment is
// terminated and reaped by Stop, tree included.
func TestExternalProcessLifecycle(t *testing.T) {
	if os.Getenv("OVERGO_MODELSWAP_SLEEP_HELPER") == "1" {
		select {}
	}
	self := testcheck.Must(os.Executable())(t)
	supervised := testcheck.Must(processcontrol.Start(t.Context(), processcontrol.Command{
		Path: self,
		Args: []string{"-test.run=^TestExternalProcessLifecycle$"},
		Env:  append(os.Environ(), "OVERGO_MODELSWAP_SLEEP_HELPER=1"),
	}))(t)
	exited := make(chan error, 1)
	go func() {
		_, waitErr := supervised.Wait(t.Context())
		exited <- waitErr
		close(exited)
	}()
	process := &serverProcess{supervised: supervised, exited: exited, url: "http://127.0.0.1:0"}
	start := time.Now()
	testcheck.NoError(t, process.Stop())
	if time.Since(start) > 10*time.Second {
		t.Fatal("stop did not terminate the child promptly")
	}
	select {
	case <-supervised.Done():
	default:
		t.Fatal("stop returned before the tree reached a terminal state")
	}
}
