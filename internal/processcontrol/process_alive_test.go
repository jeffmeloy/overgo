package processcontrol

import (
	"io/fs"
	"os"
	"os/exec"
	"syscall"
	"testing"

	"overgo/internal/testcheck"
)

// TestProcessAlive holds the liveness probe: the test's own process is
// alive, an exited child is not, and a non-positive pid never is.
func TestProcessAlive(t *testing.T) {
	t.Parallel()
	if !ProcessAlive(os.Getpid()) {
		t.Fatal("the running test process was reported dead")
	}
	if ProcessAlive(0) || ProcessAlive(-1) {
		t.Fatal("a non-positive pid was reported alive")
	}
	executable := testcheck.Must(os.Executable())(t)
	child := exec.Command(executable, "-test.run=^$")
	testcheck.NoError(t, child.Run())
	if ProcessAlive(child.Process.Pid) {
		t.Fatal("an exited child was reported alive")
	}
}

// TestAProcessReapedBetweenItsChecksIsGone holds the liveness probe to a process reaped after it answered signal 0
// (output-limit-flake): its stat gone, or the read refused for a process that has ended, it is gone, as a zombie or a
// dead state is, where it had read as running, and a terminated tool's descendant, reaped by the subreaper between the
// two checks, as surviving its tree's termination under load. A running state, or a read that fails otherwise, keeps
// the signal's answer.
func TestAProcessReapedBetweenItsChecksIsGone(t *testing.T) {
	t.Parallel()
	gone := &fs.PathError{Op: "open", Path: "/proc/1/stat", Err: syscall.ENOENT}
	for name, read := range map[string]struct {
		stat    string
		err     error
		running bool
	}{
		"reaped before the read": {err: gone, running: false},
		"ended during the read":  {err: syscall.ESRCH, running: false},
		"a zombie":               {stat: "7 (tool (x)) Z 1 7", running: false},
		"dead":                   {stat: "7 (tool) X 1 7", running: false},
		"sleeping":               {stat: "7 (tool) S 1 7", running: true},
		"refused otherwise":      {err: syscall.EACCES, running: true},
	} {
		if got := runningStat([]byte(read.stat), read.err); got != read.running {
			t.Errorf("%s: running %t, want %t", name, got, read.running)
		}
	}
}
