//go:build linux

package processcontrol

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"overgo/internal/testcheck"
)

// TestSupervisedChildDiesWhenStarterIsKilled verifies SQA-605: on Linux a
// supervised child started through processcontrol.Start carries Pdeathsig so
// when its starter process is killed abruptly (SIGKILL, running no cleanup),
// the kernel terminates the child rather than leaving it orphaned.
func TestSupervisedChildDiesWhenStarterIsKilled(t *testing.T) {
	switch os.Getenv("OVERGO_PDEATHSIG_ROLE") {
	case "grandchild":
		fmt.Printf("GRANDCHILD %d\n", os.Getpid())
		select {}
	case "starter":
		child := testcheck.Must(Start(context.Background(), Command{
			Path:   os.Args[0],
			Args:   []string{"-test.run=^TestSupervisedChildDiesWhenStarterIsKilled$"},
			Env:    append(os.Environ(), "OVERGO_PDEATHSIG_ROLE=grandchild"),
			Stdout: os.Stdout,
			Stderr: os.Stderr,
		}))(t)
		_ = child
		select {}
	}

	t.Parallel()
	starter := exec.Command(os.Args[0], "-test.run=^TestSupervisedChildDiesWhenStarterIsKilled$")
	starter.Env = append(os.Environ(), "OVERGO_PDEATHSIG_ROLE=starter")
	stdout := testcheck.Must(starter.StdoutPipe())(t)
	testcheck.NoError(t, starter.Start())
	t.Cleanup(func() {
		if starter.Process != nil {
			_ = syscall.Kill(starter.Process.Pid, syscall.SIGKILL)
		}
	})

	scanner := bufio.NewScanner(stdout)
	var grandchildPID int
	for scanner.Scan() {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(scanner.Text()), "GRANDCHILD "); ok {
			grandchildPID = testcheck.Must(strconv.Atoi(rest))(t)
			break
		}
	}
	if grandchildPID <= 0 {
		t.Fatal("starter did not report grandchild PID")
	}
	t.Cleanup(func() {
		_ = syscall.Kill(grandchildPID, syscall.SIGKILL)
	})
	testcheck.NoError(t, syscall.Kill(grandchildPID, 0))

	// Kill only the starter PID (SIGKILL: no cleanup runs); Pdeathsig must kill grandchild.
	testcheck.NoError(t, syscall.Kill(starter.Process.Pid, syscall.SIGKILL))
	_ = starter.Wait()

	for {
		err := syscall.Kill(grandchildPID, 0)
		if errors.Is(err, syscall.ESRCH) {
			break
		}
		runtime.Gosched()
	}
}
