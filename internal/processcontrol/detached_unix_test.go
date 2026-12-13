package processcontrol

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// detachedProbeEnvironment carries a detached probe to a process of this test binary (TestDetachedProcess).
const detachedProbeEnvironment = "OVERGO_TEST_DETACHED"

// detachedProbe is one process's part: start the waiter detached and report its pid and cgroup, or wait for the turn
// the test holds and then write the file that says it outlived its starter's tree and scope.
type detachedProbe struct{ Part, Turn, Outlived, CgroupFile string }

// TestDetachedProcess is a process of TestADetachedProcessOutlivesTheTreeThatStartedIt, and passes at once in any other
// run.
func TestDetachedProcess(t *testing.T) {
	encoded := os.Getenv(detachedProbeEnvironment)
	if encoded == "" {
		return
	}
	var probe detachedProbe
	testcheck.NoError(t, json.Unmarshal([]byte(encoded), &probe))
	switch probe.Part {
	case "start":
		waiter := probe
		waiter.Part = "wait"
		pid := testcheck.Must(StartDetached(detachedCommand(t, waiter)))(t)
		fmt.Printf("%d %s\n", pid, readTestCgroup(t, 0))
	case "wait":
		childCgroup := readTestCgroup(t, 0)
		testcheck.NoError(t, ResourceTransaction(probe.Turn, func() error {
			if err := os.WriteFile(probe.CgroupFile, []byte(childCgroup), 0o600); err != nil {
				return err
			}
			return os.WriteFile(probe.Outlived, []byte("outlived"), 0o600)
		}))
	}
}

// readTestCgroup is the cgroup of the process pid, this one's at 0, and nothing for a process that has ended.
func readTestCgroup(t *testing.T, pid int) string {
	path := "/proc/self/cgroup"
	if pid > 0 {
		path = fmt.Sprintf("/proc/%d/cgroup", pid)
	}
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return ""
	}
	testcheck.NoError(t, err)
	for line := range strings.SplitSeq(strings.TrimSpace(string(data)), "\n") {
		if after, ok := strings.CutPrefix(line, "0::"); ok {
			return strings.TrimSpace(after)
		}
	}
	return strings.TrimSpace(string(data))
}

func testInSystemdScope(cgroup string) bool {
	return strings.HasSuffix(cgroup, ".scope") || (strings.Contains(cgroup, "/user@") && strings.Contains(cgroup, ".service/"))
}

func detachedCommand(t *testing.T, probe detachedProbe) Command {
	t.Helper()
	encoded := testcheck.Must(json.Marshal(probe))(t)
	return Command{
		Path: os.Args[0], Args: []string{"-test.run=^TestDetachedProcess$", "-test.timeout=0"},
		Env: append(os.Environ(), detachedProbeEnvironment+"="+string(encoded)),
	}
}

// TestADetachedProcessOutlivesTheTreeThatStartedIt holds StartDetached on Unix to the same contract as Windows:
// the detached process leaves its starter's supervised process group (and, when inside a systemd scope, leaves that
// scope into its own transient scope) so terminating the starter's tree does not end it, and a scope that admits no
// leaving refuses the start.
func TestADetachedProcessOutlivesTheTreeThatStartedIt(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	probe := detachedProbe{
		Part:       "start",
		Turn:       testcheck.MachineName("detached"),
		Outlived:   filepath.Join(dir, "outlived"),
		CgroupFile: filepath.Join(dir, "cgroup"),
	}
	entered, leave, left := make(chan struct{}), make(chan struct{}), make(chan error, 1)
	go func() {
		left <- ResourceTransaction(probe.Turn, func() error { close(entered); <-leave; return nil })
	}()
	<-entered
	var said bytes.Buffer
	command := detachedCommand(t, probe)
	command.Stdout, command.Stderr = &said, &said
	receipt, err := Run(t.Context(), command)
	if err != nil || receipt.ExitCode != 0 {
		close(leave)
		t.Fatalf("the starter ended %d, %v:\n%s", receipt.ExitCode, err, said.String())
	}
	line, _, _ := strings.Cut(strings.TrimSpace(said.String()), "\n")
	pidText, starterCgroup, _ := strings.Cut(line, " ")
	pid := testcheck.Must(strconv.Atoi(strings.TrimSpace(pidText)))(t)
	if testInSystemdScope(starterCgroup) {
		if childCgroup := readTestCgroup(t, pid); childCgroup != "" && childCgroup == starterCgroup {
			close(leave)
			t.Fatalf("detached process %d stayed in starter systemd scope %q", pid, starterCgroup)
		}
	}
	close(leave)
	testcheck.NoError(t, <-left)
	for ProcessAlive(pid) {
		runtime.Gosched()
	}
	written, err := os.ReadFile(probe.Outlived)
	if err != nil || string(written) != "outlived" {
		t.Fatalf("the detached process wrote %q (%v) once its starter's tree ended; want outlived", written, err)
	}
	if testInSystemdScope(starterCgroup) {
		childCgroup := strings.TrimSpace(string(testcheck.Must(os.ReadFile(probe.CgroupFile))(t)))
		if childCgroup == "" || childCgroup == starterCgroup {
			t.Fatalf("detached process ran in cgroup %q, same as starter scope %q", childCgroup, starterCgroup)
		}
	}

	// Inside a systemd scope, a start that cannot reach the user manager to leave the scope must be refused.
	if currentCgroup := readTestCgroup(t, 0); testInSystemdScope(currentCgroup) {
		refused := Command{
			Path: os.Args[0],
			Args: []string{"-test.run=^TestDetachedProcess$"},
			Env:  []string{"XDG_RUNTIME_DIR=" + filepath.Join(dir, "no-runtime"), "DBUS_SESSION_BUS_ADDRESS=unix:path=" + filepath.Join(dir, "no-dbus")},
		}
		if _, err := StartDetached(refused); err == nil {
			t.Fatal("StartDetached succeeded inside a systemd scope with an unreachable user manager; want refusal")
		} else if !errors.Is(err, errors.Unwrap(err)) && !strings.Contains(err.Error(), "scope") {
			t.Fatalf("unexpected refusal error: %v", err)
		}
	}
}
