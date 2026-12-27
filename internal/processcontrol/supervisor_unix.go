package processcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"

	"overgo/internal/envsetting"
)

const unixResourcePrefix = "overgo-res-"

var (
	unixClaimMu    sync.Mutex
	unixClaimFiles = map[string]*os.File{}
)

// unixMachineResourceDir is the fixed machine-wide directory for Unix locks, turns, and card share marks
// (SQA-553): every process on the host meets here regardless of its TMPDIR, matching Windows Global\ objects.
const unixMachineResourceDir = "/tmp/overgo-processcontrol"

func unixResourceDir() (string, error) {
	if err := os.MkdirAll(unixMachineResourceDir, 0o777); err != nil {
		return "", fmt.Errorf("processcontrol: create resource dir: %w", err)
	}
	return unixMachineResourceDir, nil
}

func unixResourceHash(name string) string {
	sum := sha256.Sum256([]byte(name))
	return unixResourcePrefix + hex.EncodeToString(sum[:16])
}

func unixLockPath(name, suffix string) (string, error) {
	dir, err := unixResourceDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, unixResourceHash(name)+suffix), nil
}

func openFlockFile(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o666)
}

// lockFile opens path, making it where it is missing, locks it as how asks (flock), and returns it once path still
// names the file it locked. The holder that lets the last lock on a file go removes it (unlock), so a locker that had
// opened the file before it went holds a lock no later locker can find, and opens path again: a lock file outlives no
// lock, where 19,466 of turns long released stood under the resource directory on 2026-12-09 (turn-files).
func lockFile(path string, how int) (*os.File, error) {
	for {
		f, err := openFlockFile(path)
		if err != nil {
			return nil, err
		}
		if err := flockRetry(int(f.Fd()), how); err != nil {
			return nil, errors.Join(err, f.Close())
		}
		named, err := namesFile(path, f)
		if err != nil {
			return nil, errors.Join(err, syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		}
		if named {
			return f, nil
		}
		// The file lost its name before it was locked: the next pass opens the one that stands there now.
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}
}

// namesFile says path names the file f has open, and not another file or none.
func namesFile(path string, f *os.File) (bool, error) {
	held, err := f.Stat()
	if err != nil {
		return false, err
	}
	named, err := os.Stat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return os.SameFile(held, named), nil
}

// unlock lets f's lock go and closes it, removing path first where it names f and no other process holds a lock on
// it. While any lock is held on the file path names, nothing removes it, so a holder's file stays its own (lockFile).
func unlock(path string, f *os.File) error {
	alone, err := tryLock(f)
	if err != nil {
		return errors.Join(err, syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
	}
	if alone {
		named, err := namesFile(path, f)
		if err != nil {
			return errors.Join(err, syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
		}
		if named {
			// A name left behind is a file no one has locked, which the next taker opens.
			_ = os.Remove(path)
		}
	}
	return errors.Join(syscall.Flock(int(f.Fd()), syscall.LOCK_UN), f.Close())
}

// tryLock takes f's exclusive lock where no other process holds a lock on it, and says whether it did: a lock another
// process holds refuses it (EWOULDBLOCK), and any other failure is an error, never a lock taken or one held.
func tryLock(f *os.File) (bool, error) {
	err := flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	if errors.Is(err, syscall.EWOULDBLOCK) {
		return false, nil
	}
	return err == nil, err
}

func flockRetry(fd int, how int) error {
	for {
		err := syscall.Flock(fd, how)
		if !errors.Is(err, syscall.EINTR) {
			return err
		}
	}
}

func claimResource(name string) error {
	unixClaimMu.Lock()
	defer unixClaimMu.Unlock()
	if _, held := unixClaimFiles[name]; held {
		return nil
	}
	path, err := unixLockPath(name, unixResourceLockSuffix)
	if err != nil {
		return err
	}
	f, err := lockFile(path, syscall.LOCK_EX|syscall.LOCK_NB)
	if err != nil {
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return &ResourceBusyError{Name: name}
		}
		return fmt.Errorf("processcontrol: lock resource %q: %w", name, err)
	}
	unixClaimFiles[name] = f
	return nil
}

func lockResource(name string, exclusive bool) (func() error, error) {
	mode, kind := syscall.LOCK_SH|syscall.LOCK_NB, "shared"
	if exclusive {
		mode, kind = syscall.LOCK_EX|syscall.LOCK_NB, "exclusive"
	}
	path, err := unixLockPath(name, unixResourceLockSuffix)
	if err != nil {
		return nil, err
	}
	f, err := lockFile(path, mode)
	if err != nil {
		if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
			return nil, &ResourceBusyError{Name: name}
		}
		return nil, fmt.Errorf("processcontrol: lock %s resource %q: %w", kind, name, err)
	}
	return sync.OnceValue(func() error { return unlock(path, f) }), nil
}

func resourceTransaction(name string, action func() error) error {
	path, err := unixLockPath(name, unixTransactionLockSuffix)
	if err != nil {
		return err
	}
	f, err := lockFile(path, syscall.LOCK_EX)
	if err != nil {
		return fmt.Errorf("processcontrol: acquire transaction lock %q: %w", name, err)
	}
	defer func() { _ = unlock(path, f) }()
	return action()
}

func resourceTransactionHeld(name string) (bool, error) {
	path, err := unixLockPath(name, unixTransactionLockSuffix)
	if err != nil {
		return false, err
	}
	// A probe makes no file: one missing is a transaction no process holds.
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("processcontrol: probe transaction lock %q: %w", name, err)
	}
	defer f.Close()
	err = flockRetry(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
	if err == nil {
		// Closing the file lets the lock go as well.
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		return false, nil
	}
	if errors.Is(err, syscall.EWOULDBLOCK) || errors.Is(err, syscall.EAGAIN) {
		return true, nil
	}
	return false, fmt.Errorf("processcontrol: probe transaction lock %q: %w", name, err)
}

// Unix containment uses process groups: the command leads its own
// group, an interrupt delivers SIGTERM to the whole group, and
// termination delivers SIGKILL to the group.
type processTree struct {
	pgid  int
	bound jobBound
}

// detach starts command in a session of its own, which its starter's terminal and process group do not reach.
// When the current process runs inside a systemd scope or user service cgroup whose teardown kills every
// member left in it, detach launches command inside its own transient user scope via systemd-run and waits
// until the process has left the starter's cgroup, refusing the start if it cannot leave.
func detach(command *exec.Cmd) error {
	if command.Err != nil {
		return command.Err
	}
	parentCgroup, err := processCgroup(0)
	if err != nil {
		return err
	}
	if inSystemdScope(parentCgroup) {
		systemdRun, lookErr := exec.LookPath("systemd-run")
		if lookErr != nil {
			return fmt.Errorf("processcontrol: the scope this process runs in admits no process leaving it: %w", lookErr)
		}
		origPath := command.Path
		var origArgs []string
		if len(command.Args) > 1 {
			origArgs = command.Args[1:]
		}
		args := make([]string, 0, 7+len(origArgs))
		args = append(args, systemdRun, "--user", "--scope", "--quiet", "--slice=background.slice", "--", origPath)
		args = append(args, origArgs...)
		command.Path = systemdRun
		command.Args = args
		if command.Env != nil {
			command.Env = withSystemdSessionEnv(command.Env)
		}
		command.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		if err := command.Start(); err != nil {
			return err
		}
		return waitLeftCgroup(command.Process.Pid, parentCgroup)
	}
	command.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	return command.Start()
}

func processCgroup(pid int) (string, error) {
	path := "/proc/self/cgroup"
	if pid > 0 {
		path = fmt.Sprintf("/proc/%d/cgroup", pid)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	for line := range strings.SplitSeq(strings.TrimSpace(string(data)), "\n") {
		if after, ok := strings.CutPrefix(line, "0::"); ok {
			return strings.TrimSpace(after), nil
		}
	}
	return strings.TrimSpace(string(data)), nil
}

func inSystemdScope(cgroup string) bool {
	return strings.HasSuffix(cgroup, ".scope") || (strings.Contains(cgroup, "/user@") && strings.Contains(cgroup, ".service/"))
}

func withSystemdSessionEnv(env []string) []string {
	out := append([]string(nil), env...)
	session := [][2]string{
		{"XDG_RUNTIME_DIR", envsetting.Neutral("XDG_RUNTIME_DIR", "connects systemd-run to the user manager when detaching a process out of a systemd scope")},
		{"DBUS_SESSION_BUS_ADDRESS", envsetting.Neutral("DBUS_SESSION_BUS_ADDRESS", "connects systemd-run to the user manager when detaching a process out of a systemd scope")},
	}
	for _, pair := range session {
		if pair[1] == "" {
			continue
		}
		prefix := pair[0] + "="
		present := false
		for _, entry := range out {
			if strings.HasPrefix(entry, prefix) {
				present = true
				break
			}
		}
		if !present {
			out = append(out, prefix+pair[1])
		}
	}
	return out
}

func waitLeftCgroup(pid int, parentCgroup string) error {
	for {
		// A process gone from /proc is waited for below.
		cg, err := processCgroup(pid)
		if err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		if cg != "" && cg != parentCgroup {
			return nil
		}
		var status syscall.WaitStatus
		wpid, werr := syscall.Wait4(pid, &status, syscall.WNOHANG, nil)
		if wpid == pid {
			if status.Exited() {
				if status.ExitStatus() == 0 {
					return nil
				}
				return fmt.Errorf("processcontrol: the scope this process runs in admits no process leaving it (systemd-run exit %d)", status.ExitStatus())
			}
			return fmt.Errorf("processcontrol: the scope this process runs in admits no process leaving it (signal %v)", status.Signal())
		}
		if werr != nil && !errors.Is(werr, syscall.EINTR) {
			return fmt.Errorf("processcontrol: wait for detached process %d to leave scope: %w", pid, werr)
		}
		runtime.Gosched()
	}
}

func configureSysProc(command *exec.Cmd) {
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGKILL}
}

func newProcessTree(command *exec.Cmd, bound jobBound) (processTree, error) {
	pgid, err := syscall.Getpgid(command.Process.Pid)
	if err != nil {
		return processTree{}, err
	}
	return processTree{pgid: pgid, bound: bound}, nil
}

// interrupt asks every process of the group to end (SIGTERM), as a terminal's interrupt and systemd's stop do.
func (t processTree) interrupt() error {
	if t.pgid == 0 {
		return errors.New("processcontrol: no process group")
	}
	if err := syscall.Kill(-t.pgid, syscall.SIGTERM); err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	return nil
}

func (t processTree) terminate() error {
	if t.pgid == 0 {
		return errors.New("processcontrol: no process group")
	}
	if err := syscall.Kill(-t.pgid, syscall.SIGKILL); err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	// Wait until the kernel has transitioned every member of the killed process group out of live state.
	for syscall.Kill(-t.pgid, 0) == nil {
		alive, err := processGroupAlive(t.pgid)
		if err != nil {
			return err
		}
		if !alive {
			break
		}
		runtime.Gosched()
	}
	return nil
}

// processGroupAlive reports whether any non-zombie process still belongs to pgid, and why the processes cannot be
// listed.
func processGroupAlive(pgid int) (bool, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return false, fmt.Errorf("processcontrol: the processes of group %d: %w", pgid, err)
	}
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 0 {
			continue
		}
		// A process gone since /proc was read is no member.
		memberPgid, err := syscall.Getpgid(pid)
		if errors.Is(err, syscall.ESRCH) {
			continue
		}
		if err != nil {
			return false, fmt.Errorf("processcontrol: the group of process %d: %w", pid, err)
		}
		if memberPgid == pgid && ProcessAlive(pid) {
			return true, nil
		}
	}
	return false, nil
}

func (t processTree) close() error { return nil }

// ProcessAlive reports whether the process still runs: signal 0 performs
// the existence check, and /proc/<pid>/stat excludes zombie/dead states.
func ProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	// Signal 0 says the process does not exist (ESRCH), or that it is no process of ours (EPERM): a pid one of ours
	// recorded names another user's process only once its own ended and the id was given again.
	if err := syscall.Kill(pid, 0); errors.Is(err, syscall.ESRCH) || errors.Is(err, syscall.EPERM) {
		return false
	}
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	return runningStat(data, err)
}

// runningStat says whether a process that answered signal 0 runs, by its /proc stat read: not a zombie or dead, and
// not gone by the time it is read. A zombie reaped between its signal check and the read had read as running, and
// a terminated tool's descendant, reaped by the subreaper after its group's termination, as surviving it
// (output-limit-flake). Another failure to read leaves the signal's answer standing.
func runningStat(data []byte, err error) bool {
	if err != nil {
		return !errors.Is(err, fs.ErrNotExist) && !errors.Is(err, syscall.ESRCH)
	}
	if idx := bytes.LastIndexByte(data, ')'); idx >= 0 && idx+2 < len(data) {
		state := data[idx+2]
		return state != 'Z' && state != 'X' && state != 'x'
	}
	return true
}

// ProcessStart reads the process start time (field 22 in /proc/<pid>/stat, in clock ticks) on Linux: none for a
// process that has ended, and none, said, for one whose stat does not read.
func ProcessStart(pid int) (int64, bool) {
	if pid <= 0 {
		return 0, false
	}
	start, err := processStart(pid)
	if errors.Is(err, errProcessGone) {
		return 0, false
	}
	if err != nil {
		log.Printf("processcontrol: no start of process %d is known: %v", pid, err)
		return 0, false
	}
	return start, true
}

// processStart is the start time /proc/<pid>/stat gives a process (ProcessStart).
func processStart(pid int) (int64, error) {
	_, fields, err := procStat(pid)
	if err != nil {
		return 0, err
	}
	// Field 3 is fields[0] (state); field 22 (starttime) is fields[19].
	if len(fields) <= 19 {
		return 0, fmt.Errorf("processcontrol: process %d's stat holds %d fields after its name, none its start", pid, len(fields))
	}
	start, err := strconv.ParseInt(fields[19], 10, 64)
	if err != nil {
		return 0, fmt.Errorf("processcontrol: process %d's start: %w", pid, err)
	}
	return start, nil
}

func (t processTree) wait() (bool, error) { return false, nil }

// releaseWaiter observes when a contended Unix flock resource becomes free.
type releaseWaiter struct {
	name string
}

func openReleaseWaiter(name string) (*releaseWaiter, error) {
	return &releaseWaiter{name: name}, nil
}

func (*releaseWaiter) arm() error { return nil }

func (w *releaseWaiter) wait(ctx context.Context) error {
	path, err := unixLockPath(w.name, unixResourceLockSuffix)
	if err != nil {
		return err
	}
	return waitForRelease(ctx, path)
}

// Wait on the existing inode only. The kernel releases the lock even if
// its owner dies before removing the file or recording a release.
func waitForRelease(ctx context.Context, path string) error {
	// A lock file missing is a resource no process holds: its last holder removed it (unlock).
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	done := make(chan error, 1)
	go func() {
		lockErr := flockRetry(int(f.Fd()), syscall.LOCK_EX)
		if lockErr == nil {
			done <- unlock(path, f)
			return
		}
		_ = f.Close()
		done <- lockErr
	}()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

func (*releaseWaiter) close() error { return nil }
