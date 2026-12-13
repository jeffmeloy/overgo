//go:build linux

package processcontrol

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

// Processes lists every process that runs on this machine by reading /proc.
func Processes() ([]Process, error) {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil, fmt.Errorf("the process list: %w", err)
	}
	var listed []Process
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 0 {
			continue
		}
		process, err := readProcProcess(pid)
		if errors.Is(err, errProcessGone) {
			continue
		}
		if err != nil {
			return nil, err
		}
		listed = append(listed, process)
	}
	return listed, nil
}

// errProcessGone is a process that ended before its /proc entry was read.
var errProcessGone = errors.New("processcontrol: the process has ended")

// procStat is a process's name and the fields of /proc/<pid>/stat after it; errProcessGone where the process ended.
func procStat(pid int) (comm string, fields []string, err error) {
	stat, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ESRCH) {
		return "", nil, fmt.Errorf("%w: process %d", errProcessGone, pid)
	}
	if err != nil {
		return "", nil, fmt.Errorf("processcontrol: process %d's stat: %w", pid, err)
	}
	open := bytes.IndexByte(stat, '(')
	close := bytes.LastIndexByte(stat, ')')
	if open < 0 || close <= open || close+2 >= len(stat) {
		return "", nil, fmt.Errorf("processcontrol: process %d's stat %q names no process", pid, stat)
	}
	return string(stat[open+1 : close]), strings.Fields(string(stat[close+2:])), nil
}

// readProcProcess reads one process's image name and parent pid from /proc/<pid>; errProcessGone where it ended.
func readProcProcess(pid int) (Process, error) {
	comm, fields, err := procStat(pid)
	if err != nil {
		return Process{}, err
	}
	if len(fields) < 2 {
		return Process{}, fmt.Errorf("processcontrol: process %d's stat holds no parent", pid)
	}
	parent, err := strconv.Atoi(fields[1])
	if err != nil {
		return Process{}, fmt.Errorf("processcontrol: process %d's parent: %w", pid, err)
	}
	name := comm
	// /proc/<pid>/comm is truncated to 15 bytes, which cuts off longer ".test" binary names; prefer argv[0] when set.
	cmdline, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "cmdline"))
	if err != nil && !errors.Is(err, fs.ErrNotExist) && !errors.Is(err, syscall.ESRCH) {
		return Process{}, fmt.Errorf("processcontrol: process %d's command line: %w", pid, err)
	}
	// A process gone since its stat was read keeps the name its stat gave.
	if len(cmdline) > 0 {
		argv0, _, _ := bytes.Cut(cmdline, []byte{0})
		if base := filepath.Base(strings.TrimSpace(string(argv0))); base != "" && base != "." && base != "/" {
			name = base
		}
	}
	return Process{Name: name, ID: pid, Parent: parent}, nil
}
