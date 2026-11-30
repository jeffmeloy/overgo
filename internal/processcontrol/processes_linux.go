//go:build linux

package processcontrol

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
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
		process, ok := readProcProcess(pid)
		if !ok {
			continue
		}
		listed = append(listed, process)
	}
	return listed, nil
}

// readProcProcess reads one process's image name and parent pid from /proc/<pid>.
func readProcProcess(pid int) (Process, bool) {
	stat, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return Process{}, false
	}
	open := bytes.IndexByte(stat, '(')
	close := bytes.LastIndexByte(stat, ')')
	if open < 0 || close <= open || close+2 >= len(stat) {
		return Process{}, false
	}
	comm := string(stat[open+1 : close])
	fields := strings.Fields(string(stat[close+2:]))
	if len(fields) < 2 {
		return Process{}, false
	}
	parent, err := strconv.Atoi(fields[1])
	if err != nil {
		return Process{}, false
	}
	name := comm
	// /proc/<pid>/comm is truncated to 15 bytes, which cuts off longer ".test" binary names; prefer argv[0] when set.
	if cmdline, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "cmdline")); err == nil && len(cmdline) > 0 {
		argv0, _, _ := bytes.Cut(cmdline, []byte{0})
		if base := filepath.Base(strings.TrimSpace(string(argv0))); base != "" && base != "." && base != "/" {
			name = base
		}
	}
	return Process{Name: name, ID: pid, Parent: parent}, true
}
