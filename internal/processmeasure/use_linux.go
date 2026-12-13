//go:build linux

package processmeasure

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// ReadUse reads what this process has spent by now on Linux: its processor time, user and kernel (getrusage), and the
// bytes it has read through its files (/proc/self/io rchar). Measured says the platform reads them; Linux does.
func ReadUse() (use Use, measured bool, err error) {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		return Use{}, false, fmt.Errorf("measurement: process times: %w", err)
	}
	readBytes, err := readProcSelfReadBytes()
	if err != nil {
		return Use{}, false, fmt.Errorf("measurement: process read bytes: %w", err)
	}
	cpu := time.Duration(usage.Utime.Nano()) + time.Duration(usage.Stime.Nano())
	return Use{CPU: cpu, ReadBytes: readBytes}, true, nil
}

// readProcSelfReadBytes reads the rchar counter from /proc/self/io, which counts every byte read through file
// descriptors (including page-cache hits), matching Windows GetProcessIoCounters.ReadTransferCount.
func readProcSelfReadBytes() (uint64, error) {
	data, err := os.ReadFile("/proc/self/io")
	if err != nil {
		return 0, err
	}
	for line := range strings.Lines(string(data)) {
		if value, ok := strings.CutPrefix(line, "rchar:"); ok {
			return strconv.ParseUint(strings.TrimSpace(value), 10, 64)
		}
	}
	return 0, fmt.Errorf("/proc/self/io omits rchar")
}

// ReadTreeCPU reads the processor time, user and kernel, that this process and the children it has waited for have
// spent by now on Linux (getrusage of itself and of its children, which counts their own waited children in turn): a
// child still running, or one no parent waited for, is not in it yet.
func ReadTreeCPU() (time.Duration, error) {
	var cpu time.Duration
	for _, who := range []int{syscall.RUSAGE_SELF, syscall.RUSAGE_CHILDREN} {
		var usage syscall.Rusage
		if err := syscall.Getrusage(who, &usage); err != nil {
			return 0, fmt.Errorf("measurement: process tree times: %w", err)
		}
		cpu += time.Duration(usage.Utime.Nano()) + time.Duration(usage.Stime.Nano())
	}
	return cpu, nil
}
