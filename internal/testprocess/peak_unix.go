//go:build unix

package testprocess

import (
	"errors"
	"os"
	"runtime"
	"syscall"
)

const unixKibibyte = 1 << 10

type peakHandle struct{}

func retainPeak(*os.Process) (peakHandle, error) {
	return peakHandle{}, nil
}

// read answers the exited child's peak resident set from wait4's rusage counters.
func (peakHandle) read(state *os.ProcessState) (uint64, error) {
	if state == nil {
		return 0, errors.New("process peak measurement requires exited process state")
	}
	usage, ok := state.SysUsage().(*syscall.Rusage)
	if !ok || usage == nil || usage.Maxrss <= 0 {
		return 0, errors.New("process peak measurement unavailable from rusage")
	}
	if runtime.GOOS == "darwin" {
		return uint64(usage.Maxrss), nil
	}
	return uint64(usage.Maxrss) * unixKibibyte, nil
}

func (peakHandle) close() error { return nil }
