//go:build unix

package processmeasure

import (
	"os"
	"runtime"
	"syscall"
)

// kibibyte is the bytes in one unit of getrusage's maximum resident set, where the kernel counts it in kibibytes.
const kibibyte = 1 << 10

// SelfPeakMethod names the counter and accounting behind SelfPeakWorkingSet.
const SelfPeakMethod = "getrusage(RUSAGE_SELF).ru_maxrss, process lifetime, children excluded, bytes"

// SelfPeakWorkingSet reports the calling process's own peak resident set, the RSS high-water, as getrusage gives it:
// in kibibytes on Linux and the BSDs, in bytes on Darwin.
func SelfPeakWorkingSet() (uint64, error) {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		return 0, err
	}
	return residentBytes(usage), nil
}

// PeakWorkingSet is the peak resident set of an exited process, as the kernel counted it for its exit; zero where the
// state holds no count.
func PeakWorkingSet(state *os.ProcessState) uint64 {
	if state == nil {
		return 0
	}
	if usage, counted := state.SysUsage().(*syscall.Rusage); counted && usage != nil && usage.Maxrss > 0 {
		return residentBytes(*usage)
	}
	return 0
}

// residentBytes is getrusage's maximum resident set in bytes.
func residentBytes(usage syscall.Rusage) uint64 {
	if runtime.GOOS == "darwin" {
		return uint64(usage.Maxrss)
	}
	return uint64(usage.Maxrss) * kibibyte
}
