//go:build linux

package processmeasure

import (
	"errors"
	"fmt"
	"io/fs"
	"math/bits"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"unsafe"
)

// cpuTopology is where Linux names each logical processor's topology (Documentation/ABI/stable/sysfs-devices-system-cpu).
const cpuTopology = "/sys/devices/system/cpu"

// Cores reads the processor cores this process may run on, on Linux: the logical processors its affinity allows
// (sched_getaffinity), each counted once for the core it is a thread of (coresUnder). Measured says the platform names
// them; Linux does.
func Cores() (cores int, measured bool, err error) {
	return countAllowed("topology", coresUnder)
}

// affinity is the logical processors the calling thread may run on (sched_getaffinity). The kernel refuses a mask
// smaller than its own (EINVAL), so the read doubles the mask until it fits, and the kernel says how many of its bytes
// it wrote.
func affinity() ([]int, error) {
	wordBytes := int(unsafe.Sizeof(uint(0)))
	for words := 1; ; words *= 2 {
		mask := make([]uint, words)
		written, _, errno := syscall.RawSyscall(syscall.SYS_SCHED_GETAFFINITY, 0, uintptr(words*wordBytes), uintptr(unsafe.Pointer(&mask[0])))
		if errno == syscall.EINVAL {
			continue
		}
		if errno != 0 {
			return nil, errno
		}
		var allowed []int
		for word, set := range mask[:int(written)/wordBytes] {
			for ; set != 0; set &= set - 1 {
				allowed = append(allowed, word*bits.UintSize+bits.TrailingZeros(set))
			}
		}
		return allowed, nil
	}
}

// CacheCores reads, on Linux, how many of the processor cores this process may run on share one last-level cache: the
// most any one cache is shared by (cacheCoresUnder). Measured says the platform names them; Linux does.
func CacheCores() (cores int, measured bool, err error) {
	return countAllowed("caches", cacheCoresUnder)
}

// countAllowed counts, of the logical processors this process's affinity allows, what count reads under the sysfs
// topology; what names it in an error.
func countAllowed(what string, count func(root string, allowed []int) (int, error)) (int, bool, error) {
	allowed, err := affinity()
	if err != nil {
		return 0, false, fmt.Errorf("measurement: processor affinity: %w", err)
	}
	counted, err := count(cpuTopology, allowed)
	if err != nil {
		return 0, false, fmt.Errorf("measurement: processor %s: %w", what, err)
	}
	return counted, true, nil
}

// cacheCoresUnder counts, of the allowed logical processors, the cores that share each one's last-level cache as the
// topology under root names it: a processor's caches are its cache/index* entries, the last level the one of the
// highest level, which names the processors sharing it (shared_cpu_list); the cores among those that are allowed are
// counted as coresUnder counts them, and the most any cache is shared by is the answer.
func cacheCoresUnder(root string, allowed []int) (int, error) {
	sharing := make(map[string][]int)
	for _, processor := range allowed {
		indexes, err := filepath.Glob(filepath.Join(root, fmt.Sprintf("cpu%d", processor), "cache", "index[0-9]*"))
		if err != nil {
			return 0, err
		}
		last, shared := -1, ""
		for _, index := range indexes {
			level, err := os.ReadFile(filepath.Join(index, "level"))
			if err != nil {
				return 0, err
			}
			value, err := strconv.Atoi(strings.TrimSpace(string(level)))
			if err != nil {
				return 0, fmt.Errorf("%s: %w", index, err)
			}
			if value > last {
				list, err := os.ReadFile(filepath.Join(index, "shared_cpu_list"))
				if err != nil {
					return 0, err
				}
				last, shared = value, strings.TrimSpace(string(list))
			}
		}
		if last < 0 {
			return 0, fmt.Errorf("processor %d names no cache", processor)
		}
		sharing[shared] = append(sharing[shared], processor)
	}
	most := 0
	for _, processors := range sharing {
		cores, err := coresUnder(root, processors)
		if err != nil {
			return 0, err
		}
		most = max(most, cores)
	}
	return most, nil
}

// coresUnder counts the cores of the allowed logical processors as the topology under root names them: each processor
// names the processors of its core (core_cpus_list, or thread_siblings_list on a kernel before it), and two processors
// that name the same ones are threads of one core.
func coresUnder(root string, allowed []int) (int, error) {
	cores := make(map[string]bool, len(allowed))
	for _, processor := range allowed {
		topology := filepath.Join(root, fmt.Sprintf("cpu%d", processor), "topology")
		siblings, err := os.ReadFile(filepath.Join(topology, "core_cpus_list"))
		if errors.Is(err, fs.ErrNotExist) {
			siblings, err = os.ReadFile(filepath.Join(topology, "thread_siblings_list"))
		}
		if err != nil {
			return 0, err
		}
		cores[strings.TrimSpace(string(siblings))] = true
	}
	return len(cores), nil
}
