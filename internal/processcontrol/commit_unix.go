package processcontrol

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
)

// MachineCommit reads the machine's available memory/commit and limit in bytes
// from /proc/meminfo on Linux.
func MachineCommit() (left, limit uint64, err error) {
	info, err := readProcMeminfo()
	if err != nil {
		return 0, 0, err
	}
	memTotal := info["MemTotal"]
	if memTotal == 0 {
		return 0, 0, errors.New("processcontrol: /proc/meminfo missing MemTotal")
	}
	swapTotal := info["SwapTotal"]
	swapFree := info["SwapFree"]
	limit = memTotal + swapTotal
	if commitLimit := info["CommitLimit"]; commitLimit > limit {
		limit = commitLimit
	}
	left = min(availablePhysical(info)+swapFree, limit)
	return left, limit, nil
}

// AvailablePhysicalMemory returns the host bytes available for new pinned
// storage. Swap can back ordinary commit but cannot hold these pages.
func AvailablePhysicalMemory() (uint64, error) {
	info, err := readProcMeminfo()
	if err != nil {
		return 0, err
	}
	return availablePhysical(info), nil
}

func availablePhysical(info map[string]uint64) uint64 {
	if available, ok := info["MemAvailable"]; ok {
		return available
	}
	return info["MemFree"] + info["Buffers"] + info["Cached"]
}

// machineMemory returns installed physical memory in bytes from /proc/meminfo.
func machineMemory() (uint64, error) {
	info, err := readProcMeminfo()
	if err != nil {
		return 0, err
	}
	if total := info["MemTotal"]; total > 0 {
		return total, nil
	}
	return 0, errors.New("processcontrol: /proc/meminfo missing MemTotal")
}

func readProcMeminfo() (map[string]uint64, error) {
	file, err := os.Open("/proc/meminfo")
	if err != nil {
		return nil, fmt.Errorf("processcontrol: open /proc/meminfo: %w", err)
	}
	defer file.Close()

	values := make(map[string]uint64, 16)
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := scanner.Text()
		key, rest, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		n, parseErr := strconv.ParseUint(fields[0], 10, 64)
		if parseErr != nil {
			return nil, fmt.Errorf("processcontrol: /proc/meminfo's %s: %w", key, parseErr)
		}
		if len(fields) >= 2 && strings.EqualFold(fields[1], "kB") {
			n <<= 10
		}
		values[key] = n
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("processcontrol: read /proc/meminfo: %w", err)
	}
	return values, nil
}
