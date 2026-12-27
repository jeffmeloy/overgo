package processcontrol

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sys/unix"
)

// UserMemoryTemp returns the user's private, size-limited runtime tmpfs. Go runs binaries
// from GOTMPDIR. Neither a noexec mount nor one with per-user quotas (where statfs overstates what
// the caller can write, as on /tmp) can serve. Never take the path from a session setting.
func UserMemoryTemp() (string, error) {
	dir := "/run/user/" + strconv.Itoa(os.Geteuid())
	var info syscall.Stat_t
	if err := syscall.Lstat(dir, &info); err != nil {
		return "", err
	}
	if info.Mode != syscall.S_IFDIR|0o700 || int(info.Uid) != os.Geteuid() {
		return "", fmt.Errorf("%s is not private to this user", dir)
	}
	mounts, err := os.ReadFile("/proc/self/mounts")
	if err != nil {
		return "", err
	}
	for line := range strings.Lines(string(mounts)) {
		fields := strings.Fields(line)
		if len(fields) < 4 || fields[1] != dir || fields[2] != "tmpfs" {
			continue
		}
		if usableMemoryMount(fields[3]) {
			return dir, nil
		}
	}
	return "", fmt.Errorf("%s needs an executable, size-limited tmpfs without quotas", dir)
}

func usableMemoryMount(options string) bool {
	var writable, limited bool
	for option := range strings.SplitSeq(options, ",") {
		key, value, _ := strings.Cut(option, "=")
		switch key {
		case "rw":
			writable = true
		case "size":
			limited = value != "" && value != "0"
		case "ro", "noexec", "quota", "usrquota", "grpquota":
			return false
		}
	}
	return writable && limited
}

// CheckMemoryTemp checks what the host and every enclosing cgroup can still hold without swapping
// or throttling. Budget one inode per page for small files and directories.
func CheckMemoryTemp(dir string, need uint64) error {
	var stat unix.Statfs_t
	if err := unix.Statfs(dir, &stat); err != nil {
		return err
	}
	if stat.Type != unix.TMPFS_MAGIC || stat.Flags&(unix.ST_NOEXEC|unix.ST_RDONLY) != 0 ||
		stat.Ffree < need/uint64(stat.Bsize) {
		return fmt.Errorf("%s needs writable executable tmpfs with room for %d bytes of small files", dir, need)
	}
	return CheckMemoryBudget(need)
}

// CheckMemoryBudget rejects a working set which exceeds the available
// physical memory or the headroom of any enclosing memory cgroup.
func CheckMemoryBudget(need uint64) error {
	left, err := AvailablePhysicalMemory()
	if err != nil {
		return err
	}
	if left < need {
		return fmt.Errorf("%d bytes of memory available, need %d", left, need)
	}
	group, err := processCgroup(0)
	if err != nil {
		return err
	}
	return checkGroupMemory("/sys/fs/cgroup", group, need)
}

func checkGroupMemory(root, group string, need uint64) error {
	if !filepath.IsAbs(group) || group != filepath.Clean(group) {
		return fmt.Errorf("unknown memory cgroup %q", group)
	}
	for ; group != "/"; group = filepath.Dir(group) {
		base := filepath.Join(root, group)
		for _, name := range []string{"memory.high", "memory.max"} {
			value, err := os.ReadFile(filepath.Join(base, name))
			if err != nil {
				return err
			}
			if strings.TrimSpace(string(value)) == "max" {
				continue
			}
			limit, err := strconv.ParseUint(strings.TrimSpace(string(value)), 10, 64)
			if err != nil {
				return err
			}
			current, err := os.ReadFile(filepath.Join(base, "memory.current"))
			if err != nil {
				return err
			}
			used, err := strconv.ParseUint(strings.TrimSpace(string(current)), 10, 64)
			if err != nil {
				return err
			}
			if used > limit || need > limit-used {
				return fmt.Errorf("%s/%s limits memory to %d bytes, %d used, need %d more", base, name, limit, used, need)
			}
		}
	}
	return nil
}

// VolumeFree reads how many bytes this process may still write on the volume
// that holds directory.
func VolumeFree(directory string) (uint64, error) {
	var volume syscall.Statfs_t
	if err := syscall.Statfs(directory, &volume); err != nil {
		return 0, fmt.Errorf("free space of %s: %w", directory, err)
	}
	// The two fields' types differ by system, so each is converted.
	return uint64(volume.Bavail) * uint64(volume.Bsize), nil
}

// SameVolume reports shared filesystem identity. Different filesystems
// can still share hardware, so this only detects one failure mode.
func SameVolume(left, right string) (bool, error) {
	var a, b syscall.Statfs_t
	if err := syscall.Statfs(left, &a); err != nil {
		return false, fmt.Errorf("volume of %s: %w", left, err)
	}
	if err := syscall.Statfs(right, &b); err != nil {
		return false, fmt.Errorf("volume of %s: %w", right, err)
	}
	return a.Fsid == b.Fsid, nil
}
