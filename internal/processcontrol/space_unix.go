package processcontrol

import (
	"fmt"
	"syscall"
)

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
