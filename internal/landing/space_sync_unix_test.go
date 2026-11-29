//go:build linux

package landing

import (
	"os"
	"runtime"
	"syscall"
)

// syncVolume commits directory's own filesystem transaction on Linux (syncfs) so delayed-allocation volumes such as btrfs
// reflect recent writes in statfs immediately without stalling on unrelated mounts.
func syncVolume(directory string) error {
	var sysSyncfs uintptr
	switch runtime.GOARCH {
	case "amd64":
		sysSyncfs = 306
	case "arm64":
		sysSyncfs = 267
	default:
		syscall.Sync()
		return nil
	}
	dir, err := os.Open(directory)
	if err != nil {
		return err
	}
	defer dir.Close()
	if _, _, errno := syscall.Syscall(sysSyncfs, dir.Fd(), 0, 0); errno != 0 {
		return errno
	}
	return nil
}
