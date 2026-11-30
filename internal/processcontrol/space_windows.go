//go:build windows

package processcontrol

import (
	"fmt"
	"syscall"
	"unsafe"
)

var procGetDiskFreeSpaceExW = kernel32.NewProc("GetDiskFreeSpaceExW")

// VolumeFree reads how many bytes this process may still write on the volume
// that holds directory, which is less than the volume's free bytes under a quota.
func VolumeFree(directory string) (uint64, error) {
	name, err := syscall.UTF16PtrFromString(directory)
	if err != nil {
		return 0, err
	}
	var free uint64
	if read, _, failure := procGetDiskFreeSpaceExW.Call(uintptr(unsafe.Pointer(name)), uintptr(unsafe.Pointer(&free)), 0, 0); read == 0 {
		return 0, fmt.Errorf("free space of %s: %w", directory, failure)
	}
	return free, nil
}
