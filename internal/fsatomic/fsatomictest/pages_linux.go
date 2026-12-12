//go:build linux

package fsatomictest

import (
	"errors"
	"os"
	"syscall"
)

// Evict puts the file at path out of the page cache (POSIX_FADV_DONTNEED), as memory pressure would. A tmpfs keeps the
// pages it has written; a hole in a file, which no write filled, it holds in no page, so a hole is out of memory on a
// tmpfs as on a disk once evicted, and whoever reads it pays for it in their own reads.
func Evict(path string) error {
	// POSIX_FADV_DONTNEED, linux/fadvise.h.
	const dontNeed = 4
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	_, _, errno := syscall.Syscall6(syscall.SYS_FADVISE64, file.Fd(), 0, 0, dontNeed, 0, 0)
	if errno != 0 {
		return errors.Join(errno, file.Close())
	}
	return file.Close()
}
