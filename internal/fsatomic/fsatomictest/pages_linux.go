//go:build linux

package fsatomictest

import (
	"errors"
	"os"
	"syscall"
	"unsafe"
)

// Evict puts the file at path out of the page cache (POSIX_FADV_DONTNEED), as memory pressure would. A filesystem that
// keeps its pages in memory regardless (a tmpfs) keeps them; ResidentPages tells.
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

// ResidentPages is how many of the pages of the file at path the page cache holds, of how many it has, as mincore
// reports them over a mapping of it that reads none of it.
func ResidentPages(path string) (held, pages int, err error) {
	file, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	info, err := file.Stat()
	if err != nil || info.Size() == 0 {
		return 0, 0, err
	}
	size := info.Size()
	mapped, err := syscall.Mmap(int(file.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return 0, 0, err
	}
	defer func() { err = errors.Join(err, syscall.Munmap(mapped)) }()
	page := int64(os.Getpagesize())
	vector := make([]byte, (size+page-1)/page)
	if _, _, errno := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&mapped[0])), uintptr(size), uintptr(unsafe.Pointer(&vector[0]))); errno != 0 {
		return 0, 0, errno
	}
	for _, state := range vector {
		held += int(state & 1)
	}
	return held, len(vector), nil
}
