//go:build linux

package processmeasure

import (
	"errors"
	"os"
	"runtime"
	"syscall"
	"unsafe"
)

// DropFromPageCache drops the file at path from the page cache (POSIX_FADV_DONTNEED), as memory pressure would, and
// returns its size and how many of its bytes are resident after (PageCacheResident): a dirty page, or one another
// process maps, stays. A tmpfs keeps the pages it has written; a hole in a file, which no write filled, it holds in no
// page, so a hole is out of memory on a tmpfs as on a disk once dropped, and whoever reads it pays for it in their own
// reads.
func DropFromPageCache(path string) (size, resident uint64, err error) {
	// POSIX_FADV_DONTNEED, linux/fadvise.h.
	const dontNeed = 4
	file, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	_, _, errno := syscall.Syscall6(syscall.SYS_FADVISE64, file.Fd(), 0, 0, dontNeed, 0, 0)
	if err := errors.Join(file.Close(), errnoError(errno)); err != nil {
		return 0, 0, err
	}
	return PageCacheResident(path)
}

// ReadIntoPageCache brings the file at path into the page cache, as a load that reads it whole would leave it, and
// returns its size and how many of its bytes are resident after (PageCacheResident), which memory pressure may leave
// short. It reads each page through a shared mapping, a fault that fills the page where a read of a hole would not: a
// tmpfs serves a read of a hole from the zero page and keeps no page of it, and a disk's file is read in as by any read.
func ReadIntoPageCache(path string) (size, resident uint64, err error) {
	file, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	info, err := file.Stat()
	if err != nil || info.Size() == 0 {
		return 0, 0, errors.Join(err, file.Close())
	}
	mapped, err := syscall.Mmap(int(file.Fd()), 0, int(info.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return 0, 0, errors.Join(err, file.Close())
	}
	var touched byte
	for offset := 0; offset < len(mapped); offset += os.Getpagesize() {
		touched ^= mapped[offset]
	}
	runtime.KeepAlive(touched)
	if err := errors.Join(syscall.Munmap(mapped), file.Close()); err != nil {
		return 0, 0, err
	}
	return PageCacheResident(path)
}

// PageCacheResident returns the size of the file at path and how many of its bytes are in the page cache: mincore over
// a mapping of it, which faults no page in.
func PageCacheResident(path string) (size, resident uint64, err error) {
	// mincore's bit of a page that is resident, mm/mincore.c.
	const residentPage = 1
	file, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	info, err := file.Stat()
	if err != nil || info.Size() == 0 {
		return 0, 0, err
	}
	mapped, err := syscall.Mmap(int(file.Fd()), 0, int(info.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return 0, 0, err
	}
	defer func() { err = errors.Join(err, syscall.Munmap(mapped)) }()
	page := uint64(os.Getpagesize())
	size = uint64(info.Size())
	pages := make([]byte, (size+page-1)/page)
	_, _, errno := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&mapped[0])), uintptr(len(mapped)), uintptr(unsafe.Pointer(&pages[0])))
	if err := errnoError(errno); err != nil {
		return 0, 0, err
	}
	for index, state := range pages {
		if state&residentPage != 0 {
			resident += min(page, size-uint64(index)*page)
		}
	}
	return size, resident, nil
}

// errnoError is a system call's errno as an error, none where it succeeded.
func errnoError(errno syscall.Errno) error {
	if errno == 0 {
		return nil
	}
	return errno
}
