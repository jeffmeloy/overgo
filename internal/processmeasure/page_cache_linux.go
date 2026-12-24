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

// fiemap and fiemapExtent are linux/fiemap.h's request for a file's extents and one extent of its answer.
type fiemapExtent struct {
	Logical, Physical, Length uint64
	_                         [2]uint64
	Flags                     uint32
	_                         [3]uint32
}

type fiemap struct {
	Start, Length        uint64
	Flags, Mapped, Count uint32
	_                    uint32
	Extents              [256]fiemapExtent
}

// StoredEncoded returns how many bytes of the file at path its filesystem stores encoded, as btrfs stores what it
// compresses: in extents of 128 KiB, each read and decoded whole. With less memory free than the file is long, a read
// of such a file from a dropped start fell from 5 GB/s to 0.16-0.7, where a plain copy of the same bytes kept 3.4
// with one reader and 7.1 with four (measured 2026-12-24). A filesystem that maps no extents says nothing, and the
// file counts as storing none.
func StoredEncoded(path string) (encoded uint64, err error) {
	const (
		// FS_IOC_FIEMAP, linux/fs.h; FIEMAP_FLAG_SYNC, FIEMAP_EXTENT_LAST and FIEMAP_EXTENT_ENCODED, linux/fiemap.h.
		mapExtents    = 0xC020660B
		syncFirst     = 0x1
		lastExtent    = 0x1
		encodedExtent = 0x8
	)
	file, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	info, err := file.Stat()
	if err != nil {
		return 0, err
	}
	size := uint64(info.Size())
	for next, last := uint64(0), false; !last && next < size; {
		request := fiemap{Start: next, Length: size - next, Flags: syncFirst}
		request.Count = uint32(len(request.Extents))
		_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, file.Fd(), mapExtents, uintptr(unsafe.Pointer(&request)))
		if errno == syscall.ENOTTY || errno == syscall.EOPNOTSUPP {
			return 0, nil
		}
		if errno != 0 {
			return 0, errno
		}
		last = request.Mapped == 0
		for _, extent := range request.Extents[:request.Mapped] {
			end := min(extent.Logical+extent.Length, size)
			if extent.Flags&encodedExtent != 0 && end > extent.Logical {
				encoded += end - max(extent.Logical, next)
			}
			next, last = max(next, end), last || extent.Flags&lastExtent != 0
		}
	}
	return encoded, nil
}

// errnoError is a system call's errno as an error, none where it succeeded.
func errnoError(errno syscall.Errno) error {
	if errno == 0 {
		return nil
	}
	return errno
}
