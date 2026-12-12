//go:build linux

package fsatomic

import (
	"errors"
	"fmt"
	"io"
	"os"
	"syscall"
	"unsafe"
)

// MakeResident reads into the page cache the pages of the regular file at path it lacks, as mincore reports them
// (missingSpans), and discards them: a file already resident costs the check alone, and one that is not its read from
// disk once.
func MakeResident(path string) (err error) {
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	spans, err := missingSpans(file)
	if err != nil {
		return fmt.Errorf("fsatomic: the pages %s lacks in memory cannot be found: %w", path, err)
	}
	for _, span := range spans {
		if _, err := io.Copy(io.Discard, io.NewSectionReader(file, span.offset, span.length)); err != nil {
			return fmt.Errorf("fsatomic: %s cannot be read into memory: %w", path, err)
		}
	}
	return nil
}

// span is a run of a file's bytes, from offset for length.
type span struct{ offset, length int64 }

// missingSpans are the runs of file's pages the page cache does not hold, as mincore reports them over a read-only
// mapping of the file; the mapping reads none of it.
func missingSpans(file *os.File) (spans []span, err error) {
	info, err := file.Stat()
	if err != nil || info.Size() == 0 {
		return nil, err
	}
	size := info.Size()
	mapped, err := syscall.Mmap(int(file.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, syscall.Munmap(mapped)) }()
	page := int64(os.Getpagesize())
	// mincore marks a page the cache holds in the lowest bit of its byte.
	const held = 1
	pages := make([]byte, (size+page-1)/page)
	if _, _, errno := syscall.Syscall(syscall.SYS_MINCORE, uintptr(unsafe.Pointer(&mapped[0])), uintptr(size), uintptr(unsafe.Pointer(&pages[0]))); errno != 0 {
		return nil, errno
	}
	for index := range int64(len(pages)) {
		if pages[index]&held != 0 {
			continue
		}
		offset := index * page
		if last := len(spans) - 1; last >= 0 && spans[last].offset+spans[last].length == offset {
			spans[last].length += page
			continue
		}
		spans = append(spans, span{offset: offset, length: page})
	}
	if last := len(spans) - 1; last >= 0 {
		spans[last].length = min(spans[last].length, size-spans[last].offset)
	}
	return spans, nil
}
