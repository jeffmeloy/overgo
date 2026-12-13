package pathidentity

import (
	"errors"
	"io/fs"
	"os"
	"syscall"
)

// Present stats path: its info where something is there, none where nothing is (no such file, or a component of the
// path that is no directory), and the error where which of the two cannot be told, so no caller takes a path it cannot
// read for one that is absent.
func Present(path string) (fs.FileInfo, bool, error) {
	return present(os.Stat(path))
}

// PresentLink is Present for path itself where it is a link (os.Lstat).
func PresentLink(path string) (fs.FileInfo, bool, error) {
	return present(os.Lstat(path))
}

func present(info fs.FileInfo, err error) (fs.FileInfo, bool, error) {
	if errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ENOTDIR) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return info, true, nil
}
