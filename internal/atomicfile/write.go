// Package atomicfile owns durable whole-file replacement.
package atomicfile

import (
	"bytes"
	"errors"
	"io/fs"
	"os"
	"path/filepath"

	"overgo/internal/fsatomic"
)

// TemporaryPrefix names a replacement between creation and rename. The writer owns its cleanup.
const TemporaryPrefix = ".atomic-write-"

// Write replaces path with data through one same-volume namespace move. The
// temporary file and replacement move are durable before success. Unix gives
// atomic rename visibility; Windows gives MoveFileEx replacement semantics,
// whose write-through contract is durable but does not promise portable Unix
// reader-visibility semantics. If path is already a regular file with the
// requested bytes and permission bits, Write leaves it untouched so its
// modification time is preserved.
func Write(path string, data []byte, mode fs.FileMode) error {
	return write(path, data, mode, fsatomic.Replace)
}

func write(path string, data []byte, mode fs.FileMode, replace func(string, string) error) error {
	if matchesExisting(path, data, mode) {
		return nil
	}
	directory := filepath.Dir(path)
	temporaryPath, err := prepare(directory, TemporaryPrefix+"*", data, mode)
	if err != nil {
		return err
	}
	defer os.Remove(temporaryPath)
	if err := replace(temporaryPath, path); err != nil {
		return err
	}
	return nil
}

func matchesExisting(path string, data []byte, mode fs.FileMode) bool {
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm() != mode.Perm() || info.Size() != int64(len(data)) {
		return false
	}
	existing, err := os.ReadFile(path)
	return err == nil && bytes.Equal(existing, data)
}

func prepare(directory, pattern string, data []byte, mode fs.FileMode) (path string, err error) {
	temporary, err := os.CreateTemp(directory, pattern)
	if err != nil {
		return "", err
	}
	path = temporary.Name()
	defer func() {
		if err == nil {
			return
		}
		_ = temporary.Chmod(mode | fs.ModePerm)
		err = errors.Join(err, temporary.Close())
		_ = os.Remove(path)
	}()
	if err := temporary.Chmod(mode); err != nil {
		return "", err
	}
	if _, err := temporary.Write(data); err != nil {
		return "", err
	}
	if err := temporary.Sync(); err != nil {
		return "", err
	}
	if err := temporary.Close(); err != nil {
		return "", err
	}
	return path, nil
}
