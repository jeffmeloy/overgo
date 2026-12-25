package modelartifact

import (
	"crypto/sha256"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"time"

	"overgo/internal/fsatomic"
	"overgo/internal/pathidentity"
)

// ModelVersion is the version of the model's file or directory at path: while it stands, what was read of the bytes there
// still holds. A directory's changes with any file in it.
func ModelVersion(path string) (string, error) {
	info, err := os.Stat(path)
	if err == nil && info.IsDir() {
		info, err = DirectorySignature(path)
	}
	if err != nil {
		return "", err
	}
	return SourceVersion(info), nil
}

// SourceVersion is the version a stat states: a file's (fsatomic.FileVersion), or a directory's signature.
func SourceVersion(info os.FileInfo) string {
	if dir, ok := info.(directoryInfo); ok {
		return dir.version
	}
	return fsatomic.FileVersion(info)
}

// DirectorySignature states a directory as a stat whose version includes each member name and version in ReadDir order.
func DirectorySignature(path string) (os.FileInfo, error) {
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, err
	}
	hash := sha256.New()
	signature := directoryInfo{name: filepath.Base(path)}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, present, err := pathidentity.Present(filepath.Join(path, entry.Name()))
		if err != nil {
			return nil, err
		}
		if !present || !info.Mode().IsRegular() {
			continue
		}
		fmt.Fprintf(hash, "%s\x00%s\x00", entry.Name(), fsatomic.FileVersion(info))
		signature.size += info.Size()
		if info.ModTime().After(signature.modified) {
			signature.modified = info.ModTime()
		}
	}
	signature.version = fmt.Sprintf("dir:%x", hash.Sum(nil))
	return signature, nil
}

// directoryInfo is a directory's signature as a file stat (DirectorySignature).
type directoryInfo struct {
	version  string
	name     string
	size     int64
	modified time.Time
}

// Name is the directory's base name.
func (info directoryInfo) Name() string { return info.name }

// Size is the sum of its files' sizes.
func (info directoryInfo) Size() int64 { return info.size }

// Mode says it is a directory.
func (info directoryInfo) Mode() fs.FileMode { return fs.ModeDir }

// ModTime is its newest file's time.
func (info directoryInfo) ModTime() time.Time { return info.modified }

// IsDir is true.
func (info directoryInfo) IsDir() bool { return true }

// Sys is nil: the signature has no system stat.
func (info directoryInfo) Sys() any { return nil }
