// Package heldfile keeps sidecar handles and their identities while a model
// session or request owns them. On systems without mandatory write locks it
// revalidates the named file before reusing its held identity.
package heldfile

import (
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/pathidentity"
)

// Set is the files held for their owners, by their absolute paths. Open, where set, opens a file in place of the open
// that shares reading alone, as a check counting the opens gives it.
type Set struct {
	Open     func(path string) (*os.File, error)
	identify func(*os.File, os.FileInfo) (artifact.ID, error)
	mu       sync.Mutex
	// files are the files held, and owners the directories held for them, each with how many owners hold it, every
	// file's where a directory is "".
	files  map[string]*held
	owners map[string]int
}

// held is one file a Set holds: the handle that keeps it as it was named, its stat snapshot for hosts
// without mandatory write refusal, and its identity by those bytes.
type held struct {
	file *os.File
	info os.FileInfo
	id   artifact.ID
}

// Session is the process's held files, which a picture request's naming (capabilityruntime.Contents) and its reading
// (latentimage) share, held for a picture session from its load to its close and for a request until it is served.
var Session = &Set{}

// Use installs an identifier for newly opened files and returns the previous
// binding's restoration, so a test sharing the session can release it.
func (s *Set) Use(identify func(*os.File, os.FileInfo) (artifact.ID, error)) func() {
	s.mu.Lock()
	previous := s.identify
	s.identify = identify
	s.mu.Unlock()
	return func() { s.Use(previous) }
}

// DigestReader adapts the current session identifier for readers that own their handles.
// Without discovery, let the reader hash the file itself.
func (s *Set) DigestReader() func(*os.File, os.FileInfo) ([sha256.Size]byte, error) {
	s.mu.Lock()
	identify := s.identify
	s.mu.Unlock()
	if identify == nil {
		return nil
	}
	return func(f *os.File, info os.FileInfo) ([sha256.Size]byte, error) {
		id, err := identify(f, info)
		if err == nil && id.Kind() != artifact.KindFile {
			err = errors.New("heldfile: expected a file identity")
		}
		return id.Digest(), err
	}
}

// Own holds the files under directory, every file where directory is "", from their next naming until the release it
// returns runs: a picture session owns its model's directory from its load to its close, and a request the files it
// names until it is served. A file stays held while any owner's directory holds it, and is let go with the last.
func (s *Set) Own(directory string) (func() error, error) {
	key := ""
	if directory != "" {
		var err error
		if key, err = filepath.Abs(directory); err != nil {
			return nil, err
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.owners == nil {
		s.owners = map[string]int{}
	}
	s.owners[key]++
	return sync.OnceValue(func() error {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.owners[key]--; s.owners[key] == 0 {
			delete(s.owners, key)
		}
		var err error
		for path, file := range s.files {
			if !s.owned(path) {
				err = errors.Join(err, file.file.Close())
				delete(s.files, path)
			}
		}
		return err
	}), nil
}

// owned says an owner holds the directory path lies in, under s.mu.
func (s *Set) owned(path string) bool {
	for directory := range s.owners {
		if directory == "" || path == directory || strings.HasPrefix(path, directory+string(filepath.Separator)) {
			return true
		}
	}
	return false
}

// Identity is the identity by its bytes of the file at path. A file an owner holds (Own) is held from its first naming:
// on hosts that refuse concurrent writers (RefusesWriters), the first open locks out writers and later calls read
// nothing; on hosts without mandatory share locks, later calls verify the file version so an in-place
// edit, replacement, or deletion invalidates the held handle and re-hashes the live file rather than returning a stale
// digest. Even a memo hit holds the open handle. An unowned file is closed immediately.
func (s *Set) Identity(path string) (artifact.ID, error) {
	key, err := filepath.Abs(dataroot.ReadPath(path))
	if err != nil {
		return artifact.ID{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if existing, ok := s.files[key]; ok {
		if RefusesWriters {
			return existing.id, nil
		}
		current, present, statErr := pathidentity.Present(key)
		if statErr != nil {
			return artifact.ID{}, statErr
		}
		if present && existing.info != nil &&
			fsatomic.SameFileVersion(existing.info, current) {
			return existing.id, nil
		}
		// The file was only read, and is identified again below.
		_ = existing.file.Close()
		delete(s.files, key)
	}
	opener := s.Open
	if opener == nil {
		opener = open
	}
	file, err := opener(key)
	if err != nil {
		return artifact.ID{}, err
	}
	info, statErr := file.Stat()
	if statErr != nil {
		return artifact.ID{}, errors.Join(statErr, file.Close())
	}
	var id artifact.ID
	if s.identify != nil {
		id, err = s.identify(file, info)
	} else {
		id, _, err = artifact.Identify(artifact.KindFile, file)
	}
	if err == nil && !RefusesWriters {
		current, statErr := os.Stat(key)
		if statErr != nil || !fsatomic.SameFileVersion(info, current) {
			return artifact.ID{}, errors.Join(statErr, errors.New("heldfile: file changed while identifying "+key), file.Close())
		}
	}
	if err != nil || !s.owned(key) {
		return id, errors.Join(err, file.Close())
	}
	if s.files == nil {
		s.files = map[string]*held{}
	}
	s.files[key] = &held{file: file, info: info, id: id}
	return id, nil
}
