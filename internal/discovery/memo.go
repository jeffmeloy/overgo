package discovery

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"maps"
	"os"
	"path/filepath"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
)

// Memo remembers file digests across the passes that judge a file's bytes: the
// catalog's, a cell's binding and its producer's inventory (Identify).
// A remembered identity is reused only while the file's size and modification
// time are unchanged since it was hashed, so the claim it carries is exact:
// this is the digest of these bytes as last read. Callers assume immutable
// artifact files; a size or modification-time change forces hashing again.
// Callers without a memo hash every file.
type Memo struct {
	mu      sync.Mutex
	entries map[string]memoEntry
	// loaded counts the entries seeded from persisted evidence; dirty
	// reports hashing added identities since, so publishing is a no-op
	// for a memo that answered purely from what it loaded.
	loaded int
	dirty  bool
	// unread is why the persisted evidence, or the data root its rows are found under, could not be read (Unread).
	unread error
}

// Unread is why the memo loaded less than the store keeps: its persisted evidence, or the data root a row from another
// host is found under, could not be read. A memo that cold-started from no evidence says nothing.
func (m *Memo) Unread() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.unread
}

type memoEntry struct {
	identity fileIdentity
	size     int64
	modified time.Time
	// Bind a regular file to its inode as soon as this process observes it.
	info os.FileInfo
}

// NewMemo returns an empty digest memo.
func NewMemo() *Memo { return &Memo{entries: map[string]memoEntry{}} }

// absorb takes into m each identity other holds, other's where both hold one, and marks m changed, so a pass whose
// memo another pass published past keeps what both hashed (keepMemo).
func (m *Memo) absorb(other *Memo) {
	other.mu.Lock()
	entries := make(map[string]memoEntry, len(other.entries))
	maps.Copy(entries, other.entries)
	other.mu.Unlock()
	m.mu.Lock()
	defer m.mu.Unlock()
	maps.Copy(m.entries, entries)
	m.dirty = true
}

// lookup returns the remembered identity if the file still matches the stat
// under which it was hashed.
func (m *Memo) lookup(key string, info os.FileInfo) (fileIdentity, bool) {
	if m == nil {
		return fileIdentity{}, false
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	entry, ok := m.entries[key]
	if !ok || entry.size != info.Size() || !entry.modified.Equal(info.ModTime()) {
		return fileIdentity{}, false
	}
	if info.Mode().IsRegular() {
		if entry.info != nil && !os.SameFile(entry.info, info) {
			return fileIdentity{}, false
		}
		if entry.info == nil {
			entry.info = info
			m.entries[key] = entry
		}
	}
	return entry.identity, true
}

// Claim is the identity remembered for the weights file at path, and the size
// it had, while the file's size and modification time still match what was
// hashed. It never reads the file: whoever reads the bytes next must prove the
// claim, and a claim they do not carry must fail that read. An absent file has none; one that cannot be stat'ed has
// none either, said here, and the read of its bytes that follows meets the same failure (modelartifact.Claimer).
func (m *Memo) Claim(path string) (artifact.ID, uint64, bool) {
	info, err := os.Stat(path)
	if err == nil && info.IsDir() {
		// A model served from its own files is claimed by its directory's signature.
		info, err = directorySignature(path)
	}
	if errors.Is(err, fs.ErrNotExist) {
		return artifact.ID{}, 0, false
	}
	if err != nil {
		log.Printf("discovery: no claim on %s, whose bytes are read whole: %v", path, err)
		return artifact.ID{}, 0, false
	}
	identity, found := m.fileClaim(path, artifact.KindTensorSet, info)
	return identity.id, identity.size, found && identity.present
}

// fileClaim reuses raw bytes under either file kind. Directory views have
// their own signatures and are never interchangeable with regular files.
func (m *Memo) fileClaim(path string, kind artifact.Kind, info os.FileInfo) (fileIdentity, bool) {
	if !info.Mode().IsRegular() || kind != artifact.KindFile && kind != artifact.KindTensorSet {
		return m.lookup(path+"\x00"+kind.String(), info)
	}
	// Bind both persisted names to the inode on the first lookup. Leaving
	// one unobserved could grant its old digest to a same-stat replacement.
	var claimed fileIdentity
	for _, source := range [...]artifact.Kind{artifact.KindFile, artifact.KindTensorSet} {
		identity, hit := m.lookup(path+"\x00"+source.String(), info)
		if !hit || !identity.present || identity.size != uint64(info.Size()) || identity.id.Kind() != source {
			continue
		}
		if claimed.present && claimed.id.Digest() != identity.id.Digest() {
			return fileIdentity{}, false
		}
		claimed = identity
	}
	if !claimed.present || claimed.id.Kind() == kind {
		return claimed, claimed.present
	}
	var err error
	claimed.id, err = artifact.NewID(kind, claimed.id.Digest())
	return claimed, err == nil
}

// IdentifyHeld identifies an already opened sidecar, keeping the open handle
// as the authority for both its stat and its bytes on a miss.
func (m *Memo) IdentifyHeld(file *os.File, info os.FileInfo) (artifact.ID, error) {
	if !info.Mode().IsRegular() {
		return artifact.ID{}, fmt.Errorf("discovery: %s is no regular file", file.Name())
	}
	path, err := filepath.EvalSymlinks(file.Name())
	if err != nil {
		return artifact.ID{}, err
	}
	if known, hit := m.fileClaim(path, artifact.KindFile, info); hit {
		return known.id, nil
	}
	id, size, err := artifact.Identify(artifact.KindFile, file)
	if err != nil {
		return artifact.ID{}, err
	}
	after, err := file.Stat()
	if err != nil {
		return artifact.ID{}, err
	}
	if info.Size() != int64(size) || after.Size() != info.Size() || !info.ModTime().Equal(after.ModTime()) {
		return artifact.ID{}, fmt.Errorf("discovery: %s changed while hashing", path)
	}
	m.record(path+"\x00"+artifact.KindFile.String(), info, fileIdentity{id: id, size: size, present: true})
	return id, nil
}

// Identify is the identity of kind of the regular file at path, and its size, as a modelartifact.Identifier: the one
// the memo remembers while the file's size and modification time are those it was read under, else its bytes read
// whole (modelartifact.ReadIdentity) and remembered under the stat they were read under. Every judge of a file's bytes
// a cell consumes reads them through it, so unchanged weights are read once and not at every judging of them: the
// catalog's, a cell's binding (cmd/validate's consumedFiles) and its producer's inventory (cmd/recipe), where each had
// read them again, a measurement's dry run 230.95 GB and its preflight some 550 GB more (SQA-756).
func (m *Memo) Identify(ctx context.Context, path string, kind artifact.Kind) (artifact.ID, uint64, error) {
	identity, err := m.identify(ctx, path, kind)
	return identity.id, identity.size, err
}

// identify is Identify's identity of the regular file at path, remembered under path and kind; a directory is no
// file, whatever a view of it is remembered as (identifyDirectory).
func (m *Memo) identify(ctx context.Context, path string, kind artifact.Kind) (fileIdentity, error) {
	key := path + "\x00" + kind.String()
	info, err := os.Stat(path)
	if err != nil {
		return fileIdentity{}, err
	}
	if !info.Mode().IsRegular() {
		return fileIdentity{}, fmt.Errorf("discovery: %s is no regular file", path)
	}
	if remembered, hit := m.fileClaim(path, kind, info); hit {
		return remembered, nil
	}
	id, read, err := modelartifact.ReadIdentity(ctx, path, kind)
	if err != nil {
		return fileIdentity{}, err
	}
	identity := fileIdentity{id: id, size: uint64(read.Size()), present: true}
	m.record(key, read, identity)
	return identity, nil
}

// record remembers one hashed identity under the stat that held while hashing.
func (m *Memo) record(key string, info os.FileInfo, identity fileIdentity) {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.entries[key] = memoEntry{identity: identity, size: info.Size(), modified: info.ModTime(), info: info}
	m.dirty = true
}
