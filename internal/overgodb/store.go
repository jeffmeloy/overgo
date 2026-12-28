// Package overgodb is the durable artifact catalog: a hash-chained
// record log replayed into content, manifest, alias, and lineage state,
// queried through bounded projections and compacted by retention.
package overgodb

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/pathidentity"
	"overgo/internal/processlock"
	"overgo/internal/strictjson"
)

var (
	// ErrClosed reports an operation against a store already closed.
	ErrClosed = errors.New("overgodb: store is closed")
	// ErrReadOnly reports a mutation attempted through a read-only handle.
	ErrReadOnly = errors.New("overgodb: store is read-only")
	// ErrBatchKeyConflict reports a batch key that already names different content.
	ErrBatchKeyConflict = errors.New("overgodb: batch key already names different content")
	// errStoreAbsent reports a writable open of a path that holds no store.
	errStoreAbsent = errors.New("overgodb: no store here; Create starts one")
	// ErrArtifactConflict reports an artifact identity carrying conflicting facts.
	ErrArtifactConflict = errors.New("overgodb: artifact identity has conflicting facts")
	// ErrAliasConflict reports an alias compare-and-set whose expected target no longer holds.
	ErrAliasConflict = errors.New("overgodb: alias compare-and-set failed")
	// ErrHeadConflict reports a commit precondition naming a head the store has moved past.
	ErrHeadConflict = artifact.ErrCommitPrecondition
	// ErrLineageCycle reports a lineage edge that would close a cycle.
	ErrLineageCycle = errors.New("overgodb: lineage cycle")
	// ErrStoreFaulted reports a store that must be reopened after an uncertain append.
	ErrStoreFaulted = errors.New("overgodb: store requires reopen after uncertain append")
	// ErrSnapshotAnchor reports a snapshot whose anchor commit is absent from the chain.
	ErrSnapshotAnchor = errors.New("overgodb: snapshot anchor is absent from commit chain")
	errPayloadLimit   = errors.New("overgodb: payload limit exceeded")
	// ErrNoChange reports a batch that leaves catalog state unchanged.
	ErrNoChange = artifact.ErrNoChange
	// ErrContentReleased reports content whose bytes a later commit released.
	ErrContentReleased = errors.New("overgodb: content bytes released")
)

type relationKey struct {
	child    artifact.ID
	parent   artifact.ID
	relation artifact.Relation
}

type committedBatch struct {
	key        string
	id         artifact.CommitID
	payload    [sha256.Size]byte
	sequence   uint64
	coordinate commitCoordinate
}

type persistedTransaction struct {
	Request [sha256.Size]byte     `json:"request"`
	Delta   artifact.Batch        `json:"delta"`
	Content []artifact.Descriptor `json:"content,omitempty"`
	// BlobContent lists descriptors whose bytes were made durable in
	// the blob store before this frame was appended; the envelope
	// carries intent and identity, never the bytes.
	BlobContent []artifact.Descriptor `json:"blob_content,omitempty"`
}

type contentLocator struct {
	offset   int64
	size     int64
	sequence uint64
	// blob marks content whose bytes live in the content-addressed
	// blob store rather than inline in the journal frame.
	blob bool
	// segment names the sealed segment holding inline bytes; activeSegment
	// while they are still in the journal. A seal copies the journal whole,
	// so the offset holds in the segment it becomes.
	segment uint64
	// released is the commit sequence that released the bytes; zero
	// while they are durable. The introduction sequence stays put so
	// the commit that first made the bytes durable remains answerable.
	released uint64
}

// catalogState is the aggregate transaction view over the six
// concrete facet owners; commit order drives every facet exactly once.
type catalogState struct {
	artifacts artifactFacet
	contents  contentFacet
	lineage   lineageFacet
	causality causalityFacet
	locations locationFacet
	aliases   aliasFacet
	commits   commitFacet
}

func newCatalogState() catalogState {
	return catalogState{
		artifacts: newArtifactFacet(0, 0), contents: newContentFacet(0), lineage: newLineageFacet(),
		causality: newCausalityFacet(), locations: newLocationFacet(), aliases: newAliasFacet(0), commits: newCommitFacet(0, 0),
	}
}

func (s catalogState) validate(batch artifact.Batch) error {
	added, err := s.artifacts.validate(batch)
	if err != nil {
		return err
	}
	hasArtifact := func(id artifact.ID) bool { return s.hasArtifact(id, added) }
	if err := s.aliases.validate(batch, hasArtifact); err != nil {
		return err
	}
	if err := s.lineage.validate(batch, hasArtifact); err != nil {
		return err
	}
	if err := s.causality.validate(batch, hasArtifact); err != nil {
		return err
	}
	if err := s.locations.validate(batch, hasArtifact); err != nil {
		return err
	}
	return s.validateReleases(batch)
}

// validateReleases refuses a release of bytes that were never durable and
// a release of a current alias target: an alias is a live claim on its
// target, so releasing the target's bytes would break a resolvable chain.
func (s catalogState) validateReleases(batch artifact.Batch) error {
	if len(batch.Releases) == 0 {
		return nil
	}
	bound := map[artifact.ID]string{}
	s.aliases.each(func(name string, target artifact.ID) {
		if current, taken := bound[target]; !taken || name < current {
			bound[target] = name
		}
	})
	for _, release := range batch.Releases {
		if _, recorded := s.contents.locator(release); !recorded {
			return fmt.Errorf("overgodb: release names content that was never durable: %s", release)
		}
		if name, aliased := bound[release]; aliased {
			return fmt.Errorf("overgodb: release names alias target %s (%q)", release, name)
		}
	}
	return nil
}

func (s catalogState) hasArtifact(id artifact.ID, added map[artifact.ID]struct{}) bool {
	if s.artifacts.has(id) {
		return true
	}
	_, ok := added[id]
	return ok
}

// acceptAll asks every registered projection to accept the commit;
// the first refusal wins and nothing has been published.
func (s *catalogState) acceptAll(batch artifact.Batch, locators map[artifact.ID]contentLocator, sequence uint64) error {
	for _, registered := range projections(s) {
		if err := registered.view.accept(batch, locators, sequence); err != nil {
			return fmt.Errorf("projection %s refuses commit: %w", registered.name, err)
		}
	}
	return nil
}

func (s *catalogState) apply(batch artifact.Batch, locators map[artifact.ID]contentLocator, sequence uint64) {
	for _, registered := range projections(s) {
		registered.view.applyCommit(batch, locators, sequence)
	}
}

func (s catalogState) delta(batch artifact.Batch) artifact.Batch {
	delta := artifact.Batch{Key: batch.Key, ExpectedHead: artifact.ClonePointer(batch.ExpectedHead), Producer: batch.Producer}
	s.artifacts.delta(batch, &delta)
	s.contents.delta(batch, &delta)
	s.aliases.delta(batch, &delta)
	s.lineage.delta(batch, &delta)
	s.causality.delta(batch, &delta)
	s.locations.delta(batch, &delta)
	return delta
}

func (s catalogState) commit(key string) (committedBatch, bool) { return s.commits.lookup(key) }

func (s *catalogState) addCommit(commit committedBatch) { s.commits.add(commit) }

// Store is the hash-chained artifact catalog: a replayed record log
// projected into slots, aliases, and lineage under one lock.
type Store struct {
	mu        sync.RWMutex
	log       *recordLog
	blobs     blobStore
	state     catalogState
	head      artifact.CommitID
	sequence  uint64
	replayEnd int64
	// tornBytes is what the open cut from the journal's end (TornTail).
	tornBytes int64
	readOnly  bool
	closed    bool
	fault     error
	root      string
	// source is the data root the store's base reads files from, read-only (dataroot.ReadSource).
	source   string
	snapshot SnapshotReplay
	// anchored is the sequence of the checkpoint the state was loaded from, zero when it was
	// replayed whole, and tail is how many records past it a writer may leave when it closes.
	anchored, tail uint64
}

// checkpointTail is how many records a writer may leave in the journal past
// the store's checkpoint when it closes. A writer that closes with more
// writes a checkpoint first, so an open replays at most about that many.
// Measured on 2026-10-13 on a copy of the installed store of 88,536 records,
// whose checkpoint was 39,324 records old: an open took 3.65 s, and 0.85 s
// from a checkpoint at the head, so a record replays in about 71 microseconds
// and a tail of this size in about 0.3 s. Writing the checkpoint took 8 s
// beside other work, which a writer then pays once in this many records.
// Measured again on 2026-12-12 on a copy of 161,144 records with a tail of
// 4,072, its frames decoded on every processor (replayFrames): the tail
// replayed in 37 to 45 ms, about 10 microseconds a record, of a 0.18 s open.
// A restore leaves this much room past what it files for the tail.
const checkpointTail = 4096

// Initialized reports whether root holds an initialized OvergoDB journal.
func Initialized(root string) bool {
	if root == "" {
		return false
	}
	info, err := os.Stat(filepath.Join(root, storeFilename))
	return err == nil && !info.IsDir()
}

// Open replays the store and returns a writable handle without waiting for a writer.
func Open(root string) (*Store, error) {
	return open(nil, root, openExisting)
}

// Create opens the store under root, starting it when none is there. It is the
// one way to start a store: Open refuses a path that holds nothing, so a mistyped
// path fails rather than writing a run where nothing reads it.
func Create(root string) (*Store, error) {
	if root == "" {
		return nil, errors.New("overgodb: empty root")
	}
	if err := os.MkdirAll(filepath.Dir(root), storeDirectoryMode); err != nil {
		return nil, err
	}
	return open(nil, root, openOrStart)
}

// OpenContext waits for startup write access until release or caller cancellation.
func OpenContext(ctx context.Context, root string) (*Store, error) {
	if ctx == nil {
		return nil, errors.New("overgodb: opening with cancellation requires a context")
	}
	return open(ctx, root, openExisting)
}

// OpenReadOnly replays the store under root without taking the write lock.
func OpenReadOnly(root string) (*Store, error) {
	return open(nil, root, openReadOnly)
}

// openMode is what an open of a store may do.
type openMode int

const (
	// openExisting writes to a store that is there.
	openExisting openMode = iota
	// openOrStart also starts one.
	openOrStart
	// openReadOnly replays without the write lock.
	openReadOnly
)

func open(ctx context.Context, root string, mode openMode) (*Store, error) {
	if root == "" {
		return nil, errors.New("overgodb: empty root")
	}
	readOnly := mode == openReadOnly
	named := root
	var err error
	root, err = resolvedRoot(root)
	if errors.Is(err, os.ErrNotExist) && mode == openExisting {
		return nil, fmt.Errorf("%w: %s", errStoreAbsent, named)
	}
	if err != nil {
		return nil, err
	}
	if !readOnly {
		var lock *processlock.Lock
		var err error
		if ctx == nil {
			lock, err = processlock.Acquire(writerLockPath(root), storeFileMode)
		} else {
			lock, err = processlock.AcquireContext(ctx, writerLockPath(root), storeFileMode)
		}
		if err != nil {
			return nil, err
		}
		defer lock.Close()
		// Asked under the lock: a cutover moves the store away while it holds it,
		// and a writer that arrives then waits rather than finding nothing. A
		// cutover killed between its renames leaves the store moved aside and
		// nothing at its name, and starting one there would serve an empty store
		// beside it.
		if _, err := os.Stat(root); errors.Is(err, os.ErrNotExist) {
			if mode == openExisting {
				return nil, fmt.Errorf("%w: %s", errStoreAbsent, named)
			}
			aside, err := supersededSibling(root)
			if err != nil {
				return nil, err
			}
			if aside != "" {
				return nil, fmt.Errorf("overgodb: no store at %s, and %s holds the one a cutover moved aside; move it back before a store starts there", named, aside)
			}
		}
	}
	source, err := dataroot.ReadSource(filepath.Dir(root))
	if err != nil {
		return nil, err
	}
	store := &Store{readOnly: readOnly, root: root, source: source, blobs: newBlobStore(root), tail: checkpointTail}
	if err := store.replayLocked(); err != nil {
		return nil, err
	}
	if ctx != nil {
		if err := contextError(ctx); err != nil {
			return nil, errors.Join(err, store.log.Close())
		}
	}
	return store, nil
}

// supersededMarker joins a store's name to the head it held when a cutover moved it aside.
const supersededMarker = ".superseded-"

// supersededSibling is a store a cutover moved aside from root and did not
// replace (ReplaceStore), or nothing when root's directory holds none.
func supersededSibling(root string) (string, error) {
	entries, err := os.ReadDir(filepath.Dir(root))
	if err != nil {
		return "", err
	}
	prefix := filepath.Base(root) + supersededMarker
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), prefix) {
			return filepath.Join(filepath.Dir(root), entry.Name()), nil
		}
	}
	return "", nil
}

// resolvedRoot gives aliases of a store one writer authority, including a
// missing root between cutover renames. Its parent must already exist.
func resolvedRoot(root string) (string, error) {
	absolute, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(absolute)
	if err == nil || !os.IsNotExist(err) {
		return resolved, err
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(absolute))
	return filepath.Join(parent, filepath.Base(absolute)), err
}

// The lock stays beside a canonical store root, so cutover
// cannot move its writer authority. Store open resolves root aliases first.
// Older binaries using the in-store lock must be stopped before upgrading.
func writerLockPath(root string) string { return filepath.Clean(root) + ".lock" }

// ReplaceStore publishes a checked candidate only while live still has the
// expected head. It excludes writers and startup across both renames and keeps
// the original beside live; a failed or cancelled second rename restores it.
// The caller owns candidate verification and checkout mutation authorization.
func ReplaceStore(ctx context.Context, live, candidate, expectedHead string) (string, error) {
	live, err := resolvedRoot(live)
	if err != nil {
		return "", err
	}
	candidate, err = resolvedRoot(candidate)
	if err != nil {
		return "", err
	}
	lock, err := processlock.AcquireContext(ctx, writerLockPath(live), storeFileMode)
	if err != nil {
		return "", err
	}
	defer lock.Close()
	// A candidate with an active writer is refused; never wait holding live
	// for a competing replacement in the opposite direction.
	candidateLock, err := processlock.Acquire(writerLockPath(candidate), storeFileMode)
	if err != nil {
		return "", err
	}
	defer candidateLock.Close()
	superseded := fmt.Sprintf("%s%s%.12s", live, supersededMarker, expectedHead)
	if _, err := os.Lstat(superseded); err == nil {
		return "", fmt.Errorf("overgodb: superseded path %q already exists", superseded)
	} else if !os.IsNotExist(err) {
		return "", err
	}
	store, err := OpenReadOnly(live)
	if err != nil {
		return "", err
	}
	head, _ := store.Head()
	if err := store.Close(); err != nil {
		return "", err
	}
	if !head.Valid() || head.String() != expectedHead {
		return "", fmt.Errorf("overgodb: store head changed from %s to %s; rebuild the candidate", expectedHead, head)
	}
	if err := contextError(ctx); err != nil {
		return "", err
	}
	if err := os.Rename(live, superseded); err != nil {
		return "", err
	}
	err = contextError(ctx)
	if err == nil {
		err = os.Rename(candidate, live)
	}
	if err != nil {
		return "", errors.Join(err, os.Rename(superseded, live))
	}
	return superseded, nil
}

// SnapshotReplay reports checkpoint use or fallback.
func (s *Store) SnapshotReplay() SnapshotReplay {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.snapshot
}

func (s *Store) applyRecord(record logRecord) error {
	return commitCoordinator{state: &s.state, log: s.log, blobs: s.blobs}.replay(record)
}

// Refresh applies the validated committed tail to this handle.
func (s *Store) Refresh(ctx context.Context) error {
	if !s.readOnly {
		return s.writeTransaction(ctx, nil)
	}
	if err := contextError(ctx); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(false); err != nil {
		return err
	}
	return s.refreshLocked()
}

// writeTransaction owns refresh, mutation and publication under OS exclusion.
// Acquire before the local mutex so queued writers remain cancellable and do
// not block reads. A nil mutation requests only a refreshed view.
func (s *Store) writeTransaction(ctx context.Context, mutate func() error) error {
	lock, err := processlock.AcquireContext(ctx, writerLockPath(s.root), storeFileMode)
	if err != nil {
		return err
	}
	defer lock.Close()
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ready(true); err != nil {
		return err
	}
	if err := s.refreshLocked(); err != nil {
		return err
	}
	if err := contextError(ctx); err != nil {
		return err
	}
	if mutate != nil {
		return mutate()
	}
	return nil
}

func (s *Store) refreshLocked() error {
	held, err := s.log.file.Stat()
	if err != nil {
		return err
	}
	current, err := os.Stat(filepath.Join(s.root, storeFilename))
	if err != nil {
		return err
	}
	if !os.SameFile(held, current) {
		return fmt.Errorf("overgodb: store %q was replaced; close this handle and reopen", s.root)
	}
	paths, err := sealedSegmentPaths(s.root)
	if err != nil {
		return err
	}
	if s.log.pendingReset || !slices.Equal(paths, s.log.sealed) {
		return s.reopenLocked()
	}

	if current.Size() < s.replayEnd {
		// The writer sealed the active segment this reader was tailing;
		// rebuild the view from the journal chain at the current head.
		return s.reopenLocked()
	}
	result, err := s.log.refresh(replayAnchor{sequence: s.sequence, head: s.head, offset: s.replayEnd}, s.replayEnd, s.applyRecord)
	if errors.Is(err, ErrSnapshotAnchor) {
		// The tail no longer chains from this reader's head: the writer
		// rotated and refilled the active segment past the old offset.
		return s.reopenLocked()
	}
	if err != nil {
		s.fault = err
		return err
	}
	if !s.readOnly {
		if result.recovered {
			if err := s.log.file.Truncate(result.validEnd); err != nil {
				s.fault = err
				return err
			}
			if err := s.log.file.Sync(); err != nil {
				s.fault = err
				return err
			}
		}
		if _, err := s.log.file.Seek(result.validEnd, io.SeekStart); err != nil {
			s.fault = err
			return err
		}
	}
	s.head, s.sequence, s.replayEnd = result.head, result.sequence, result.validEnd
	return nil
}

// reopenLocked rebuilds the view after segment rotation. Writable callers hold
// process exclusion throughout replay and torn-tail recovery.
func (s *Store) reopenLocked() error {
	// The journal it held was rotated away: the replay opens the one that stands now.
	_ = s.log.Close()
	if err := s.replayLocked(); err != nil {
		s.fault = err
		return err
	}
	return nil
}

// replayLocked builds the store's state as an open does, and as a handle does
// again once the journal it tailed was sealed: from the newest checkpoint
// generation that verifies and the journal after it. A checkpoint generation
// is the verified anchor; when none verifies, or the journal does not continue
// the one that does, the whole journal is replayed and the store says why.
// Checkpoints are acceleration, not authority.
func (s *Store) replayLocked() error {
	state, anchor, loaded, refused := loadProjectionCheckpoints(s.root)
	s.snapshot = SnapshotReplay{Loaded: loaded, Path: filepath.Join(s.root, checkpointDirectory), Fallback: refused}
	if !loaded {
		state, s.snapshot.Path = newCatalogState(), ""
	}
	s.state = state
	log, replay, err := openRecordLog(s.root, s.readOnly, anchor, s.applyRecord)
	if errors.Is(err, ErrSnapshotAnchor) && loaded {
		s.state, anchor = newCatalogState(), replayAnchor{}
		s.snapshot.Loaded, s.snapshot.Fallback = false, ErrSnapshotAnchor.Error()
		log, replay, err = openRecordLog(s.root, s.readOnly, anchor, s.applyRecord)
	}
	if err != nil {
		return err
	}
	s.log, s.head, s.sequence, s.replayEnd, s.anchored = log, replay.head, replay.sequence, replay.validEnd, anchor.sequence
	s.tornBytes = replay.tornBytes
	return nil
}

// TornTail is the bytes the store's open cut from its journal's end, past the last whole commit: a frame a dying
// writer left part of, or the zeros of one that never reached the disk. Zero for a journal that ended whole.
func (s *Store) TornTail() int64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.tornBytes
}

// sealLocked publishes an immutable journal segment before resetting the active file.
func (s *Store) sealLocked() error {
	if s.sequence == 0 {
		return errors.New("overgodb: cannot seal an empty journal")
	}
	if s.replayEnd <= storeHeaderBytes {
		return errors.New("overgodb: nothing to seal: the active segment holds no frames")
	}
	directory := filepath.Join(s.root, segmentDirectory)
	if err := os.MkdirAll(directory, storeDirectoryMode); err != nil {
		return fmt.Errorf("overgodb: create segment directory: %w", err)
	}
	if err := s.log.file.Sync(); err != nil {
		return fmt.Errorf("overgodb: sync active segment: %w", err)
	}
	// Copy-then-truncate keeps the active file handle stable for every
	// concurrent reader (Windows refuses to rename a tailed file): the
	// sealed bytes publish through a staged rename inside the segment
	// directory, and only then does the active file shrink back to its
	// header -- which is exactly the signal tailing readers rebuild on.
	if _, err := s.log.file.Seek(0, io.SeekStart); err != nil {
		return fmt.Errorf("overgodb: seek active segment: %w", err)
	}
	staging, err := os.CreateTemp(directory, ".staging-*")
	if err != nil {
		return fmt.Errorf("overgodb: stage sealed segment: %w", err)
	}
	stagingPath := staging.Name()
	_, copyErr := io.Copy(staging, s.log.file)
	syncErr := staging.Sync()
	closeErr := staging.Close()
	if err := errors.Join(copyErr, syncErr, closeErr); err != nil {
		return errors.Join(fmt.Errorf("overgodb: copy sealed segment: %w", err), fsatomic.Remove(stagingPath))
	}
	sealed := segmentPath(s.root, s.sequence)
	if _, held, err := pathidentity.Present(sealed); held || err != nil {
		return errors.Join(err, fmt.Errorf("overgodb: sealed segment %s already exists or cannot be read", filepath.Base(sealed)), fsatomic.Remove(stagingPath))
	}
	// The segment's name reaches the disk before the journal that held its commits is emptied: a rename that had not,
	// with only the journal's truncation durable, lost every commit the seal held (SyncDirectory does nothing on Windows).
	if err := fsatomic.Replace(stagingPath, sealed); err != nil {
		return errors.Join(fmt.Errorf("overgodb: publish sealed segment: %w", err), fsatomic.Remove(stagingPath))
	}
	for index := range s.state.commits.ordered {
		commit := &s.state.commits.ordered[index]
		if commit.coordinate.segment == activeSegment && commit.coordinate.valid() {
			commit.coordinate.segment = s.sequence
		}
	}
	// Inline bytes leave the journal with their frames: the locator follows
	// them into the segment before the journal shrinks under it.
	for id, locator := range s.state.contents.locators {
		if !locator.blob && locator.segment == activeSegment {
			locator.segment = s.sequence
			s.state.contents.locators[id] = locator
		}
	}
	if err := s.log.file.Truncate(storeHeaderBytes); err != nil {
		return fmt.Errorf("overgodb: reset active segment: %w", err)
	}
	if err := s.log.file.Sync(); err != nil {
		return fmt.Errorf("overgodb: sync fresh active segment: %w", err)
	}
	if _, err := s.log.file.Seek(0, io.SeekEnd); err != nil {
		return fmt.Errorf("overgodb: seek fresh active end: %w", err)
	}
	s.replayEnd = storeHeaderBytes
	s.log.sealed = append(s.log.sealed, sealed)
	return nil
}

// Commit appends one effective transaction under no producer: the batch is
// normalized, reduced to its delta against current state, and chained onto
// the head. A delta that introduces a guarded artifact kind is refused.
func (s *Store) Commit(ctx context.Context, batch artifact.Batch) (artifact.CommitID, error) {
	return s.CommitAs(ctx, Producer{}, batch)
}

// CommitAs is Commit under a producer capability, the only door for the
// artifact kinds recorded under its name. The frame records the name; the
// request digest does not carry it, because who asked is no part of what was
// asked: a repeat of a committed batch replays through either door and mints
// nothing.
func (s *Store) CommitAs(ctx context.Context, producer Producer, batch artifact.Batch) (artifact.CommitID, error) {
	if err := contextError(ctx); err != nil {
		return artifact.CommitID{}, err
	}
	if err := refuseAbsoluteLocations(batch); err != nil {
		return artifact.CommitID{}, err
	}
	batch.Producer = ""
	normalized, payloadHash, err := encodeBatch(batch)
	if err != nil {
		return artifact.CommitID{}, err
	}
	normalized.Producer = producer.name
	var id artifact.CommitID
	err = s.writeTransaction(ctx, func() error {
		coordinator := commitCoordinator{state: &s.state, log: s.log, blobs: s.blobs, transplant: producer.transplant, rides: batch.Rides}
		advance, replayed, err := coordinator.commit(normalized, payloadHash, s.head, s.sequence)
		if err != nil {
			if fault, ok := errors.AsType[appendFault](err); ok {
				s.fault = fault.cause
				id = advance.id
				return errors.Join(ErrStoreFaulted, fault.cause)
			}
			return err
		}
		id = advance.id
		if !replayed {
			s.sequence, s.head, s.replayEnd = advance.sequence, advance.id, advance.replayEnd
		}
		return nil
	})
	return id, err
}

// commitWithinFrames commits items as one batch where a frame admits it, and otherwise each half so, in order: no
// chunk size is chosen, and each batch is as large as a frame admits along the halving. commit commits the batch of a
// run of items as it stands then; a run no frame admits fails with errPayloadLimit before the store publishes or
// applies anything (encodeBatch, encodeTransaction), and is halved. One item no frame admits is refused.
func commitWithinFrames[T any](items []T, commit func([]T) error) error {
	if len(items) == 0 {
		return nil
	}
	err := commit(items)
	if !errors.Is(err, errPayloadLimit) {
		return err
	}
	if len(items) == 1 {
		return fmt.Errorf("overgodb: one record exceeds the frame limit: %w", err)
	}
	middle := len(items) / 2
	if err := commitWithinFrames(items[:middle], commit); err != nil {
		return err
	}
	return commitWithinFrames(items[middle:], commit)
}

// Artifact returns the committed descriptor for id, reporting presence.
func (s *Store) Artifact(ctx context.Context, id artifact.ID) (artifact.Descriptor, bool, error) {
	if err := contextError(ctx); err != nil {
		return artifact.Descriptor{}, false, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return artifact.Descriptor{}, false, err
	}
	record, ok := s.state.artifacts.record(id)
	if !ok {
		return artifact.Descriptor{}, false, nil
	}
	return record.descriptor, true, nil
}

// Manifest returns a clone of the committed manifest for id, reporting presence.
func (s *Store) Manifest(ctx context.Context, id artifact.ID) (artifact.Manifest, bool, error) {
	if err := contextError(ctx); err != nil {
		return artifact.Manifest{}, false, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return artifact.Manifest{}, false, err
	}
	record, ok := s.state.artifacts.record(id)
	if !ok || !record.hasManifest {
		return artifact.Manifest{}, false, nil
	}
	return record.manifest.Clone(), true, nil
}

// OpenContent returns the descriptor and a payload reader for the committed
// content bytes for id, reporting presence. The reader holds what the read
// took under the lock -- verified inline bytes, or an open blob file -- so no
// later seal, refresh or close of any handle changes what it yields.
func (s *Store) OpenContent(ctx context.Context, id artifact.ID) (artifact.Descriptor, io.Reader, bool, error) {
	return s.openContent(ctx, id, nil)
}

// journalRead retries a failed read once if another writer published a new
// segment. Only this locked read is repeated. Selection and user callbacks
// stay outside it. A read-only store advances only on explicit Refresh.
func journalRead[T any](ctx context.Context, s *Store, read func() (T, bool, error)) (T, bool, error) {
	var zero T
	if err := contextError(ctx); err != nil {
		return zero, false, err
	}
	attempt := func() (T, bool, error) {
		if err := s.ready(false); err != nil {
			return zero, false, err
		}
		return read()
	}
	s.mu.RLock()
	value, found, err := attempt()
	if err == nil || s.readOnly || s.closed || s.log == nil || s.fault != nil || errors.Is(err, ErrContentReleased) {
		s.mu.RUnlock()
		return value, found, errors.Join(s.fault, err)
	}
	// A short or reused frame can fail before decoding its identity. Check
	// the seal itself before refreshing, preserving errors on an unchanged log.
	paths, listErr := sealedSegmentPaths(s.root)
	moved := len(paths) > len(s.log.sealed) && slices.Equal(paths[:len(s.log.sealed)], s.log.sealed)
	s.mu.RUnlock()
	if listErr != nil {
		return zero, false, errors.Join(err, listErr)
	}
	if !moved {
		return zero, false, err
	}
	if refreshErr := s.Refresh(ctx); refreshErr != nil {
		return zero, false, errors.Join(err, refreshErr)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return attempt()
}

func (s *Store) openContent(ctx context.Context, id artifact.ID, head *HeadRead) (artifact.Descriptor, io.Reader, bool, error) {
	read, found, err := journalRead(ctx, s, func() (contentRead, bool, error) {
		record, ok := s.state.artifacts.record(id)
		if !ok {
			return contentRead{}, false, nil
		}
		if head != nil {
			locator, held := s.state.contents.locator(id)
			if !held || locator.sequence > head.sequence || record.sequence > head.sequence {
				return contentRead{}, false, nil
			}
		}
		read, found, err := s.contentLocked(id)
		read.descriptor = record.descriptor
		return read, found, err
	})
	if errors.Is(err, ErrContentReleased) {
		return artifact.Descriptor{}, nil, false, nil
	}
	if err != nil || !found {
		return artifact.Descriptor{}, nil, false, err
	}
	return read.descriptor, read.reader(), true, nil
}

// selectedContent reads one already selected identity without selecting a
// new page or advancing the head that supplied its descriptor.
func (s *Store) selectedContent(ctx context.Context, id artifact.ID) (contentRead, error) {
	read, found, err := journalRead(ctx, s, func() (contentRead, bool, error) { return s.contentLocked(id) })
	if err == nil && !found {
		return contentRead{}, fmt.Errorf("overgodb: selected content is absent: %s", id)
	}
	return read, err
}

// PresentContents reports, in caller order, the subset of ids whose
// content bytes are committed, under one state acquisition.
func (s *Store) PresentContents(ctx context.Context, ids []artifact.ID) ([]artifact.ID, error) {
	if err := contextError(ctx); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return nil, err
	}
	present := make([]artifact.ID, 0, len(ids))
	for _, id := range ids {
		if s.state.contents.has(id) {
			present = append(present, id)
		}
	}
	return present, nil
}

// VisitContents streams requested content in storage order. Each content is
// read as OpenContent reads it, under the lock and from the locator current
// then; visit runs unlocked, so it may read or write the store.
func (s *Store) VisitContents(ctx context.Context, ids []artifact.ID, visit func(artifact.Descriptor, io.Reader) error) error {
	if err := contextError(ctx); err != nil {
		return err
	}
	if visit == nil {
		return errors.New("overgodb: nil content visitor")
	}
	type entry struct {
		descriptor artifact.Descriptor
		offset     int64
	}
	s.mu.RLock()
	if err := s.ready(false); err != nil {
		s.mu.RUnlock()
		return err
	}
	entries := make([]entry, 0, len(ids))
	seen := make(map[artifact.ID]struct{}, len(ids))
	for _, id := range ids {
		if _, duplicate := seen[id]; duplicate {
			continue
		}
		seen[id] = struct{}{}
		record, found := s.state.artifacts.record(id)
		locator, hasContent := s.state.contents.locator(id)
		if !found || !hasContent {
			s.mu.RUnlock()
			return fmt.Errorf("overgodb: content is absent: %s", id)
		}
		if locator.released != 0 {
			s.mu.RUnlock()
			return fmt.Errorf("%w: %s at sequence %d", ErrContentReleased, id, locator.released)
		}
		entries = append(entries, entry{descriptor: record.descriptor, offset: locator.offset})
	}
	s.mu.RUnlock()
	sort.Slice(entries, func(i, j int) bool { return entries[i].offset < entries[j].offset })
	for _, entry := range entries {
		read, err := s.selectedContent(ctx, entry.descriptor.ID)
		if err != nil {
			return err
		}
		err = visit(entry.descriptor, read.reader())
		read.close()
		if err != nil {
			return err
		}
	}
	return nil
}

// ErrStaleContent reports inline content whose bytes are no longer where this
// handle's view places them: another handle sealed the journal and cut or
// rewrote the offset. Refresh the handle and read again.
var ErrStaleContent = errors.New("overgodb: inline content is not at its locator; refresh the handle")

// contentRead is one content as the read under the lock leaves it: inline
// bytes copied out of their frame and held to their identity, or the open
// file of its blob, which no seal, refresh, close or release can take away.
// Its holder reads it after unlocking.
type contentRead struct {
	descriptor artifact.Descriptor
	inline     []byte
	blob       io.ReadCloser
	size       int64
}

// contentLocked is the store's one content read: it resolves id's current
// locator and opens the content where that places it. The caller holds s.mu
// for reading. found is false for content never committed; released content
// is ErrContentReleased. Inline bytes come back copied and verified, so a
// seal by any handle that moved or rewrote them is ErrStaleContent, never
// other bytes; a blob comes back open and is read unlocked.
func (s *Store) contentLocked(id artifact.ID) (contentRead, bool, error) {
	locator, found := s.state.contents.locator(id)
	if !found {
		return contentRead{}, false, nil
	}
	if locator.released != 0 {
		return contentRead{}, true, fmt.Errorf("%w: %s at sequence %d", ErrContentReleased, id, locator.released)
	}
	if locator.blob {
		blob, err := s.blobs.open(id, uint64(locator.size))
		if err != nil {
			return contentRead{}, true, fmt.Errorf("overgodb: committed content %s requires an absent blob: %w", id, err)
		}
		return contentRead{blob: blob, size: locator.size}, true, nil
	}
	data := make([]byte, locator.size)
	var read int
	var err error
	if locator.segment == activeSegment {
		read, err = s.log.file.ReadAt(data, locator.offset)
	} else {
		sealed, openErr := os.Open(segmentPath(s.root, locator.segment))
		if openErr != nil {
			return contentRead{}, true, fmt.Errorf("overgodb: inline content %s requires an absent segment: %w", id, openErr)
		}
		read, err = sealed.ReadAt(data, locator.offset)
		err = errors.Join(err, sealed.Close())
	}
	if errors.Is(err, io.EOF) {
		return contentRead{}, true, fmt.Errorf("%w: %s: read %d of %d bytes", ErrStaleContent, id, read, len(data))
	}
	if err != nil {
		return contentRead{}, true, fmt.Errorf("overgodb: read inline content %s: %w", id, err)
	}
	if held, err := artifact.IdentifyBytes(id.Kind(), data); err != nil || held != id {
		return contentRead{}, true, errors.Join(err, fmt.Errorf("%w: %s: the bytes at its locator hash to another identity", ErrStaleContent, id))
	}
	return contentRead{inline: data, size: locator.size}, true, nil
}

// reader streams the content. A blob's reader closes its file at the last
// byte, so a caller that reads it whole leaks no handle.
func (r contentRead) reader() io.Reader {
	if r.blob != nil {
		return r.blob
	}
	return bytes.NewReader(r.inline)
}

// close releases a blob file its holder left part read.
func (r contentRead) close() {
	if r.blob != nil {
		_ = r.blob.Close()
	}
}

// bytes returns the content whole, reading a blob to its committed size.
func (r contentRead) bytes() ([]byte, error) {
	if r.blob == nil {
		return r.inline, nil
	}
	defer r.close()
	data, err := io.ReadAll(io.LimitReader(r.blob, r.size+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) != r.size {
		return nil, errors.New("overgodb: content locator size differs")
	}
	return data, nil
}

// HasContent reports whether committed payload bytes exist for id.
func (s *Store) HasContent(ctx context.Context, id artifact.ID) (bool, error) {
	if err := contextError(ctx); err != nil {
		return false, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return false, err
	}
	return s.state.contents.has(id), nil
}

// ResolveAlias returns the artifact currently bound to name, reporting presence.
func (s *Store) ResolveAlias(ctx context.Context, name string) (artifact.ID, bool, error) {
	if err := contextError(ctx); err != nil {
		return artifact.ID{}, false, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return artifact.ID{}, false, err
	}
	id, ok := s.state.aliases.resolve(name)
	return id, ok, nil
}

// Parents returns the lineage edges naming id as child, sorted deterministically.
func (s *Store) Parents(ctx context.Context, id artifact.ID) ([]artifact.Lineage, error) {
	return s.lineageFor(ctx, id, true)
}

// Children returns the lineage edges naming id as parent, sorted deterministically.
func (s *Store) Children(ctx context.Context, id artifact.ID) ([]artifact.Lineage, error) {
	return s.lineageFor(ctx, id, false)
}

// DataRoots returns the fixed single-root layout derived from the folder this
// store lies in, with Store bound to this store's own root directory.
func (s *Store) DataRoots() dataroot.Roots {
	roots := dataroot.ForBase(filepath.Dir(s.root))
	roots.Store, roots.Source = s.root, s.source
	return roots
}

func (s *Store) dataRoots() (dataroot.Roots, error) {
	if s.root == "" {
		return dataroot.Roots{}, errors.New("overgodb: store has no root directory")
	}
	base := filepath.Dir(s.root)
	info, err := os.Stat(base)
	if err != nil {
		return dataroot.Roots{}, fmt.Errorf("overgodb: data root %q is unreadable: %w", base, err)
	}
	if !info.IsDir() {
		return dataroot.Roots{}, fmt.Errorf("overgodb: data root %q is not a directory", base)
	}
	roots := dataroot.ForBase(base)
	roots.Store, roots.Source = s.root, s.source
	return roots, nil
}

// Locations returns the committed on-disk locations recorded for id, resolving
// managed locations once against the data root this store itself lies in so
// every reader holds local paths by construction (SQA-622).
func (s *Store) Locations(ctx context.Context, id artifact.ID) ([]artifact.Location, error) {
	recorded, err := s.RawLocations(ctx, id)
	if err != nil {
		return nil, err
	}
	roots, err := s.dataRoots()
	if err != nil {
		return nil, err
	}
	return artifact.ResolveLocationsFor(roots, recorded)
}

// RawLocations returns the raw committed location entries recorded for id
// without resolving managed spellings, for store-migration inspection.
func (s *Store) RawLocations(ctx context.Context, id artifact.ID) ([]artifact.Location, error) {
	if err := contextError(ctx); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return nil, err
	}
	return slices.Clone(s.state.locations.of(id)), nil
}

func (s *Store) lineageFor(ctx context.Context, id artifact.ID, parents bool) ([]artifact.Lineage, error) {
	if err := contextError(ctx); err != nil {
		return nil, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return nil, err
	}
	edges := s.state.lineage.childrenOf(id)
	if parents {
		edges = s.state.lineage.parentsOf(id)
	}
	result := make([]artifact.Lineage, 0, len(edges))
	for _, key := range edges {
		result = append(result, artifact.Lineage{Child: key.child, Parent: key.parent, Relation: key.relation})
	}
	sort.Slice(result, func(i, j int) bool {
		left, right := result[i], result[j]
		if left.Relation != right.Relation {
			return left.Relation < right.Relation
		}
		if left.Child != right.Child {
			return left.Child.String() < right.Child.String()
		}
		return left.Parent.String() < right.Parent.String()
	})
	return result, nil
}

// Head returns the current chain head commit and its sequence number.
func (s *Store) Head() (artifact.CommitID, uint64) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.head, s.sequence
}

// Close releases the record log; further calls are no-ops.
//   - Checkpoint maintenance never waits for writer admission, and what it could
//     not write is reported: the journal holds every commit, so nothing is lost,
//     but the next open replays it.
func (s *Store) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	var maintenance error
	switch ready := s.ready(true); {
	case errors.Is(ready, ErrReadOnly), errors.Is(ready, ErrStoreFaulted):
		// A store opened to read, or one faulted, writes no checkpoint as it closes.
	case ready != nil:
		maintenance = ready
	default:
		maintenance = s.closingCheckpoint()
	}
	s.closed = true
	return errors.Join(maintenance, s.log.Close())
}

// closingCheckpoint writes the checkpoint a closing store owes where the journal has outgrown its tail, without
// waiting for writer admission: a store another writer holds is that writer's to checkpoint.
func (s *Store) closingCheckpoint() error {
	lock, err := processlock.Acquire(writerLockPath(s.root), storeFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		return nil
	}
	if err != nil {
		return err
	}
	defer lock.Close()
	if err := s.refreshLocked(); err != nil {
		return err
	}
	if s.sequence-s.anchored > s.tail {
		_, err = s.snapshotLocked()
	}
	return err
}

func (s *Store) ready(write bool) error {
	if s == nil || s.closed || s.log == nil {
		return ErrClosed
	}
	if s.fault != nil {
		return errors.Join(ErrStoreFaulted, s.fault)
	}
	if write && s.readOnly {
		return ErrReadOnly
	}
	return nil
}

// encodeBatch normalizes one batch and returns it with its canonical
// request digest; the encoded bytes exist only to bound and hash the
// request, so they are not returned.
func encodeBatch(batch artifact.Batch) (artifact.Batch, [sha256.Size]byte, error) {
	normalized, err := normalizeBatch(batch)
	if err != nil {
		return artifact.Batch{}, [sha256.Size]byte{}, err
	}
	// Keep the exact request digest of every previously admissible batch.
	// When the request could not fit even though its transaction can, hash
	// the validated content descriptors instead of embedding the blobs a
	// second time. Each ID already binds the complete body. encodeTransaction
	// still enforces the frame limit on what is actually journaled.
	var encoded int
	for _, c := range normalized.Contents {
		encoded += base64.StdEncoding.EncodedLen(len(c.Data))
	}
	var payload []byte
	if encoded < maxFramePayload {
		payload, err = json.Marshal(normalized)
	}
	if encoded >= maxFramePayload || len(payload) > maxFramePayload {
		request := normalized
		request.Contents = slices.Clone(normalized.Contents)
		for i := range request.Contents {
			request.Contents[i].Data = nil
		}
		payload, err = json.Marshal(request)
	}
	if err != nil {
		return artifact.Batch{}, [sha256.Size]byte{}, fmt.Errorf("overgodb: encode batch: %w", err)
	}
	if len(payload) > maxFramePayload {
		return artifact.Batch{}, [sha256.Size]byte{}, fmt.Errorf("%w: batch", errPayloadLimit)
	}
	return normalized, sha256.Sum256(payload), nil
}

// inlineContentLimit is the size below which content rides in its frame
// instead of a blob file of its own. A file costs a whole filesystem
// allocation and a directory entry however few bytes it holds, and the record
// census found 96 % of the store's records under one 4 KiB allocation -- four
// claim schemas alone were 132,000 files holding 83 MB. The frame already
// carries inline content and the journal and its segments already index it,
// so they are the pack file. Larger content stays a blob: only a blob's bytes
// can be released.
const inlineContentLimit = 4096

// encodeTransaction persists a commit envelope -- ordering, identities,
// descriptors and transaction intent -- followed by the bytes of its small
// contents, in descriptor order, as the decoder reads them. Larger content
// is referenced through the blob store, never embedded.
func encodeTransaction(request [sha256.Size]byte, delta artifact.Batch) ([]byte, map[artifact.ID]contentLocator, error) {
	contents := delta.Contents
	delta.Contents = nil
	transaction := persistedTransaction{Request: request, Delta: delta}
	for _, content := range contents {
		if len(content.Data) < inlineContentLimit {
			transaction.Content = append(transaction.Content, content.Descriptor)
		} else {
			transaction.BlobContent = append(transaction.BlobContent, content.Descriptor)
		}
	}
	metadata, err := json.Marshal(transaction)
	if err != nil {
		return nil, nil, fmt.Errorf("overgodb: encode transaction: %w", err)
	}
	payload := binary.LittleEndian.AppendUint32(nil, uint32(len(metadata)))
	payload = append(payload, metadata...)
	locators := make(map[artifact.ID]contentLocator, len(contents))
	for _, content := range contents {
		locator := contentLocator{size: int64(len(content.Data)), blob: len(content.Data) >= inlineContentLimit}
		if !locator.blob {
			locator.offset = int64(len(payload))
			payload = append(payload, content.Data...)
		}
		locators[content.Descriptor.ID] = locator
	}
	if len(payload) > maxFramePayload {
		return nil, nil, fmt.Errorf("%w: transaction", errPayloadLimit)
	}
	return payload, locators, nil
}

func decodeRecord(record logRecord) (artifact.Batch, [sha256.Size]byte, map[artifact.ID]contentLocator, error) {
	if len(record.payload) < binary.Size(uint32(0)) {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, errors.New("overgodb: short transaction metadata")
	}
	metadataSize := int(binary.LittleEndian.Uint32(record.payload))
	metadataOffset := binary.Size(uint32(0))
	if metadataSize > len(record.payload)-metadataOffset {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, errors.New("overgodb: invalid transaction metadata size")
	}
	metadata := record.payload[metadataOffset : metadataOffset+metadataSize]
	var transaction persistedTransaction
	if err := strictjson.DecodeBytes(metadata, &transaction); err != nil {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, fmt.Errorf("overgodb: decode transaction: %w", err)
	}
	normalized, err := normalizeBatch(transaction.Delta)
	if err != nil {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, err
	}
	canonical, err := json.Marshal(persistedTransaction{Request: transaction.Request, Delta: normalized, Content: transaction.Content, BlobContent: transaction.BlobContent})
	if err != nil {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, fmt.Errorf("overgodb: canonicalize transaction: %w", err)
	}
	if !bytes.Equal(canonical, metadata) {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, errors.New("overgodb: non-canonical transaction metadata")
	}
	dataOffset := metadataOffset + metadataSize
	locators := make(map[artifact.ID]contentLocator, len(transaction.Content)+len(transaction.BlobContent))
	for _, descriptor := range transaction.BlobContent {
		if err := descriptor.Validate(); err != nil {
			return artifact.Batch{}, [sha256.Size]byte{}, nil, err
		}
		normalized.Contents = append(normalized.Contents, artifact.Content{Descriptor: descriptor})
		locators[descriptor.ID] = contentLocator{size: int64(descriptor.Size), blob: true}
	}
	for _, descriptor := range transaction.Content {
		end := dataOffset + int(descriptor.Size)
		if end < dataOffset || end > len(record.payload) {
			return artifact.Batch{}, [sha256.Size]byte{}, nil, errors.New("overgodb: invalid transaction content bounds")
		}
		content := artifact.Content{Descriptor: descriptor, Data: record.payload[dataOffset:end]}
		if err := content.Validate(); err != nil {
			return artifact.Batch{}, [sha256.Size]byte{}, nil, err
		}
		normalized.Contents = append(normalized.Contents, content)
		locators[descriptor.ID] = contentLocator{offset: int64(dataOffset), size: int64(descriptor.Size)}
		dataOffset = end
	}
	if dataOffset != len(record.payload) {
		return artifact.Batch{}, [sha256.Size]byte{}, nil, errors.New("overgodb: trailing transaction content")
	}
	bindContentLocators(locators, record.offset, record.segment)
	return normalized, transaction.Request, locators, nil
}

// bindContentLocators places a frame's locators where the frame lies: at its
// payload offset, and for inline bytes in the segment that holds it.
func bindContentLocators(locators map[artifact.ID]contentLocator, payloadOffset int64, segment uint64) {
	for id, locator := range locators {
		locator.offset += payloadOffset
		if !locator.blob {
			locator.segment = segment
		}
		locators[id] = locator
	}
}

func normalizeBatch(batch artifact.Batch) (artifact.Batch, error) {
	result := artifact.Batch{
		Key:          batch.Key,
		ExpectedHead: artifact.ClonePointer(batch.ExpectedHead),
		Artifacts:    slices.Clone(batch.Artifacts),
		Contents:     cloneValues(batch.Contents),
		Manifests:    cloneValues(batch.Manifests),
		Lineage:      slices.Clone(batch.Lineage),
		Causality:    cloneValues(batch.Causality),
		Aliases:      artifact.CloneAliasBindings(batch.Aliases),
		Locations:    slices.Clone(batch.Locations),
		Releases:     slices.Clone(batch.Releases),
		Producer:     batch.Producer,
	}
	for _, content := range result.Contents {
		result.Artifacts = append(result.Artifacts, content.Descriptor)
	}
	for _, manifest := range result.Manifests {
		descriptor, err := manifest.Descriptor()
		if err != nil {
			return artifact.Batch{}, err
		}
		result.Artifacts = append(result.Artifacts, descriptor)
		result.Lineage = append(result.Lineage, manifest.Lineage()...)
	}
	if err := result.Validate(); err != nil {
		return artifact.Batch{}, err
	}
	sort.Slice(result.Artifacts, func(i, j int) bool {
		return result.Artifacts[i].ID.String() < result.Artifacts[j].ID.String()
	})
	artifacts := result.Artifacts[:0]
	var previousArtifact artifact.Descriptor
	haveArtifact := false
	for _, descriptor := range result.Artifacts {
		if haveArtifact && previousArtifact.ID == descriptor.ID {
			if previousArtifact != descriptor {
				return artifact.Batch{}, fmt.Errorf("%w: %s", ErrArtifactConflict, descriptor.ID)
			}
			continue
		}
		artifacts = append(artifacts, descriptor)
		previousArtifact, haveArtifact = descriptor, true
	}
	result.Artifacts = artifacts
	sort.Slice(result.Contents, func(i, j int) bool {
		return result.Contents[i].Descriptor.ID.String() < result.Contents[j].Descriptor.ID.String()
	})
	if duplicate, found := adjacentDuplicate(result.Contents, func(left, right artifact.Content) bool {
		return left.Descriptor.ID == right.Descriptor.ID
	}); found {
		return artifact.Batch{}, fmt.Errorf("overgodb: duplicate content %s", duplicate.Descriptor.ID)
	}
	sort.Slice(result.Manifests, func(i, j int) bool {
		return result.Manifests[i].ID.String() < result.Manifests[j].ID.String()
	})
	if duplicate, found := adjacentDuplicate(result.Manifests, func(left, right artifact.Manifest) bool {
		return left.ID == right.ID
	}); found {
		return artifact.Batch{}, fmt.Errorf("overgodb: duplicate manifest %s", duplicate.ID)
	}
	sort.Slice(result.Aliases, func(i, j int) bool {
		return result.Aliases[i].Name < result.Aliases[j].Name
	})
	if duplicate, found := adjacentDuplicate(result.Aliases, func(left, right artifact.AliasBinding) bool {
		return left.Name == right.Name
	}); found {
		return artifact.Batch{}, fmt.Errorf("overgodb: duplicate alias %q", duplicate.Name)
	}
	sort.Slice(result.Lineage, func(i, j int) bool {
		left, right := result.Lineage[i], result.Lineage[j]
		if left.Child != right.Child {
			return left.Child.String() < right.Child.String()
		}
		if left.Parent != right.Parent {
			return left.Parent.String() < right.Parent.String()
		}
		return left.Relation < right.Relation
	})
	lineage := result.Lineage[:0]
	var previousEdge artifact.Lineage
	haveEdge := false
	for _, edge := range result.Lineage {
		if haveEdge && previousEdge == edge {
			continue
		}
		lineage = append(lineage, edge)
		previousEdge, haveEdge = edge, true
	}
	result.Lineage = lineage
	sort.Slice(result.Causality, func(i, j int) bool {
		return artifact.CompareID(result.Causality[i].Execution, result.Causality[j].Execution) < 0
	})
	causality := result.Causality[:0]
	for _, link := range result.Causality {
		if len(causality) != 0 && causality[len(causality)-1].Execution == link.Execution {
			if !causality[len(causality)-1].Equal(link) {
				return artifact.Batch{}, fmt.Errorf("overgodb: conflicting causal execution %s", link.Execution)
			}
			continue
		}
		causality = append(causality, link)
	}
	result.Causality = causality
	sort.Slice(result.Locations, func(i, j int) bool {
		left, right := result.Locations[i], result.Locations[j]
		if left.Artifact != right.Artifact {
			return left.Artifact.String() < right.Artifact.String()
		}
		if left.Kind != right.Kind {
			return left.Kind < right.Kind
		}
		return left.Value < right.Value
	})
	if duplicate, found := adjacentDuplicate(result.Locations, func(left, right artifact.LocationEvent) bool {
		if left.Artifact == right.Artifact && left.Kind == right.Kind && left.Value == right.Value {
			return true
		}
		return false
	}); found {
		return artifact.Batch{}, fmt.Errorf("overgodb: duplicate location mutation %q", duplicate.Value)
	}
	slices.SortFunc(result.Releases, artifact.CompareID)
	if duplicate, found := adjacentDuplicate(result.Releases, func(left, right artifact.ID) bool {
		return left == right
	}); found {
		return artifact.Batch{}, fmt.Errorf("overgodb: duplicate release %s", duplicate)
	}
	return result, nil
}

func adjacentDuplicate[T any](values []T, equal func(T, T) bool) (T, bool) {
	var previous T
	havePrevious := false
	for _, value := range values {
		if havePrevious && equal(previous, value) {
			return value, true
		}
		previous, havePrevious = value, true
	}
	var zero T
	return zero, false
}

func cloneValues[T interface{ Clone() T }](values []T) []T {
	if values == nil {
		return nil
	}
	result := make([]T, len(values))
	for index := range result {
		result[index] = values[index].Clone()
	}
	return result
}

func contextError(ctx context.Context) error {
	if ctx == nil {
		return errors.New("overgodb: nil context")
	}
	return context.Cause(ctx)
}

var _ artifact.Repository = (*Store)(nil)
