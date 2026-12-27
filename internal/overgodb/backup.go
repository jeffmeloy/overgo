package overgodb

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/fsatomic"
	"overgo/internal/jsonfile"
	"overgo/internal/pathidentity"
	"overgo/internal/processlock"
)

// BackupReport binds publication to its captured identity and physical IO.
// Counters cover store files; seal IO and metadata replay are excluded.
type BackupReport struct {
	Head                                             artifact.CommitID
	Sequence                                         uint64
	Extent                                           int64
	BytesRead, BytesCopied, BytesReused, BytesSynced int64
	FilesRead, FilesCopied, FilesReused, FilesSynced int64
	Elapsed                                          time.Duration
}

// Backup resumes an unpublished copy, verifies bytes, then publishes its head.
// Published destinations are immutable; callers must retire them before reuse.
func (s *Store) Backup(ctx context.Context, destinationRoot string) (*BackupReport, error) {
	report := &BackupReport{}
	started := time.Now()
	defer func() { report.Elapsed = time.Since(started) }()
	if destinationRoot == "" {
		return report, errors.New("overgodb: empty backup destination")
	}
	sourceRoot, err := filepath.Abs(s.root)
	if err != nil {
		return report, err
	}
	destinationRoot, err = filepath.Abs(destinationRoot)
	if err != nil {
		return report, err
	}
	if err := os.MkdirAll(filepath.Dir(destinationRoot), storeDirectoryMode); err != nil {
		return report, err
	}
	sourceRoot, err = filepath.EvalSymlinks(sourceRoot)
	if err != nil {
		return report, err
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(destinationRoot))
	if err != nil {
		return report, err
	}
	destinationRoot = filepath.Join(parent, filepath.Base(destinationRoot))
	for _, candidate := range []string{destinationRoot, destinationRoot + ".partial"} {
		if pathidentity.Within(sourceRoot, candidate) || pathidentity.Within(candidate, sourceRoot) {
			return report, errors.New("overgodb: backup source and destination overlap")
		}
	}
	destinationLock, err := processlock.AcquireContext(ctx, destinationRoot+".lock", storeFileMode)
	if err != nil {
		return report, err
	}
	defer destinationLock.Close()
	if _, err := os.Lstat(destinationRoot); err == nil {
		return report, fmt.Errorf("overgodb: backup destination %q already exists", destinationRoot)
	} else if !os.IsNotExist(err) {
		return report, err
	}
	// Pin mutable journal and checkpoint paths through capture.
	lock, err := processlock.AcquireContext(ctx, writerLockPath(s.root), storeFileMode)
	if err != nil {
		return report, err
	}
	defer lock.Close()
	s.mu.Lock()
	if err := s.ready(false); err != nil {
		s.mu.Unlock()
		return report, err
	}
	if err := s.refreshLocked(); err != nil {
		s.mu.Unlock()
		return report, err
	}
	report.Head, report.Sequence, report.Extent = s.head, s.sequence, s.replayEnd
	requiredBlobs := make([]artifact.ID, 0, len(s.state.contents.locators))
	for id, locator := range s.state.contents.locators {
		if locator.blob && locator.released == 0 {
			requiredBlobs = append(requiredBlobs, id)
		}
	}
	s.mu.Unlock()
	if !report.Head.Valid() {
		return report, errors.New("overgodb: refusing to back up a store with no commits")
	}
	pins, err := pinBlobs(newBlobStore(sourceRoot), requiredBlobs)
	defer pins.close()
	if err != nil {
		return report, err
	}
	partial := destinationRoot + ".partial"
	if err := backupDirectory(partial); err != nil {
		return report, err
	}
	sealPath := filepath.Join(partial, backupSealFilename)
	var seal BackupSeal
	durable := jsonfile.DecodeStrict(sealPath, &seal) == nil && seal.Source == sourceRoot && seal.Head.Valid() && seal.Sequence != 0 && seal.Extent > 0
	// Invalidate durability before changing any file. A crash requires resync.
	if err := fsatomic.Remove(sealPath); err != nil {
		return report, err
	}
	if err := report.copyTree(ctx, filepath.Join(sourceRoot, segmentDirectory), filepath.Join(partial, segmentDirectory), durable); err != nil {
		return report, err
	}
	if err := report.copyFile(ctx, filepath.Join(sourceRoot, storeFilename), filepath.Join(partial, storeFilename), report.Extent, "", durable); err != nil {
		return report, err
	}
	if err := report.copyTree(ctx, filepath.Join(sourceRoot, checkpointDirectory), filepath.Join(partial, checkpointDirectory), durable); err != nil {
		return report, err
	}
	// The pins keep every required blob readable without the writer: a
	// Release or PackSmallBlobs that unlinks a loose file or replaces the
	// pack after the capture leaves the pinned bytes to this copy.
	if err := lock.Close(); err != nil {
		return report, err
	}
	destinationBlobs := newBlobStore(partial)
	if err := backupDirectory(destinationBlobs.root); err != nil {
		return report, err
	}
	retainedBlobs := make(map[string]bool, len(pins.loose))
	for index := range pins.loose {
		pin := &pins.loose[index]
		destinationPath, err := destinationBlobs.path(pin.id)
		if err != nil {
			return report, err
		}
		retainedBlobs[destinationPath] = true
		if err := backupDirectory(filepath.Dir(filepath.Dir(destinationPath))); err != nil {
			return report, err
		}
		info, err := pin.file.Stat()
		if err != nil {
			return report, fmt.Errorf("overgodb: backup blob %s: %w", pin.id, err)
		}
		if err := report.copyOpen(ctx, pin.file, destinationPath, info.Size(), pin.id.DigestHex(), durable); err != nil {
			return report, err
		}
		// Each pin is let go once copied, so the copy holds fewer files as it goes.
		err = pin.file.Close()
		pin.file = nil
		if err != nil {
			return report, err
		}
	}
	// Blobs the source held only in its pack travel with the pack pinned at
	// the capture, and each is held to its identity in the copy.
	if len(pins.packed) != 0 {
		destinationPack := filepath.Join(destinationBlobs.root, blobPackFilename)
		retainedBlobs[destinationPack] = true
		info, err := pins.pack.Stat()
		if err != nil {
			return report, fmt.Errorf("overgodb: backup blob pack: %w", err)
		}
		if err := report.copyOpen(ctx, pins.pack, destinationPack, info.Size(), "", durable); err != nil {
			return report, err
		}
		for _, id := range pins.packed {
			if err := destinationBlobs.verify(ctx, id); err != nil {
				return report, err
			}
		}
	}
	// The seal covers only verified files. Retire scratch/orphan copies so a
	// later head cannot mistake an unverified extra for previously synced data.
	if err := filepath.WalkDir(destinationBlobs.root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if entry.IsDir() || retainedBlobs[path] {
			return nil
		}
		return fsatomic.Remove(path)
	}); err != nil {
		return report, err
	}
	if err := ctx.Err(); err != nil {
		return report, err
	}
	copyHead, copySequence, err := replayedHead(partial)
	if err != nil {
		return report, fmt.Errorf("overgodb: backup verification: %w", err)
	}
	if copyHead != report.Head || copySequence != report.Sequence {
		return report, fmt.Errorf("overgodb: backup replay head %s@%d does not match captured %s@%d", copyHead, copySequence, report.Head, report.Sequence)
	}
	if err := ctx.Err(); err != nil {
		return report, err
	}
	if err := jsonfile.Write(sealPath, BackupSeal{Source: sourceRoot, Head: report.Head, Sequence: report.Sequence, Extent: report.Extent}, storeFileMode); err != nil {
		return report, err
	}
	if err := ctx.Err(); err != nil {
		return report, err
	}
	return report, fsatomic.Replace(partial, destinationRoot)
}

// backupPins holds open the file of every blob a backup's captured head
// requires, taken while the writer lock excludes Release and PackSmallBlobs.
// An unlinked file stays readable through a handle open on it, so what a
// release or repack does after the capture cannot reach the copy.
type backupPins struct {
	loose []pinnedBlob
	// pack is the pack file of the capture when a required blob lies only
	// there; packed names those blobs.
	pack   *os.File
	packed []artifact.ID
}

type pinnedBlob struct {
	id   artifact.ID
	file *os.File
}

// pinBlobs opens each required blob's loose file, or the pack that holds it
// when it has none. A required blob in neither is refused here, at the
// capture, rather than found missing part way through the copy.
func pinBlobs(blobs blobStore, required []artifact.ID) (backupPins, error) {
	pins := backupPins{loose: make([]pinnedBlob, 0, len(required))}
	var index []byte
	for _, id := range required {
		path, err := blobs.path(id)
		if err != nil {
			return pins, err
		}
		file, err := os.Open(path)
		if err == nil {
			pins.loose = append(pins.loose, pinnedBlob{id: id, file: file})
			continue
		}
		if !errors.Is(err, os.ErrNotExist) {
			return pins, fmt.Errorf("overgodb: backup blob %s: %w", id, err)
		}
		if pins.pack == nil {
			pins.pack, index, err = blobs.pack.open(blobs.root)
			if err != nil {
				return pins, fmt.Errorf("overgodb: backup blob pack: %w", err)
			}
		}
		_, _, found, err := packEntry(index, id)
		if err != nil {
			return pins, fmt.Errorf("overgodb: backup blob %s: %w", id, err)
		}
		if !found {
			return pins, fmt.Errorf("overgodb: backup blob %s is neither loose nor packed", id)
		}
		pins.packed = append(pins.packed, id)
	}
	return pins, nil
}

// close lets go of every pin not yet released by its copy.
func (pins backupPins) close() {
	for _, pin := range pins.loose {
		if pin.file != nil {
			_ = pin.file.Close()
		}
	}
	if pins.pack != nil {
		_ = pins.pack.Close()
	}
}

// backupDirectory refuses links before traversing reusable scratch space.
func backupDirectory(path string) error {
	info, err := os.Lstat(path)
	if os.IsNotExist(err) {
		parent := filepath.Dir(path)
		if parent != path {
			if err := backupDirectory(parent); err != nil {
				return err
			}
		}
		if err := os.Mkdir(path, storeDirectoryMode); err != nil {
			return err
		}
		return fsatomic.SyncDirectory(parent)
	}
	if err != nil {
		return err
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return fmt.Errorf("overgodb: backup directory %q is not a real directory", path)
	}
	return nil
}

func (report *BackupReport) copyTree(ctx context.Context, source, destination string, durable bool) error {
	entries, err := os.ReadDir(source)
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	if err := backupDirectory(destination); err != nil {
		return err
	}
	retained := make(map[string]bool, len(entries))
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		retained[entry.Name()] = true
		sourcePath, destinationPath := filepath.Join(source, entry.Name()), filepath.Join(destination, entry.Name())
		if entry.IsDir() {
			if err := report.copyTree(ctx, sourcePath, destinationPath, durable); err != nil {
				return err
			}
			continue
		}
		info, err := entry.Info()
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() {
			return fmt.Errorf("overgodb: backup source %q is not a regular file", sourcePath)
		}
		if err := report.copyFile(ctx, sourcePath, destinationPath, info.Size(), "", durable); err != nil {
			return err
		}
	}
	previous, err := os.ReadDir(destination)
	if err != nil {
		return err
	}
	for _, entry := range previous {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !retained[entry.Name()] {
			if err := os.RemoveAll(filepath.Join(destination, entry.Name())); err != nil {
				return err
			}
		}
	}
	return fsatomic.SyncDirectory(destination)
}

// copyFile copies the file at source; copyOpen holds the copy's rules.
func (report *BackupReport) copyFile(ctx context.Context, source, destination string, extent int64, expected string, durable bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	return report.copyOpen(ctx, input, destination, extent, expected, durable)
}

// copyOpen copies the first extent bytes of the open source to destination,
// reusing a destination file that already holds them. It reads source by
// offset, so a pinned file serves however it was read before.
func (report *BackupReport) copyOpen(ctx context.Context, source *os.File, destination string, extent int64, expected string, durable bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := backupDirectory(filepath.Dir(destination)); err != nil {
		return err
	}
	if info, err := os.Lstat(destination); err == nil {
		if !info.Mode().IsRegular() {
			return fmt.Errorf("overgodb: backup candidate %q is not a regular file", destination)
		}
		sourceInfo, err := source.Stat()
		if err != nil {
			return err
		}
		if info.Size() == extent && !os.SameFile(info, sourceInfo) {
			candidate, err := report.hashDestination(ctx, destination, extent)
			if err != nil {
				return err
			}
			identity := expected
			if identity == "" {
				identity, err = report.hash(ctx, io.NewSectionReader(source, 0, extent), extent)
				if err != nil {
					return err
				}
			}
			if candidate == identity {
				// Unsealed attempts may have stopped before syncing.
				if !durable {
					if err := fsatomic.SyncFile(destination); err != nil {
						return err
					}
					report.FilesSynced++
					report.BytesSynced += extent
				}
				report.FilesReused++
				report.BytesReused += extent
				return nil
			}
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	output, err := os.CreateTemp(filepath.Dir(destination), ".backup-*")
	if err != nil {
		return err
	}
	defer func() { _ = output.Close(); _ = os.Remove(output.Name()) }()
	hash := sha256.New()
	n, err := io.CopyN(io.MultiWriter(output, hash), &backupReader{ctx: ctx, source: io.NewSectionReader(source, 0, extent)}, extent)
	report.FilesRead++
	report.BytesRead += n
	report.FilesCopied++
	report.BytesCopied += n
	if err != nil {
		return err
	}
	if expected != "" && hex.EncodeToString(hash.Sum(nil)) != expected {
		return fmt.Errorf("overgodb: backup source %q bytes do not hash to their identity", source.Name())
	}
	if err := output.Sync(); err != nil {
		return err
	}
	report.FilesSynced++
	report.BytesSynced += extent
	if err := output.Close(); err != nil {
		return err
	}
	return fsatomic.Replace(output.Name(), destination)
}

func (report *BackupReport) hashDestination(ctx context.Context, path string, extent int64) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	return report.hash(ctx, file, extent)
}

func (report *BackupReport) hash(ctx context.Context, source io.Reader, extent int64) (string, error) {
	hash := sha256.New()
	n, err := io.CopyN(hash, &backupReader{ctx: ctx, source: source}, extent)
	report.FilesRead++
	report.BytesRead += n
	return hex.EncodeToString(hash.Sum(nil)), err
}

type backupReader struct {
	ctx    context.Context
	source io.Reader
}

// Read checks cancellation between source reads: a backup's copies and every
// blob verification read through it.
func (reader *backupReader) Read(buffer []byte) (int, error) {
	if err := reader.ctx.Err(); err != nil {
		return 0, err
	}
	return reader.source.Read(buffer)
}

func replayedHead(root string) (artifact.CommitID, uint64, error) {
	store, err := OpenReadOnly(root)
	if err != nil {
		return artifact.CommitID{}, 0, err
	}
	head, sequence := store.Head()
	return head, sequence, store.Close()
}

const backupSealFilename = "backup-seal.json"

// BackupSeal names the captured head of one published backup. A seal
// attests completed file syncs, never substitutes for byte verification.
type BackupSeal struct {
	Modified time.Time         `json:"-"` // seal file time, independent of changes to the directory
	Source   string            `json:"source"`
	Head     artifact.CommitID `json:"head"`
	Sequence uint64            `json:"sequence"`
	Extent   int64             `json:"extent"`
}

// ReadBackupSeal reads the seal a published backup carries.
func ReadBackupSeal(backupRoot string) (BackupSeal, error) {
	var seal BackupSeal
	path := filepath.Join(backupRoot, backupSealFilename)
	info, err := os.Lstat(path)
	if err != nil {
		return seal, err
	}
	if !info.Mode().IsRegular() {
		return seal, fmt.Errorf("overgodb: invalid seal file %s", path)
	}
	if err := jsonfile.DecodeStrict(path, &seal); err != nil {
		return BackupSeal{}, err
	}
	seal.Modified = info.ModTime()
	if seal.Source == "" || !seal.Head.Valid() || seal.Sequence == 0 || seal.Extent <= 0 {
		return BackupSeal{}, fmt.Errorf("overgodb: backup %s carries an incomplete seal", backupRoot)
	}
	return seal, nil
}

// Restore replays the authoritative journal from the sealed copy, ignoring
// any cached projections. Copy the blobs independently even on one volume
// so a restored store cannot damage its own recovery copy.
func (seal BackupSeal) Restore(ctx context.Context, backup, candidate string) (int, error) {
	root, err := pathidentity.Canonical(backup)
	if err != nil {
		return 0, err
	}
	if strings.HasSuffix(root, ".partial") {
		return 0, fmt.Errorf("overgodb: unpublished backup %s", root)
	}
	if inside, err := pathidentity.Contains(root, candidate); err != nil {
		return 0, err
	} else if inside {
		return 0, errors.New("overgodb: restore destination overlaps backup")
	}
	journal := filepath.Join(root, storeFilename)
	info, err := os.Lstat(journal)
	if err != nil {
		return 0, err
	}
	if !info.Mode().IsRegular() || info.Size() != seal.Extent {
		return 0, fmt.Errorf("overgodb: journal differs from sealed extent %d", seal.Extent)
	}
	checked := 0
	_, err = fsatomic.PublishDirectory(filepath.Dir(candidate), filepath.Base(candidate), storeDirectoryMode, func(stage string) error {
		var copy BackupReport
		if err := copy.copyFile(ctx, journal, filepath.Join(stage, storeFilename), seal.Extent, "", false); err != nil {
			return err
		}
		for _, dir := range []string{segmentDirectory, blobDirectory} {
			from := filepath.Join(root, dir)
			info, err := os.Lstat(from)
			if err != nil {
				return err
			}
			if !info.IsDir() {
				return fmt.Errorf("overgodb: invalid backup directory %s", from)
			}
			if err := copy.copyTree(ctx, from, filepath.Join(stage, dir), false); err != nil {
				return err
			}
		}
		store, err := OpenReadOnly(stage)
		if err != nil {
			return err
		}
		head, seq := store.Head()
		if head != seal.Head || seq != seal.Sequence || store.TornTail() != 0 {
			return errors.Join(fmt.Errorf("overgodb: restored journal %s@%d disagrees with seal %s@%d", head, seq, seal.Head, seal.Sequence), store.Close())
		}
		checked, err = store.VerifyBlobs(ctx)
		return errors.Join(err, store.Close())
	})
	return checked, err
}
