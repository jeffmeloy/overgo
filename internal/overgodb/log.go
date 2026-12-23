package overgodb

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/corepool"
)

const (
	segmentDirectory   = "segments"
	segmentExtension   = ".segment"
	storeFilename      = "overgodb.log"
	lockFilename       = "overgodb.lock"
	storeHeaderBytes   = 16
	frameHeaderBytes   = 84
	storeVersion       = uint16(1)
	frameVersion       = uint16(4)
	frameKindBatch     = uint16(1)
	maxFramePayload    = artifact.MaxContentBytes
	storeFileMode      = 0o644
	storeDirectoryMode = 0o755
	activeSegment      = uint64(0)
	segmentNameRadix   = 10
	segmentNameBitSize = 64

	storeMagicOffset    = 0
	storeVersionOffset  = 8
	storeFlagsOffset    = 10
	storeChecksumOffset = 12

	frameMagicOffset       = 0
	frameVersionOffset     = 4
	frameKindOffset        = 6
	frameSequenceOffset    = 8
	framePreviousOffset    = 16
	frameIDOffset          = 48
	framePayloadSizeOffset = 80

	commitVersionOffset  = 0
	commitKindOffset     = 2
	commitSequenceOffset = 4
	commitPrefixBytes    = 12
)

var (
	storeMagic = [8]byte{'L', '2', 'G', 'R', 'D', 'B', '0', '1'}
	frameMagic = uint32(0x31424452)
	crcTable   = crc32.MakeTable(crc32.Castagnoli)
)

type logRecord struct {
	version  uint16
	sequence uint64
	previous artifact.CommitID
	id       artifact.CommitID
	segment  uint64
	offset   int64
	payload  []byte
	// decoded is what payload decodes to, which a replay decodes before it applies the frame (replayFrames).
	decoded decodedPayload
}

type recordLog struct {
	file         *os.File
	segment      uint64
	readOnly     bool
	sealed       []string
	pendingReset bool
}

type replayResult struct {
	head      artifact.CommitID
	sequence  uint64
	validEnd  int64
	recovered bool
	// tornBytes is what a recovered replay found past its last whole frame, which a writer cuts.
	tornBytes int64
}

type replayAnchor struct {
	sequence uint64
	head     artifact.CommitID
	offset   int64
	digest   [sha256.Size]byte
}

// segmentPath is where the journal segment sealed at sequence lies.
func segmentPath(root string, sequence uint64) string {
	return filepath.Join(root, segmentDirectory, fmt.Sprintf("%020d%s", sequence, segmentExtension))
}

func sealedSegmentPaths(root string) ([]string, error) {
	paths, err := filepath.Glob(filepath.Join(root, segmentDirectory, "*"+segmentExtension))
	if err != nil {
		return nil, fmt.Errorf("overgodb: list segments: %w", err)
	}
	slices.Sort(paths)
	return paths, nil
}

// replaySealedSegments replays every immutable segment in order,
// threading the commit chain across files. A torn or corrupt sealed
// segment refuses: only the active segment may recover a tail.
func replaySealedSegments(paths []string, apply func(logRecord) error) (replayResult, error) {
	chain := replayResult{}
	for _, path := range paths {
		base := strings.TrimSuffix(filepath.Base(path), segmentExtension)
		segmentEnd, parseErr := strconv.ParseUint(base, segmentNameRadix, segmentNameBitSize)
		if parseErr != nil || segmentEnd == 0 {
			return replayResult{}, errors.Join(parseErr, fmt.Errorf("overgodb: invalid sealed segment name %s", filepath.Base(path)))
		}
		file, err := os.Open(path)
		if err != nil {
			return replayResult{}, fmt.Errorf("overgodb: open sealed segment: %w", err)
		}
		segment := &recordLog{file: file, segment: segmentEnd, readOnly: true}
		result, err := segment.replaySealed(chain, apply)
		// The file was only read.
		_ = file.Close()
		if err != nil {
			return replayResult{}, fmt.Errorf("overgodb: sealed segment %s: %w", filepath.Base(path), err)
		}
		if result.recovered {
			return replayResult{}, fmt.Errorf("overgodb: sealed segment %s is torn", filepath.Base(path))
		}
		chain = result
	}
	return chain, nil
}

// anchorBehindSeal reports an anchor older than the newest sealed segment. An
// anchor addresses the active segment, and a seal empties that file, so such an
// anchor verifies against an empty log: every generation written at a seal holds
// the same offset and the digest of no bytes. Stopping there would drop the
// sealed records after it and give the next commit a number already used.
func anchorBehindSeal(anchor replayAnchor, paths []string) (bool, error) {
	if anchor.sequence == 0 || len(paths) == 0 {
		return false, nil
	}
	base := strings.TrimSuffix(filepath.Base(paths[len(paths)-1]), segmentExtension)
	newest, err := strconv.ParseUint(base, segmentNameRadix, segmentNameBitSize)
	if err != nil {
		return false, fmt.Errorf("overgodb: invalid sealed segment name %s", filepath.Base(paths[len(paths)-1]))
	}
	return anchor.sequence < newest, nil
}

// replaySealed replays one immutable segment file, continuing the
// cross-segment commit chain the caller threads.
func (l *recordLog) replaySealed(chain replayResult, apply func(logRecord) error) (replayResult, error) {
	if _, err := l.file.Seek(0, io.SeekStart); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: seek sealed segment: %w", err)
	}
	header := make([]byte, storeHeaderBytes)
	if _, err := io.ReadFull(l.file, header); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: read sealed header: %w", err)
	}
	if err := validateStoreHeader(header); err != nil {
		return replayResult{}, err
	}
	result := replayResult{head: chain.head, sequence: chain.sequence, validEnd: storeHeaderBytes}
	return l.replayFrames(result, replayAnchor{}, apply)
}

func openRecordLog(
	root string,
	readOnly bool,
	anchor replayAnchor,
	apply func(logRecord) error,
) (*recordLog, replayResult, error) {
	path := filepath.Join(root, storeFilename)
	paths, err := sealedSegmentPaths(root)
	if err != nil {
		return nil, replayResult{}, err
	}
	chain := replayResult{}
	if behind, err := anchorBehindSeal(anchor, paths); err != nil {
		return nil, replayResult{}, err
	} else if behind {
		return nil, replayResult{}, ErrSnapshotAnchor
	}
	if anchor.sequence == 0 {
		sealed, err := replaySealedSegments(paths, apply)
		if err != nil {
			return nil, replayResult{}, err
		}
		chain = sealed
	}
	if readOnly {
		file, err := os.Open(path)
		if err != nil {
			return nil, replayResult{}, fmt.Errorf("overgodb: open read-only log: %w", err)
		}
		log := &recordLog{file: file, readOnly: true, sealed: paths}
		result, err := log.replayActive(chain, anchor, apply)
		if err != nil {
			return nil, replayResult{}, errors.Join(err, file.Close())
		}
		return log, result, nil
	}
	if err := os.MkdirAll(root, storeDirectoryMode); err != nil {
		return nil, replayResult{}, fmt.Errorf("overgodb: create root: %w", err)
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, storeFileMode)
	if err != nil {
		return nil, replayResult{}, fmt.Errorf("overgodb: open log: %w", err)
	}
	log := &recordLog{file: file, sealed: paths}
	if err := log.ensureHeader(); err != nil {
		return nil, replayResult{}, errors.Join(err, log.Close())
	}
	result, err := log.replayActive(chain, anchor, apply)
	if err != nil {
		return nil, replayResult{}, errors.Join(err, log.Close())
	}
	if result.recovered {
		info, err := file.Stat()
		if err != nil {
			return nil, replayResult{}, errors.Join(fmt.Errorf("overgodb: stat torn tail: %w", err), log.Close())
		}
		result.tornBytes = info.Size() - result.validEnd
		if err := file.Truncate(result.validEnd); err != nil {
			return nil, replayResult{}, errors.Join(fmt.Errorf("overgodb: truncate torn tail: %w", err), log.Close())
		}
		if err := file.Sync(); err != nil {
			return nil, replayResult{}, errors.Join(fmt.Errorf("overgodb: sync recovered log: %w", err), log.Close())
		}
	}
	if _, err := file.Seek(0, io.SeekEnd); err != nil {
		return nil, replayResult{}, errors.Join(fmt.Errorf("overgodb: seek log end: %w", err), log.Close())
	}
	return log, result, nil
}

func (l *recordLog) ensureHeader() error {
	info, err := l.file.Stat()
	if err != nil {
		return fmt.Errorf("overgodb: stat log: %w", err)
	}
	// A journal with no whole header and no sealed segment before it has never begun: its first write did not reach
	// the disk, as a full disk leaves it, or reached it as zeros, so nothing in it was acknowledged, since an
	// acknowledged frame was flushed, and a writer starts it again.
	if info.Size() != 0 {
		present := make([]byte, min(info.Size(), storeHeaderBytes))
		if _, err := l.file.ReadAt(present, 0); err != nil {
			return fmt.Errorf("overgodb: read log header: %w", err)
		}
		var unbegun error
		if len(l.sealed) == 0 {
			unbegun = validateStoreHeader(present)
		}
		if unbegun == nil {
			return nil
		}
		// A header that does not validate (unbegun) is a first write that never reached the disk where it is zeros; a
		// whole one that is not is replay's to refuse.
		if unwritten, err := l.zeroFrom(0); info.Size() >= storeHeaderBytes && (err != nil || !unwritten) {
			return err
		}
		if err := l.file.Truncate(0); err != nil {
			return fmt.Errorf("overgodb: start an unbegun log (%v): %w", unbegun, err)
		}
		if _, err := l.file.Seek(0, io.SeekStart); err != nil {
			return fmt.Errorf("overgodb: start an unbegun log: %w", err)
		}
	}
	header := encodeStoreHeader()
	if err := writeAll(l.file, header); err != nil {
		return fmt.Errorf("overgodb: write header: %w", err)
	}
	if err := l.file.Sync(); err != nil {
		return fmt.Errorf("overgodb: sync header: %w", err)
	}
	return nil
}

func encodeStoreHeader() []byte {
	header := make([]byte, storeHeaderBytes)
	copy(header[storeMagicOffset:storeVersionOffset], storeMagic[:])
	binary.LittleEndian.PutUint16(header[storeVersionOffset:storeFlagsOffset], storeVersion)
	binary.LittleEndian.PutUint16(header[storeFlagsOffset:storeChecksumOffset], 0)
	binary.LittleEndian.PutUint32(header[storeChecksumOffset:storeHeaderBytes], crc32.Checksum(header[:storeChecksumOffset], crcTable))
	return header
}

func validateStoreHeader(header []byte) error {
	if len(header) != storeHeaderBytes || string(header[storeMagicOffset:storeVersionOffset]) != string(storeMagic[:]) {
		return errors.New("overgodb: invalid log magic")
	}
	if binary.LittleEndian.Uint16(header[storeVersionOffset:storeFlagsOffset]) != storeVersion {
		return errors.New("overgodb: unsupported log version")
	}
	if binary.LittleEndian.Uint16(header[storeFlagsOffset:storeChecksumOffset]) != 0 {
		return errors.New("overgodb: unsupported log flags")
	}
	if binary.LittleEndian.Uint32(header[storeChecksumOffset:storeHeaderBytes]) != crc32.Checksum(header[:storeChecksumOffset], crcTable) {
		return errors.New("overgodb: invalid log header checksum")
	}
	return nil
}

// replayActive replays the active segment, continuing the sealed
// chain when the whole journal is replayed and honoring a snapshot or
// checkpoint anchor -- which always addresses the active segment --
// otherwise.
func (l *recordLog) replayActive(chain replayResult, anchor replayAnchor, apply func(logRecord) error) (replayResult, error) {
	pending, err := l.pendingRotation()
	if err != nil {
		return replayResult{}, err
	}
	if pending {
		if anchor.sequence != 0 {
			return replayResult{}, ErrSnapshotAnchor
		}
		return l.finishRotation(chain)
	}
	if anchor.sequence != 0 {
		return l.replay(anchor, apply)
	}
	if _, err := l.file.Seek(0, io.SeekStart); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: seek log start: %w", err)
	}
	header := make([]byte, storeHeaderBytes)
	if _, err := io.ReadFull(l.file, header); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: read log header: %w", err)
	}
	if err := validateStoreHeader(header); err != nil {
		return replayResult{}, err
	}
	result := replayResult{head: chain.head, sequence: chain.sequence, validEnd: storeHeaderBytes}
	return l.replayFrames(result, replayAnchor{}, apply)
}

func (l *recordLog) pendingRotation() (bool, error) {
	if len(l.sealed) == 0 {
		return false, nil
	}
	var header [frameHeaderBytes]byte
	if _, err := l.file.ReadAt(header[:], storeHeaderBytes); errors.Is(err, io.EOF) {
		return false, nil
	} else if err != nil {
		return false, err
	}
	_, record, err := decodeFrameHeader(header[:])
	if err != nil {
		// A first frame that is zeros to the end never reached the disk; the replay ends the journal before it.
		if unwritten, zeroErr := l.zeroFrom(storeHeaderBytes); zeroErr != nil || !unwritten {
			return false, errors.Join(err, zeroErr)
		}
		return false, nil
	}
	last := strings.TrimSuffix(filepath.Base(l.sealed[len(l.sealed)-1]), segmentExtension)
	sequence, err := strconv.ParseUint(last, segmentNameRadix, segmentNameBitSize)
	if err != nil {
		return false, err
	}
	return record.sequence <= sequence, nil
}

// finishRotation accepts only an exact duplicate of the validated final sealed
// segment. Readers leave bytes untouched; a writer completes the durable reset.
func (l *recordLog) finishRotation(chain replayResult) (replayResult, error) {
	sealed, err := os.Open(l.sealed[len(l.sealed)-1])
	if err != nil {
		return replayResult{}, err
	}
	defer sealed.Close()
	activeInfo, err := l.file.Stat()
	if err != nil {
		return replayResult{}, err
	}
	sealedInfo, err := sealed.Stat()
	if err != nil {
		return replayResult{}, err
	}
	if activeInfo.Size() != sealedInfo.Size() {
		return replayResult{}, errors.New("overgodb: interrupted rotation extent differs from sealed segment")
	}
	activeHash, sealedHash := sha256.New(), sha256.New()
	if _, err := io.Copy(activeHash, io.NewSectionReader(l.file, storeMagicOffset, activeInfo.Size())); err != nil {
		return replayResult{}, err
	}
	if _, err := io.Copy(sealedHash, sealed); err != nil {
		return replayResult{}, err
	}
	if !bytes.Equal(activeHash.Sum(nil), sealedHash.Sum(nil)) {
		return replayResult{}, errors.New("overgodb: interrupted rotation bytes differ from sealed segment")
	}
	end := activeInfo.Size()
	l.pendingReset = l.readOnly
	if !l.readOnly {
		if err := l.file.Truncate(storeHeaderBytes); err != nil {
			return replayResult{}, err
		}
		if err := l.file.Sync(); err != nil {
			return replayResult{}, err
		}
		end = storeHeaderBytes
	}
	return replayResult{head: chain.head, sequence: chain.sequence, validEnd: end}, nil
}

func (l *recordLog) replay(anchor replayAnchor, apply func(logRecord) error) (replayResult, error) {
	if anchor.sequence == 0 && anchor.head.Valid() || anchor.sequence != 0 && !anchor.head.Valid() {
		return replayResult{}, ErrSnapshotAnchor
	}
	if _, err := l.file.Seek(0, io.SeekStart); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: seek log start: %w", err)
	}
	header := make([]byte, storeHeaderBytes)
	if _, err := io.ReadFull(l.file, header); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: read log header: %w", err)
	}
	if err := validateStoreHeader(header); err != nil {
		return replayResult{}, err
	}
	if anchor.sequence != 0 {
		if anchor.offset < storeHeaderBytes {
			return replayResult{}, ErrSnapshotAnchor
		}
		digest, err := l.anchorDigest(anchor.offset)
		if err != nil || digest != anchor.digest {
			return replayResult{}, errors.Join(err, ErrSnapshotAnchor)
		}
		if _, err := l.file.Seek(anchor.offset, io.SeekStart); err != nil {
			return replayResult{}, fmt.Errorf("overgodb: seek snapshot tail: %w", err)
		}
		return l.replayFrames(replayResult{
			head: anchor.head, sequence: anchor.sequence, validEnd: anchor.offset,
		}, anchor, apply)
	}
	result := replayResult{validEnd: storeHeaderBytes}
	return l.replayFrames(result, anchor, apply)
}

func (l *recordLog) anchorDigest(offset int64) ([sha256.Size]byte, error) {
	if offset < storeHeaderBytes {
		return [sha256.Size]byte{}, ErrSnapshotAnchor
	}
	start := max(int64(storeHeaderBytes), offset-sha256.Size)
	data := make([]byte, offset-start)
	if _, err := l.file.ReadAt(data, start); err != nil {
		return [sha256.Size]byte{}, err
	}
	return sha256.Sum256(data), nil
}

func (l *recordLog) refresh(anchor replayAnchor, offset int64, apply func(logRecord) error) (replayResult, error) {
	info, err := l.file.Stat()
	if err != nil {
		return replayResult{}, fmt.Errorf("overgodb: stat log tail: %w", err)
	}
	if info.Size() < offset {
		return replayResult{}, ErrSnapshotAnchor
	}
	if _, err := l.file.Seek(offset, io.SeekStart); err != nil {
		return replayResult{}, fmt.Errorf("overgodb: seek log tail: %w", err)
	}
	result := replayResult{head: anchor.head, sequence: anchor.sequence, validEnd: offset}
	return l.replayFrames(result, anchor, apply)
}

// replayFrames replays the journal from the file's position on. A frame is read, checked (its checksum, its place in
// the chain, its identity) and applied in journal order; decoding its payload depends on the frame alone
// (decodeRecord), so the frames read ahead decode on the core pool (corepool), as many at once as it has threads, while
// the one before them applies. They hold no more payload together than the largest one frame may (frameWindow), as a
// replay held one frame at a time.
func (l *recordLog) replayFrames(result replayResult, anchor replayAnchor, apply func(logRecord) error) (replayResult, error) {
	window := newFrameWindow()
	ordered := make(chan chan logRecord, corepool.Cache.Size())
	var read replayResult
	var readErr error
	go func() {
		defer close(ordered)
		var decoding corepool.Group
		read, readErr = l.readFrames(result, anchor, func(record logRecord) bool {
			if !window.admit(len(record.payload)) {
				return false
			}
			decoded := make(chan logRecord, 1)
			ordered <- decoded
			decoding.Go(func() { decoded <- decodeFrame(record) })
			return true
		})
		decoding.Wait()
	}()
	var applyErr error
	for decoded := range ordered {
		frame := <-decoded
		if applyErr == nil {
			if err := apply(frame); err != nil {
				applyErr = fmt.Errorf("overgodb: apply frame at %d: %w", frame.offset-frameHeaderBytes, err)
				window.stop()
			}
		}
		window.release(len(frame.payload))
	}
	if err := cmp.Or(applyErr, readErr); err != nil {
		return replayResult{}, err
	}
	return read, nil
}

// decodedPayload is what a frame's payload decodes to (decodeRecord), or why it does not.
type decodedPayload struct {
	batch       artifact.Batch
	payloadHash [sha256.Size]byte
	locators    map[artifact.ID]contentLocator
	err         error
}

// decodeFrame decodes a frame's payload into it.
func decodeFrame(record logRecord) logRecord {
	decoded := &record.decoded
	decoded.batch, decoded.payloadHash, decoded.locators, decoded.err = decodeRecord(record)
	return record
}

// frameWindow is the payload of the frames a replay has read and not yet applied, which waits for room past one
// frame of the largest size (maxFramePayload).
type frameWindow struct {
	mu      sync.Mutex
	room    *sync.Cond
	held    int
	stopped bool
}

func newFrameWindow() *frameWindow {
	window := &frameWindow{}
	window.room = sync.NewCond(&window.mu)
	return window
}

// admit takes room for a frame's payload, waiting while the window holds others and this one would pass the bound;
// false once the replay has stopped.
func (w *frameWindow) admit(size int) bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	for !w.stopped && w.held != 0 && w.held+size > maxFramePayload {
		w.room.Wait()
	}
	if w.stopped {
		return false
	}
	w.held += size
	return true
}

// release gives back the room of a frame the replay is done with.
func (w *frameWindow) release(size int) {
	w.mu.Lock()
	w.held -= size
	w.mu.Unlock()
	w.room.Broadcast()
}

// stop ends the reading: a frame failed to apply, and none after it may.
func (w *frameWindow) stop() {
	w.mu.Lock()
	w.stopped = true
	w.mu.Unlock()
	w.room.Broadcast()
}

// readFrames reads and checks the frames from the file's position on, in order, and hands each past the anchor to
// submit, which holds its payload: each frame is read into bytes of its own. It stops early when submit refuses one.
func (l *recordLog) readFrames(result replayResult, anchor replayAnchor, submit func(logRecord) bool) (replayResult, error) {
	frameHeader := make([]byte, frameHeaderBytes)
	for {
		frameStart := result.validEnd
		count, err := io.ReadFull(l.file, frameHeader)
		if errors.Is(err, io.EOF) && count == 0 {
			break
		}
		// A header the file ends inside never reached the disk whole: a crash cut it, and the journal ends before it.
		if errors.Is(err, io.ErrUnexpectedEOF) {
			result.recovered = true
			break
		}
		if err != nil {
			return replayResult{}, fmt.Errorf("overgodb: frame at %d: %w", frameStart, err)
		}
		payloadSize, record, err := decodeFrameHeader(frameHeader)
		if err != nil {
			// A frame that is zeros to the end of the file never reached the disk, as a cut one never did.
			unwritten, zeroErr := l.zeroFrom(frameStart)
			if zeroErr != nil {
				return replayResult{}, errors.Join(fmt.Errorf("overgodb: frame at %d: %w", frameStart, err), zeroErr)
			}
			if unwritten {
				result.recovered = true
				break
			}
			return replayResult{}, fmt.Errorf("overgodb: frame at %d: %w", frameStart, err)
		}
		if payloadSize > maxFramePayload {
			return replayResult{}, fmt.Errorf("overgodb: frame at %d exceeds payload limit", frameStart)
		}
		body := make([]byte, int(payloadSize)+crc32.Size)
		if _, err := io.ReadFull(l.file, body); errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			// A payload the file ends inside, or before, was cut by a crash as a header can be.
			result.recovered = true
			break
		} else if err != nil {
			return replayResult{}, fmt.Errorf("overgodb: frame at %d: %w", frameStart, err)
		}
		record.payload = body[:payloadSize]
		record.segment = l.segment
		record.offset = frameStart + frameHeaderBytes
		checksum := binary.LittleEndian.Uint32(body[payloadSize:])
		actual := crc32.Checksum(frameHeader, crcTable)
		actual = crc32.Update(actual, crcTable, record.payload)
		if checksum != actual {
			// A frame whose trailer and everything after it are zeros reached the disk no further than its header and
			// part of its payload; a flipped bit, with anything after it written, still refuses.
			trailer := frameStart + int64(frameHeaderBytes) + int64(payloadSize)
			unwritten, zeroErr := l.zeroFrom(trailer)
			if zeroErr != nil {
				return replayResult{}, errors.Join(fmt.Errorf("overgodb: frame at %d has invalid checksum", frameStart), zeroErr)
			}
			if unwritten {
				result.recovered = true
				break
			}
			return replayResult{}, fmt.Errorf("overgodb: frame at %d has invalid checksum", frameStart)
		}
		if record.sequence != result.sequence+1 || record.previous != result.head {
			// A mismatch on the first frame after an anchor is a wrong
			// anchor, not a broken journal: report it as such so the
			// caller falls back to full replay instead of refusing.
			if anchor.sequence != 0 && frameStart == anchor.offset {
				return replayResult{}, ErrSnapshotAnchor
			}
			return replayResult{}, fmt.Errorf("overgodb: frame at %d breaks commit chain", frameStart)
		}
		if record.id != commitIdentity(record.version, record.sequence, record.previous, record.payload) {
			return replayResult{}, fmt.Errorf("overgodb: frame at %d has invalid commit identity", frameStart)
		}
		if record.sequence == anchor.sequence && record.id != anchor.head {
			return replayResult{}, ErrSnapshotAnchor
		}
		if record.sequence > anchor.sequence && !submit(record) {
			return result, nil
		}
		result.sequence = record.sequence
		result.head = record.id
		result.validEnd += int64(frameHeaderBytes) + int64(payloadSize) + crc32.Size
	}
	if result.sequence < anchor.sequence {
		return replayResult{}, ErrSnapshotAnchor
	}
	return result, nil
}

// zeroReadBytes is how much of a journal's tail zeroFrom reads at a time.
const zeroReadBytes = 64 << 10

// zeroFrom says whether every byte of the log from offset to its end is zero, what a write that never reached the
// disk leaves on a file whose size had grown.
func (l *recordLog) zeroFrom(offset int64) (bool, error) {
	buffer := make([]byte, zeroReadBytes)
	for {
		count, err := l.file.ReadAt(buffer, offset)
		if slices.ContainsFunc(buffer[:count], func(value byte) bool { return value != 0 }) {
			return false, nil
		}
		offset += int64(count)
		if errors.Is(err, io.EOF) {
			return true, nil
		}
		if err != nil {
			return false, err
		}
	}
}

func decodeFrameHeader(header []byte) (uint32, logRecord, error) {
	if binary.LittleEndian.Uint32(header[frameMagicOffset:frameVersionOffset]) != frameMagic {
		return 0, logRecord{}, errors.New("invalid frame magic")
	}
	version := binary.LittleEndian.Uint16(header[frameVersionOffset:frameKindOffset])
	if version != frameVersion {
		return 0, logRecord{}, fmt.Errorf(
			"unsupported frame version %d (this reader speaks %d); a pre-rearchitecture store must be migrated, not opened in place (docs/OVERGODB_IMPORT.md)",
			version, frameVersion)
	}
	if binary.LittleEndian.Uint16(header[frameKindOffset:frameSequenceOffset]) != frameKindBatch {
		return 0, logRecord{}, errors.New("unsupported frame kind")
	}
	record := logRecord{version: version, sequence: binary.LittleEndian.Uint64(header[frameSequenceOffset:framePreviousOffset])}
	copy(record.previous[:], header[framePreviousOffset:frameIDOffset])
	copy(record.id[:], header[frameIDOffset:framePayloadSizeOffset])
	return binary.LittleEndian.Uint32(header[framePayloadSizeOffset:frameHeaderBytes]), record, nil
}

func commitIdentity(version uint16, sequence uint64, previous artifact.CommitID, payload []byte) artifact.CommitID {
	hasher := sha256.New()
	var prefix [commitPrefixBytes]byte
	binary.LittleEndian.PutUint16(prefix[commitVersionOffset:commitKindOffset], version)
	binary.LittleEndian.PutUint16(prefix[commitKindOffset:commitSequenceOffset], frameKindBatch)
	binary.LittleEndian.PutUint64(prefix[commitSequenceOffset:commitPrefixBytes], sequence)
	_, _ = hasher.Write(prefix[:])
	_, _ = hasher.Write(previous[:])
	_, _ = hasher.Write(payload)
	var id artifact.CommitID
	copy(id[:], hasher.Sum(nil))
	return id
}

func encodeFrameHeader(version uint16, sequence uint64, previous, id artifact.CommitID, payloadSize int) []byte {
	header := make([]byte, frameHeaderBytes)
	binary.LittleEndian.PutUint32(header[frameMagicOffset:frameVersionOffset], frameMagic)
	binary.LittleEndian.PutUint16(header[frameVersionOffset:frameKindOffset], version)
	binary.LittleEndian.PutUint16(header[frameKindOffset:frameSequenceOffset], frameKindBatch)
	binary.LittleEndian.PutUint64(header[frameSequenceOffset:framePreviousOffset], sequence)
	copy(header[framePreviousOffset:frameIDOffset], previous[:])
	copy(header[frameIDOffset:framePayloadSizeOffset], id[:])
	binary.LittleEndian.PutUint32(header[framePayloadSizeOffset:frameHeaderBytes], uint32(payloadSize))
	return header
}

func encodeFrame(sequence uint64, previous artifact.CommitID, payload []byte) (artifact.CommitID, []byte, [crc32.Size]byte) {
	id := commitIdentity(frameVersion, sequence, previous, payload)
	header := encodeFrameHeader(frameVersion, sequence, previous, id, len(payload))
	checksum := crc32.Checksum(header, crcTable)
	checksum = crc32.Update(checksum, crcTable, payload)
	var trailer [crc32.Size]byte
	binary.LittleEndian.PutUint32(trailer[:], checksum)
	return id, header, trailer
}

func (l *recordLog) append(sequence uint64, previous artifact.CommitID, payload []byte) (artifact.CommitID, int64, int64, error) {
	id, payloadOffset, end, err := l.write(sequence, previous, payload)
	if err != nil {
		return id, payloadOffset, end, err
	}
	if err := l.file.Sync(); err != nil {
		return id, payloadOffset, end, fmt.Errorf("overgodb: sync commit: %w", err)
	}
	return id, payloadOffset, end, nil
}

// write appends a frame and waits on no sync: the frame is whole in the file, where this handle and every other read
// it, and reaches the disk with the next frame append syncs, since one sync of the file carries every byte before it.
func (l *recordLog) write(sequence uint64, previous artifact.CommitID, payload []byte) (artifact.CommitID, int64, int64, error) {
	if l == nil || l.file == nil || l.readOnly {
		return artifact.CommitID{}, 0, 0, errors.New("overgodb: log is not writable")
	}
	if len(payload) > maxFramePayload {
		return artifact.CommitID{}, 0, 0, errors.New("overgodb: batch exceeds payload limit")
	}
	info, err := l.file.Stat()
	if err != nil {
		return artifact.CommitID{}, 0, 0, fmt.Errorf("overgodb: locate append: %w", err)
	}
	id, header, trailer := encodeFrame(sequence, previous, payload)
	payloadOffset := info.Size() + int64(len(header))
	end := payloadOffset + int64(len(payload)+len(trailer))
	for _, part := range [...][]byte{header, payload, trailer[:]} {
		if err := writeAll(l.file, part); err != nil {
			return id, payloadOffset, end, fmt.Errorf("overgodb: append commit: %w", err)
		}
	}
	return id, payloadOffset, end, nil
}

func writeAll(writer io.Writer, data []byte) error {
	for len(data) > 0 {
		written, err := writer.Write(data)
		if err != nil {
			return err
		}
		if written == 0 {
			return io.ErrShortWrite
		}
		data = data[written:]
	}
	return nil
}

// Close closes the underlying log file; further calls are no-ops.
func (l *recordLog) Close() error {
	if l == nil {
		return nil
	}
	var result error
	if l.file != nil {
		result = l.file.Close()
		l.file = nil
	}
	return result
}
