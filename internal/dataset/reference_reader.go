package dataset

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"hash"
	"io"
)

// The bounded record reader of the dataset reference (combine_sharegpt ingest/reader.py): each record of a JSON array
// or JSON Lines source with its position, raw bytes and digest, read a byte at a time and never held whole. A record's
// raw bytes exclude the whitespace around it; its digest is of all of them, even past the size bound. Positions are
// element indexes in an array and physical line numbers from 0 in JSON Lines, so blank lines keep later positions.

// RecordLimits bound one source record: its bytes and the depth its JSON may nest to.
type RecordLimits struct {
	MaxRecordBytes int64
	MaxDepth       int
}

// DefaultRecordLimits are the reference's ingest defaults (ingest.py config_keys max_record_bytes and max_depth).
var DefaultRecordLimits = RecordLimits{MaxRecordBytes: 16 << 20, MaxDepth: 64}

// The problems the reader reports on the record that has them; the record is quarantined with that reason.
const (
	// RecordOversized is a record longer than MaxRecordBytes; only its digest is kept.
	RecordOversized = "oversized-record"
	// RecordTooDeep is a record nested deeper than MaxDepth.
	RecordTooDeep = "too-deeply-nested"
	// RecordNULByte is a record holding a raw NUL, which JSON never allows.
	RecordNULByte = "nul-byte"
	// RecordUnterminated is the last element of an array the file ends inside.
	RecordUnterminated = "unterminated-array"
	// RecordTrailingData is bytes after an array's closing bracket.
	RecordTrailingData = "trailing-data"
)

// pendingWhitespaceCap is the reference's PENDING_CAP (reader.py): a whitespace run inside a record longer than this
// is hashed as it streams rather than held until the next non-space byte shows whether it ends the record.
const pendingWhitespaceCap = 1 << 20

// RawRecord is one source record: Raw is empty when the record passed MaxRecordBytes, Digest is the SHA-256 of all its
// bytes, Problem the reader's reason to quarantine it, and Start and End the file offsets of its first byte and just
// past its last.
type RawRecord struct {
	Position   int
	Raw        []byte
	Digest     string
	Problem    string
	Start, End int64
}

// recordSpace is the whitespace around a record (reader.py WHITESPACE).
func recordSpace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\r' || b == '\n'
}

// rawRecord collects one record's bytes without the whitespace around it, kept up to the size bound and hashed whole,
// and the JSON string and nesting state that finds its end.
type rawRecord struct {
	limits         RecordLimits
	data, pending  []byte
	hasher         hash.Hash
	size           int64
	started, nul   bool
	start, end     int64
	inString, skip bool
	depth, deepest int
}

func newRawRecord(limits RecordLimits) *rawRecord {
	return &rawRecord{limits: limits, hasher: sha256.New()}
}

// structure advances the string and nesting state over b and says whether b is a top-level ',' or ']'.
func (record *rawRecord) structure(b byte) (comma, closing bool) {
	switch {
	case record.skip:
		record.skip = false
	case record.inString:
		record.skip = b == '\\'
		record.inString = b != '"'
	case b == '"':
		record.inString = true
	case b == '{' || b == '[':
		record.depth++
		record.deepest = max(record.deepest, record.depth)
	case b == ',':
		comma = record.depth == 0
	case b == '}' || b == ']':
		if record.depth == 0 {
			// A stray closer at the top level leaves the depth at 0; the record is invalid JSON.
			closing = b == ']'
		} else {
			record.depth--
		}
	}
	return comma, closing
}

// add adds the byte at offset to the record.
func (record *rawRecord) add(b byte, offset int64) {
	if !record.started {
		if recordSpace(b) {
			return
		}
		record.started, record.start = true, offset
	}
	if recordSpace(b) {
		record.pending = append(record.pending, b)
		if len(record.pending) > pendingWhitespaceCap {
			record.feed(record.pending)
			record.pending = record.pending[:0]
		}
		return
	}
	record.feed(record.pending)
	record.pending = record.pending[:0]
	record.feed([]byte{b})
	record.end = offset + 1
}

func (record *rawRecord) feed(body []byte) {
	if len(body) == 0 {
		return
	}
	record.hasher.Write(body)
	record.size += int64(len(body))
	if record.size <= record.limits.MaxRecordBytes {
		record.data = append(record.data, body...)
	} else {
		record.data = nil
	}
	record.nul = record.nul || bytes.IndexByte(body, 0) >= 0
}

func (record *rawRecord) blank() bool {
	return record.size == 0
}

// finish is the record at position, with problem or the first of its own: oversized, too deeply nested, a NUL byte.
func (record *rawRecord) finish(position int, problem string) RawRecord {
	if problem == "" {
		switch {
		case record.size > record.limits.MaxRecordBytes:
			problem = RecordOversized
		case record.deepest > record.limits.MaxDepth:
			problem = RecordTooDeep
		case record.nul:
			problem = RecordNULByte
		}
	}
	return RawRecord{Position: position, Raw: record.data, Digest: hex.EncodeToString(record.hasher.Sum(nil)), Problem: problem, Start: record.start, End: record.end}
}

// ReadRawRecords yields each record of source in order: a JSON array when its first byte past a byte order mark and
// whitespace is '[', JSON Lines otherwise. A reported problem is the record's, and reading goes on with the next one;
// an error from yield or source ends the read.
func ReadRawRecords(source io.Reader, limits RecordLimits, yield func(RawRecord) error) error {
	reader := bufio.NewReader(source)
	var offset int64
	// A source shorter than the mark holds none, and one that cannot be read fails again at its first record.
	if mark, _ := reader.Peek(len(byteOrderMark)); string(mark) == byteOrderMark {
		_, _ = reader.Discard(len(byteOrderMark))
		offset = int64(len(byteOrderMark))
	}
	var lead []byte
	for {
		b, err := reader.ReadByte()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		lead = append(lead, b)
		if !recordSpace(b) {
			break
		}
	}
	bytesIn := bufio.NewReader(io.MultiReader(bytes.NewReader(lead), reader))
	if lead[len(lead)-1] == '[' {
		return readArrayRecords(bytesIn, offset, limits, yield)
	}
	return readLineRecords(bytesIn, offset, limits, yield)
}

func readLineRecords(reader *bufio.Reader, offset int64, limits RecordLimits, yield func(RawRecord) error) error {
	position, record := 0, newRawRecord(limits)
	for ; ; offset++ {
		b, err := reader.ReadByte()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		if b != '\n' {
			record.structure(b)
			record.add(b, offset)
			continue
		}
		if !record.blank() {
			if err := yield(record.finish(position, "")); err != nil {
				return err
			}
		}
		position, record = position+1, newRawRecord(limits)
	}
	if record.blank() {
		return nil
	}
	return yield(record.finish(position, ""))
}

func readArrayRecords(reader *bufio.Reader, offset int64, limits RecordLimits, yield func(RawRecord) error) error {
	position, record := 0, newRawRecord(limits)
	opened, closed := false, false
	trailing := newRawRecord(limits)
	for ; ; offset++ {
		b, err := reader.ReadByte()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		switch {
		case !opened:
			opened = b == '['
		case closed:
			trailing.add(b, offset)
		default:
			comma, closing := record.structure(b)
			if !comma && !closing {
				record.add(b, offset)
				continue
			}
			// "[]" and a trailing comma before "]" yield nothing; an empty element between commas is a record.
			if comma || !record.blank() {
				if err := yield(record.finish(position, "")); err != nil {
					return err
				}
				position++
			}
			closed = closing
			record = newRawRecord(limits)
		}
	}
	switch {
	case !closed:
		return yield(record.finish(position, RecordUnterminated))
	case !trailing.blank():
		return yield(trailing.finish(position, RecordTrailingData))
	}
	return nil
}
