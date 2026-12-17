package tokenizer

import (
	"encoding/binary"
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/crypto/blake2b"

	"overgo/internal/unicodenorm"
)

// MemoryVersion identifies the visible-text rules and address encoding.
// Keep accents and identifier underscores, fold case and compose canonical
// equivalents. A literal marker is data. Only the caller sees typed boundaries.
const MemoryVersion = "word-nfc-lower-" + unicode.Version + "-blake2b256-v1"

const (
	// MemoryHeads counts the independent tables per order, from unigrams through trigrams.
	// Use the layout of SharedEngramMemorySite 7c8df4e183c700354147fd5f5e41081cd60fe160.
	MemoryHeads = 4
	// MemoryOrders counts the lengths emitted at a completed word.
	MemoryOrders = 3
)

// MemoryKey names a completed n-gram and its half-open byte span in visible text.
type MemoryKey struct {
	Start, End int
	Order      int
	Text       string
}

// Hashes computes a separate BLAKE2b-256 digest for each head. XOR salts
// after hashing, as in XMemTransfer 4e530863f6c267674670147e8548654f8840c973
// engram/hashing.py, preserve every collision for power-of-two tables.
// The namespace binds the version, project and revision. Spaces separate
// terms unambiguously because no term contains whitespace.
func (k MemoryKey) Hashes(namespace [32]byte) [MemoryHeads]uint64 {
	input := make([]byte, len(namespace)+2+len(k.Text))
	copy(input, namespace[:])
	input[len(namespace)] = byte(k.Order)
	copy(input[len(namespace)+2:], k.Text)
	var heads [MemoryHeads]uint64
	for i := range heads {
		input[len(namespace)+1] = byte(i)
		sum := blake2b.Sum256(input)
		heads[i] = binary.LittleEndian.Uint64(sum[:])
	}
	return heads
}

// MemoryPrefix tracks an append-only visible byte prefix. Copy it with the
// corresponding byte position to roll back a speculative continuation.
// Its zero value starts a new stream.
type MemoryPrefix struct {
	offset, start int
	history       [MemoryOrders - 1]MemoryKey
}

// Scan consumes the new bytes of visible, retaining an unfinished word and
// any incomplete UTF-8 rune until more bytes arrive. Set boundary after a
// turn, before a special token or media item, or at end of input. Supply
// decoded visible bytes only. An opaque boundary breaks n-gram history.
func (p *MemoryPrefix) Scan(visible string, boundary bool, emit func(MemoryKey)) error {
	if len(visible) < p.offset {
		return errors.New("tokenizer: restore the memory prefix before shortening the text")
	}
	closeWord := func() {
		if p.offset == p.start {
			return
		}
		term := unicodenorm.NFC(strings.ToLower(visible[p.start:p.offset]))
		word := MemoryKey{Start: p.start, End: p.offset, Order: 1, Text: term}
		emit(word)
		for i, prior := range p.history {
			p.history[i] = word
			if prior.Order == 0 {
				break
			}
			word = MemoryKey{Start: prior.Start, End: p.offset, Order: prior.Order + 1, Text: prior.Text + " " + term}
			emit(word)
		}
		p.start = p.offset
	}
	for p.offset < len(visible) {
		r, width := utf8.DecodeRuneInString(visible[p.offset:])
		if r == utf8.RuneError && width == 1 {
			if !boundary && !utf8.FullRuneInString(visible[p.offset:]) {
				return nil
			}
			return errors.New("tokenizer: invalid UTF-8 in memory text")
		}
		switch {
		case unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul):
			closeWord()
			p.offset += width
			closeWord()
		case r == '_' || unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.IsMark(r) && p.start != p.offset:
			p.offset += width
		default:
			closeWord()
			p.offset += width
			p.start = p.offset
		}
	}
	if boundary {
		closeWord()
		p.history = [MemoryOrders - 1]MemoryKey{}
	}
	return nil
}
