// Package unicodenorm owns Unicode canonical normalization: NFC under Unicode 16 and the per-rune canonical
// decomposition WPM accent stripping reads, with their tables. It imports only the standard library, so a package that
// normalizes text, a record identity among them, does not link a tokenizer to do it.
package unicodenorm

import (
	"cmp"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

// NFC applies Unicode 16 canonical composition. Invalid UTF-8 bytes
// are preserved verbatim as normalization boundaries. It does not apply
// compatibility folding, strip accents, or change the legacy WPM normalizer.
// Ordering and composition follow Unicode 16 sections 3.11 and 3.12;
// the pinned Colibri normalization port and data are documented in NFC.md.
func NFC(text string) string {
	if strings.IndexFunc(text, func(r rune) bool { return r >= utf8.RuneSelf }) < 0 {
		return text
	}
	values := make([]rune, 0, len(text))
	for position := 0; position < len(text); {
		character, width := utf8.DecodeRuneInString(text[position:])
		if character == utf8.RuneError && width == 1 {
			// Negative runes are disjoint from valid Unicode scalar values.
			values = append(values, -1-rune(text[position]))
		} else if decomposition, ok := nfcDecompositionDelta[character]; ok {
			values = append(values, decomposition...)
		} else {
			values = appendNFD(values, character)
		}
		position += width
	}
	// Stable sorting retains equal-class order, without insertion sort's
	// quadratic cost for arbitrarily long alternating combining-mark runs.
	for start := 0; start < len(values); {
		marks := start
		if nfcCombiningClass[values[marks]] == 0 {
			marks++
		}
		end := marks
		for end < len(values) && nfcCombiningClass[values[end]] != 0 {
			end++
		}
		slices.SortStableFunc(values[marks:end], func(a, b rune) int {
			return cmp.Compare(nfcCombiningClass[a], nfcCombiningClass[b])
		})
		start = end
	}
	// Compact in place. A combining mark blocks composition when its class
	// is equal to or greater than the current class; a starter also blocks.
	starter, written := 0, 1
	previousClass := nfcCombiningClass[values[0]]
	for _, character := range values[1:] {
		class := nfcCombiningClass[character]
		if previousClass == 0 || previousClass < class {
			if composite, ok := nfcCompose(values[starter], character); ok {
				values[starter] = composite
				continue
			}
		}
		if class == 0 {
			starter = written
		}
		values[written] = character
		written++
		previousClass = class
	}
	var output strings.Builder
	output.Grow(len(text))
	for _, character := range values[:written] {
		if character < 0 {
			output.WriteByte(byte(-1 - character))
		} else {
			output.WriteRune(character)
		}
	}
	return output.String()
}

func nfcCompose(first, second rune) (rune, bool) {
	if first >= hangulLBase && first < hangulLBase+hangulLCount &&
		second >= hangulVBase && second < hangulVBase+hangulVCount {
		return hangulSBase + ((first-hangulLBase)*hangulVCount+second-hangulVBase)*hangulTCount, true
	}
	if first >= hangulSBase && first < hangulSBase+hangulSCount &&
		(first-hangulSBase)%hangulTCount == 0 && second > hangulTBase && second < hangulTBase+hangulTCount {
		return first + second - hangulTBase, true
	}
	value, ok := nfcComposition[[2]rune{first, second}]
	return value, ok
}

// Decompose applies canonical decomposition (Unicode NFD) per rune using
// appendNFD. It intentionally OMITS canonical-combining-class reordering: its
// sole caller, the tokenizer's WPM accent stripping (internal/tokenizer/wpm.go),
// deletes every combining mark it produces, so their RELATIVE ORDER has zero
// observable effect, and a per-rune recursive canonical decomposition is
// byte-for-byte equivalent to full-string NFD once the marks are stripped. See
// nfd_test.go for the parity gate proving this against golang.org/x/text over a
// broad Unicode corpus.
func Decompose(s string) string {
	values := make([]rune, 0, len(s))
	for _, r := range s {
		values = appendNFD(values, r)
	}
	return string(values)
}

// Hangul constants and arithmetic are normative Unicode 16 section 3.12:
// https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-3/
const (
	hangulSBase  = 0xAC00
	hangulLBase  = 0x1100
	hangulVBase  = 0x1161
	hangulTBase  = 0x11A7
	hangulLCount = 19
	hangulVCount = 21
	hangulTCount = 28
	hangulNCount = hangulVCount * hangulTCount
	hangulSCount = hangulLCount * hangulNCount
)

// appendNFD appends r's full recursive canonical decomposition to values, or
// r itself when it has none. A Hangul syllable decomposes by arithmetic into
// its leading and vowel jamo, then its trailing jamo when it has one; every
// other decomposition is already fully expanded in nfdTable, so a single
// lookup suffices.
func appendNFD(values []rune, r rune) []rune {
	if index := r - hangulSBase; index >= 0 && index < hangulSCount {
		values = append(values, hangulLBase+index/hangulNCount, hangulVBase+index%hangulNCount/hangulTCount)
		if trailing := index % hangulTCount; trailing != 0 {
			values = append(values, hangulTBase+trailing)
		}
		return values
	}
	if decomposition, ok := nfdTable()[r]; ok {
		return append(values, decomposition...)
	}
	return append(values, r)
}

// nfdTable maps each decomposable rune other than a Hangul syllable to its
// decomposition, decoded from nfdPacked once on first use.
var nfdTable = sync.OnceValue(decodeNFD)

// decodeNFD reads nfdPacked's space-terminated records: the first rune of a
// record is the key and the rest is its decomposition.
func decodeNFD() map[rune][]rune {
	table := map[rune][]rune{}
	for record := range strings.FieldsFuncSeq(nfdPacked, func(r rune) bool { return r == ' ' }) {
		values := []rune(record)
		table[values[0]] = values[1:]
	}
	return table
}
