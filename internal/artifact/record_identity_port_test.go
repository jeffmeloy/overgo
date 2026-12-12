package artifact

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"overgo/internal/textcheck"
	"overgo/internal/tokenizer"
)

// The record identities of the dataset reference (combine_sharegpt, SPEC §1-§3: canon.py and split.py): canonical
// text, canonical record JSON, the conversation and text hashes derived from them, and the choices derived from a
// SHA-256. They sit beside Overgo's own artifact identities (JSONID, IdentifyBytes), which they neither replace nor
// change: a record id is the bare lowercase hex the reference writes, not an artifact ID. No command reads a dataset
// reference record yet, so the port lives beside its test: the first reader that does (intake/reader) moves this file
// to record_identity.go with that caller, unchanged.

// RecordText is the reference's canonical text (canon.py canonical_text): valid UTF-8, refused and never repaired
// when it is not (an encoded surrogate included), CRLF and a lone CR made LF, then Unicode NFC (tokenizer.NormalizeNFC,
// Unicode 16).
func RecordText(text string) (string, error) {
	if !utf8.ValidString(text) {
		return "", fmt.Errorf("artifact: record text is invalid UTF-8 at byte %d", invalidUTF8At(text))
	}
	return tokenizer.NormalizeNFC(strings.ReplaceAll(strings.ReplaceAll(text, "\r\n", "\n"), "\r", "\n")), nil
}

// invalidUTF8At is the byte offset of text's first invalid UTF-8 sequence.
func invalidUTF8At(text string) int {
	for offset, character := range text {
		if character == utf8.RuneError {
			if _, width := utf8.DecodeRuneInString(text[offset:]); width == 1 {
				return offset
			}
		}
	}
	return len(text)
}

// RecordTextHash is the key of one turn's text (canon.py text_hash): the SHA-256 of its RecordText, in lowercase hex.
func RecordTextHash(text string) (string, error) {
	canonical, err := RecordText(text)
	if err != nil {
		return "", err
	}
	return sha256Hex([]byte(canonical)), nil
}

// RecordJSON is a value's canonical record JSON (canon.py canonical_json): keys sorted by code point (UTF-8 byte
// order), no insignificant whitespace, raw UTF-8 with only the mandatory escapes, signed 64-bit integers, numbers
// kept as their source text and no computed float. Only EncodeRecordJSON makes one, so it holds canonical bytes or
// none; the zero RecordJSON is no value.
type RecordJSON struct {
	data []byte
}

// Bytes are the canonical bytes, nil for the zero RecordJSON.
func (value RecordJSON) Bytes() []byte {
	return slices.Clone(value.data)
}

// recordNumber says text is a number of the JSON grammar (canon.py _NUMBER): an optional minus, an integer part
// without leading zeros, an optional fraction and an optional exponent, each with at least one ASCII digit.
func recordNumber(text string) bool {
	digits := func(from int) int {
		end := from
		for end < len(text) && text[end] >= '0' && text[end] <= '9' {
			end++
		}
		return end
	}
	at := 0
	if strings.HasPrefix(text, "-") {
		at++
	}
	integer := digits(at)
	if integer == at || text[at] == '0' && integer > at+1 {
		return false
	}
	at = integer
	if at < len(text) && text[at] == '.' {
		if at = digits(at + 1); text[at-1] == '.' {
			return false
		}
	}
	if at < len(text) && (text[at] == 'e' || text[at] == 'E') {
		at++
		if at < len(text) && (text[at] == '+' || text[at] == '-') {
			at++
		}
		exponent := digits(at)
		if exponent == at {
			return false
		}
		at = exponent
	}
	return at == len(text)
}

// EncodeRecordJSON encodes value, built from nil, bool, string, int, int64, uint64, json.Number (a number's source
// text, written as it is), RecordJSON (already canonical), []any and map[string]any, as canonical record JSON. A float, an integer outside the signed
// 64-bit range, a string that is not valid UTF-8, a number text outside the JSON grammar and any other type are refused.
func EncodeRecordJSON(value any) (RecordJSON, error) {
	var out bytes.Buffer
	if err := encodeRecordValue(&out, value); err != nil {
		return RecordJSON{}, err
	}
	return RecordJSON{data: out.Bytes()}, nil
}

func encodeRecordValue(out *bytes.Buffer, value any) error {
	switch typed := value.(type) {
	case nil:
		out.WriteString("null")
	case bool:
		out.WriteString(strconv.FormatBool(typed))
	case json.Number:
		if !recordNumber(string(typed)) {
			return fmt.Errorf("artifact: %q is not a JSON number", string(typed))
		}
		out.WriteString(string(typed))
	case int:
		out.WriteString(strconv.Itoa(typed))
	case int64:
		out.WriteString(strconv.FormatInt(typed, 10))
	case uint64:
		if typed > math.MaxInt64 {
			return fmt.Errorf("artifact: integer %d is outside the signed 64-bit range", typed)
		}
		out.WriteString(strconv.FormatUint(typed, 10))
	case RecordJSON:
		if typed.data == nil {
			return errors.New("artifact: an empty RecordJSON holds no value")
		}
		out.Write(typed.data)
	case float32, float64:
		return errors.New("artifact: a float has no canonical record JSON")
	case string:
		return encodeRecordString(out, typed)
	case map[string]any:
		out.WriteByte('{')
		for index, key := range slices.Sorted(maps.Keys(typed)) {
			if index > 0 {
				out.WriteByte(',')
			}
			if err := encodeRecordString(out, key); err != nil {
				return err
			}
			out.WriteByte(':')
			if err := encodeRecordValue(out, typed[key]); err != nil {
				return err
			}
		}
		out.WriteByte('}')
	case []any:
		out.WriteByte('[')
		for index, item := range typed {
			if index > 0 {
				out.WriteByte(',')
			}
			if err := encodeRecordValue(out, item); err != nil {
				return err
			}
		}
		out.WriteByte(']')
	default:
		return fmt.Errorf("artifact: type %T has no canonical record JSON", value)
	}
	return nil
}

// recordShortEscapes are the two-character escapes canonical record JSON writes; every other control character below
// U+0020 is written \u00xx, and everything else, the slash, DEL and U+2028 included, raw.
var recordShortEscapes = map[byte]string{'"': `\"`, '\\': `\\`, '\b': `\b`, '\f': `\f`, '\n': `\n`, '\r': `\r`, '\t': `\t`}

func encodeRecordString(out *bytes.Buffer, value string) error {
	if !utf8.ValidString(value) {
		return fmt.Errorf("artifact: record string is invalid UTF-8 at byte %d", invalidUTF8At(value))
	}
	out.WriteByte('"')
	for index := range len(value) {
		character := value[index]
		if escaped, short := recordShortEscapes[character]; short {
			out.WriteString(escaped)
		} else if character < ' ' {
			fmt.Fprintf(out, `\u%04x`, character)
		} else {
			out.WriteByte(character)
		}
	}
	out.WriteByte('"')
	return nil
}

// ParseRecordJSON reads one JSON value as the reference does (canon.py parse_json): an integer within the signed 64-bit
// range becomes int64, every other number keeps its source text as json.Number, and NaN and Infinity are refused, so
// every value it returns has a canonical record JSON. Invalid UTF-8 and an escaped lone surrogate are refused here,
// where the reference refuses them when the value is put into canonical form.
func ParseRecordJSON(data []byte) (any, error) {
	if !utf8.Valid(data) {
		return nil, fmt.Errorf("artifact: record JSON is invalid UTF-8 at byte %d", invalidUTF8At(string(data)))
	}
	if offset, lone := loneSurrogateEscape(data); lone {
		return nil, fmt.Errorf("artifact: record JSON escapes a lone surrogate at byte %d", offset)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var value any
	if err := decoder.Decode(&value); err != nil {
		return nil, fmt.Errorf("artifact: record JSON: %w", err)
	}
	if _, err := decoder.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("artifact: record JSON holds more than one value: %w", err)
	}
	return recordIntegers(value), nil
}

// recordIntegers turns each number of value whose text is an integer within the signed 64-bit range into int64
// (canon.py _parse_int), keeping every other number's text.
func recordIntegers(value any) any {
	switch typed := value.(type) {
	case json.Number:
		if strings.ContainsAny(string(typed), ".eE") {
			return typed
		}
		if integer, err := strconv.ParseInt(string(typed), 10, 64); err == nil {
			return integer
		}
		return typed
	case map[string]any:
		for key, item := range typed {
			typed[key] = recordIntegers(item)
		}
	case []any:
		for index, item := range typed {
			typed[index] = recordIntegers(item)
		}
	}
	return value
}

// loneSurrogateEscape finds a \u escape of a surrogate that is not the high half of a pair followed by its low half,
// which encoding/json would turn into U+FFFD. A backslash stands only in a string in JSON, so a scan of the escapes
// alone finds them.
func loneSurrogateEscape(data []byte) (int, bool) {
	escapedUnit := func(at int) (rune, bool) {
		if at+6 > len(data) || data[at] != '\\' || data[at+1] != 'u' {
			return 0, false
		}
		unit, err := strconv.ParseUint(string(data[at+2:at+6]), 16, 16)
		return rune(unit), err == nil
	}
	for at := 0; at < len(data); at++ {
		if data[at] != '\\' {
			continue
		}
		unit, isUnit := escapedUnit(at)
		if !isUnit {
			at++
			continue
		}
		if utf16.IsSurrogate(unit) {
			low, paired := escapedUnit(at + 6)
			if !paired || utf16.DecodeRune(unit, low) == utf8.RuneError {
				return at, true
			}
			at += 6
		}
		at += 5
	}
	return 0, false
}

// RecordTurnText is the kind of a text turn, the reference's default; a turn of any other kind (tool_call,
// tool_result, image, audio) adds its tool name, call id and payload to its form.
const RecordTurnText = "text"

// RecordTurn is one parsed turn as the reference hashes it (canon.py turn_form): its role, its kind and its text, put
// into RecordText; a turn of any other kind than text adds its tool name and call id when it has them, and its payload
// when it has one. A turn read back from the reference's store carries no payload, so the clean hash of cleaned turns
// leaves payloads out as the reference's clean stage does.
type RecordTurn struct {
	Role       string
	Kind       string
	Text       string
	ToolName   *string
	ToolCallID *string
	Payload    RecordJSON
}

// form is the turn's hashed form.
func (turn RecordTurn) form() (map[string]any, error) {
	if turn.Role == "system" {
		return nil, errors.New("artifact: the system prompt is not part of a conversation's turns")
	}
	text, err := RecordText(turn.Text)
	if err != nil {
		return nil, err
	}
	form := map[string]any{"role": turn.Role, "kind": turn.Kind, "text": text}
	if turn.Kind == RecordTurnText {
		return form, nil
	}
	if turn.ToolName != nil {
		form["tool_name"] = *turn.ToolName
	}
	if turn.ToolCallID != nil {
		form["tool_call_id"] = *turn.ToolCallID
	}
	if turn.Payload.data != nil {
		form["payload"] = turn.Payload
	}
	return form, nil
}

// ConversationJSON is the canonical record JSON of turns' forms, the bytes a conversation hash is the SHA-256 of.
func ConversationJSON(turns []RecordTurn) (RecordJSON, error) {
	forms, err := conversationForms(turns)
	if err != nil {
		return RecordJSON{}, err
	}
	return EncodeRecordJSON(forms)
}

// ConversationHash is the identity of a conversation's turns, the system prompt excluded (canon.py record_id and
// clean_hash, one rule): of a parsed source conversation it is its record id; of its cleaned turns, its clean hash,
// equal for exact duplicates.
func ConversationHash(turns []RecordTurn) (string, error) {
	encoded, err := ConversationJSON(turns)
	if err != nil {
		return "", err
	}
	return sha256Hex(encoded.data), nil
}

// ConversationPrefixHashes are the cumulative hashes of turns (canon.py prefix_hashes): entry k is the hash of turns
// 0..k, so the last is the ConversationHash.
func ConversationPrefixHashes(turns []RecordTurn) ([]string, error) {
	forms, err := conversationForms(turns)
	if err != nil {
		return nil, err
	}
	hashes := make([]string, len(forms))
	for index := range forms {
		encoded, err := EncodeRecordJSON(forms[:index+1])
		if err != nil {
			return nil, err
		}
		hashes[index] = sha256Hex(encoded.data)
	}
	return hashes, nil
}

// conversationForms are the hashed forms of turns, refusing the system prompt anywhere among them.
func conversationForms(turns []RecordTurn) ([]any, error) {
	forms := make([]any, len(turns))
	for index, turn := range turns {
		form, err := turn.form()
		if err != nil {
			return nil, fmt.Errorf("artifact: turn %d: %w", index, err)
		}
		forms[index] = form
	}
	return forms, nil
}

func sha256Hex(data []byte) string {
	digest := sha256.Sum256(data)
	return hex.EncodeToString(digest[:])
}

// HashPartition is one named, weighted partition of a hash-derived split.
type HashPartition struct {
	Name   string
	Weight uint64
}

// SelectHashPartition names the partition group lands in (split.py select_partition, Overgo's former selectPartition):
// the first eight bytes of SHA-256(seed big-endian, 0x00, group) as a big-endian integer, modulo the total weight,
// counted through the partitions in name order. The partitions are refused as the reference refuses them: fewer than
// two, a name that is empty, longer than the content bound, trimmable of Unicode space or holding CR, LF or a
// backslash, a zero weight, a repeated name, or weights whose total overflows 64 bits.
func SelectHashPartition(seed uint64, group string, partitions []HashPartition) (string, error) {
	if len(partitions) < 2 {
		return "", errors.New("artifact: a split needs at least two partitions")
	}
	ordered := slices.SortedFunc(slices.Values(partitions), func(left, right HashPartition) int {
		return strings.Compare(left.Name, right.Name)
	})
	var total uint64
	for index, partition := range ordered {
		switch {
		case !textcheck.Bounded(partition.Name, MaxContentBytes, "\r\n\\"):
			return "", fmt.Errorf("artifact: invalid partition name %q", partition.Name)
		case partition.Weight == 0:
			return "", fmt.Errorf("artifact: partition %q needs a positive weight", partition.Name)
		case index > 0 && ordered[index-1].Name == partition.Name:
			return "", fmt.Errorf("artifact: duplicate partition name %q", partition.Name)
		case math.MaxUint64-total < partition.Weight:
			return "", errors.New("artifact: partition weights overflow 64 bits")
		}
		total += partition.Weight
	}
	target := hashPrefix(binary.BigEndian.AppendUint64(nil, seed), []byte(group)) % total
	for _, partition := range ordered {
		if target < partition.Weight {
			return partition.Name, nil
		}
		target -= partition.Weight
	}
	return ordered[len(ordered)-1].Name, nil
}

// HashUniform is the hash-derived uniform integer in [0, 2^64) of identifier for purpose (split.py uniform): the first
// eight bytes of SHA-256(purpose, 0x00, identifier) as a big-endian integer.
func HashUniform(purpose, identifier string) uint64 {
	return hashPrefix([]byte(purpose), []byte(identifier))
}

// HashChosen says whether identifier falls in fraction for purpose (split.py chosen): HashUniform / 2^64 < fraction,
// compared exactly as integers. A fraction outside [0, 1] is refused.
func HashChosen(purpose, identifier string, fraction *big.Rat) (bool, error) {
	if fraction == nil || fraction.Sign() < 0 || fraction.Cmp(big.NewRat(1, 1)) > 0 {
		return false, fmt.Errorf("artifact: fraction %v is outside [0, 1]", fraction)
	}
	value := new(big.Int).Mul(new(big.Int).SetUint64(HashUniform(purpose, identifier)), fraction.Denom())
	bound := new(big.Int).Lsh(fraction.Num(), 64)
	return value.Cmp(bound) < 0, nil
}

// hashPrefix is the first eight bytes of SHA-256(head, 0x00, tail) as a big-endian integer.
func hashPrefix(head, tail []byte) uint64 {
	hasher := sha256.New()
	hasher.Write(head)
	hasher.Write([]byte{0})
	hasher.Write(tail)
	return binary.BigEndian.Uint64(hasher.Sum(nil))
}
