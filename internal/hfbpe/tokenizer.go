// Package hfbpe is a Hugging Face tokenizer.json BPE encoder/decoder:
// specials -> GPT-2 regex split -> byte alphabet -> BPE -> ids (byte-level
// scheme), or specials -> U+2581 marker -> BPE -> byte fallback (the
// sentencepiece-marker scheme, selected by the DECLARED normalizer).
//
// Ported from adaptive_new go/extmodel tokenizer.go (BPE paths).
package hfbpe

import (
	"cmp"
	"encoding/json"
	"fmt"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"overgo/internal/binaryschema"
	"overgo/internal/jsonfile"
	"overgo/internal/strictjson"
	"overgo/internal/tokenizer"
	"overgo/internal/unicodenorm"
)

type Tokenizer struct {
	vocab      map[string]int
	mergeRank  map[string]int
	special    map[string]int // every added token, by its content
	rawSpecial map[string]int // the added tokens matched in raw text
	specials   []string       // rawSpecial's, longest-first
	// normalizedSpecial holds the added tokens declared normalized, by their normalized content, which Hugging Face's
	// added vocabulary matches in each span between raw added tokens once it is normalized.
	normalizedSpecial  map[string]int
	normalizedSpecials []string // normalizedSpecial's, longest-first
	b2u                [binaryschema.ByteValueCount]rune
	u2bDense           [2 * binaryschema.ByteValueCount]int16
	id2tok             map[int]string
	spaceMarker        string
	byteFallback       bool
	ignoreMerges       bool
	rankBPE            bool
	rankBPEEligible    bool
	decodeMarker       string
	stripDecodePrefix  bool
	omitSpecial        map[int]bool
	normalizeNFC       bool
	normalizerErr      error
	preTokenize        preTokenizerStage
	preTokenizerErr    error
}

type tokenizerJSON struct {
	AddedTokens []struct {
		ID         int    `json:"id"`
		Content    string `json:"content"`
		Special    bool   `json:"special"`
		Normalized *bool  `json:"normalized"`
		SingleWord bool   `json:"single_word"`
		LStrip     bool   `json:"lstrip"`
		RStrip     bool   `json:"rstrip"`
	} `json:"added_tokens"`
	Normalizer   json.RawMessage `json:"normalizer"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer"`
	Decoder      struct {
		Type          string `json:"type"`
		Replacement   string `json:"replacement"`
		PrependScheme string `json:"prepend_scheme"`
	} `json:"decoder"`
	Model struct {
		Type                    string            `json:"type"`
		Vocab                   map[string]int    `json:"vocab"`
		Merges                  []json.RawMessage `json:"merges"`
		ByteFallback            bool              `json:"byte_fallback"`
		Dropout                 *float64          `json:"dropout"`
		UnkToken                *string           `json:"unk_token"`
		ContinuingSubwordPrefix *string           `json:"continuing_subword_prefix"`
		EndOfWordSuffix         *string           `json:"end_of_word_suffix"`
		FuseUnk                 bool              `json:"fuse_unk"`
		IgnoreMerges            bool              `json:"ignore_merges"`
	} `json:"model"`
}

// Load: reads tokenizer.json from a model dir and builds the encoder.
func Load(dir string) (*Tokenizer, error) {
	var tj tokenizerJSON
	if err := jsonfile.Decode(filepath.Join(dir, "tokenizer.json"), &tj); err != nil {
		return nil, fmt.Errorf("parse tokenizer.json: %w", err)
	}
	if !strings.EqualFold(tj.Model.Type, "BPE") {
		return nil, fmt.Errorf("tokenizer model type %q unsupported (only BPE)", tj.Model.Type)
	}
	t := &Tokenizer{
		vocab:        tj.Model.Vocab,
		mergeRank:    make(map[string]int, len(tj.Model.Merges)),
		special:      map[string]int{},
		rawSpecial:   map[string]int{},
		byteFallback: tj.Model.ByteFallback,
		ignoreMerges: tj.Model.IgnoreMerges,
		omitSpecial:  make(map[int]bool),
	}
	if tj.Decoder.Type == "Metaspace" {
		if utf8.RuneCountInString(tj.Decoder.Replacement) != 1 || !utf8.ValidString(tj.Decoder.Replacement) ||
			(tj.Decoder.PrependScheme != "always" && tj.Decoder.PrependScheme != "first" && tj.Decoder.PrependScheme != "never") {
			return nil, fmt.Errorf("invalid Metaspace decoder declaration")
		}
		t.decodeMarker = tj.Decoder.Replacement
		t.stripDecodePrefix = tj.Decoder.PrependScheme != "never"
	}
	t.configureNormalizer(tj.Normalizer)
	t.configurePreTokenizer(tj.PreTokenizer)
	if tj.Model.IgnoreMerges && len(tj.Model.Merges) == 0 && t.preTokenizerErr == nil {
		if !t.rankBPEEligible {
			t.preTokenizerErr = fmt.Errorf("empty-merge rank BPE requires the declared Kimi Split")
		} else {
			t.rankBPE = true
		}
	}
	t.buildByteAlphabet()
	// Hugging Face's BPE gives the unknown token only for a symbol its vocabulary lacks, which a vocabulary of every
	// byte symbol never does.
	unknown := (tj.Model.UnkToken != nil || tj.Model.FuseUnk) && !t.holdsEveryByte()
	if t.preTokenize != nil &&
		(tj.Model.ByteFallback || tj.Model.Dropout != nil || unknown ||
			(tj.Model.ContinuingSubwordPrefix != nil && *tj.Model.ContinuingSubwordPrefix != "") || (tj.Model.EndOfWordSuffix != nil && *tj.Model.EndOfWordSuffix != "")) {
		t.preTokenizerErr = cmp.Or(t.preTokenizerErr, fmt.Errorf("declared BPE options require an unsupported encoding path"))
	}
	for i, raw := range tj.Model.Merges {
		// A merge is a pair of symbols or the text of the two, spaced.
		switch strictjson.Kind(raw) {
		case strictjson.KindArray:
			var pair [2]string
			if err := json.Unmarshal(raw, &pair); err != nil {
				return nil, fmt.Errorf("merges[%d]: %w", i, err)
			}
			t.mergeRank[pair[0]+" "+pair[1]] = i
		case strictjson.KindString:
			pairText, _, err := strictjson.String(raw)
			if err != nil {
				return nil, fmt.Errorf("merges[%d]: %w", i, err)
			}
			t.mergeRank[pairText] = i
		default:
			return nil, fmt.Errorf("merges[%d]: unrecognized wire format", i)
		}
	}
	declared := t.normalizeNFC || t.preTokenize != nil
	for _, a := range tj.AddedTokens {
		if declared && (a.Content == "" || a.Normalized == nil || a.SingleWord || a.LStrip || a.RStrip) {
			t.normalizerErr = fmt.Errorf("declared tokenizer added-token matching requires nonempty tokens with an explicit normalized flag and no boundary flags")
		}
		t.special[a.Content] = a.ID
		if declared && a.Normalized != nil && *a.Normalized {
			content := a.Content
			if t.normalizeNFC {
				content = unicodenorm.NFC(content)
			}
			if t.normalizedSpecial == nil {
				t.normalizedSpecial = map[string]int{}
			}
			t.normalizedSpecial[content] = a.ID
			t.normalizedSpecials = append(t.normalizedSpecials, content)
		} else {
			t.rawSpecial[a.Content] = a.ID
			t.specials = append(t.specials, a.Content)
		}
		if a.Special {
			t.omitSpecial[a.ID] = true
		}
	}
	sort.Slice(t.specials, func(i, j int) bool { return len(t.specials[i]) > len(t.specials[j]) })
	slices.SortFunc(t.normalizedSpecials, tokenizer.LongestFirst)
	t.buildID2Vocab()
	return t, nil
}

// holdsEveryByte reports whether the vocabulary holds the symbol of every byte.
func (t *Tokenizer) holdsEveryByte() bool {
	for _, symbol := range t.b2u {
		if _, found := t.vocab[string(symbol)]; !found {
			return false
		}
	}
	return true
}

// buildByteAlphabet: the GPT-2 reversible byte<->unicode map.
func (t *Tokenizer) buildByteAlphabet() {
	var bs []int
	for i := '!'; i <= '~'; i++ {
		bs = append(bs, int(i))
	}
	for i := 0xA1; i <= 0xAC; i++ {
		bs = append(bs, i)
	}
	for i := 0xAE; i <= 0xFF; i++ {
		bs = append(bs, i)
	}
	inSet := map[int]bool{}
	for _, b := range bs {
		inSet[b] = true
	}
	n := 0
	cs := make([]rune, binaryschema.ByteValueCount)
	for b := range binaryschema.ByteValueCount {
		if inSet[b] {
			cs[b] = rune(b)
		} else {
			cs[b] = rune(binaryschema.ByteValueCount + n)
			n++
		}
	}
	for i := range t.u2bDense {
		t.u2bDense[i] = -1
	}
	for b := range binaryschema.ByteValueCount {
		t.b2u[b] = cs[b]
		t.u2bDense[cs[b]] = int16(b)
	}
}

// Encode: text -> token ids under the declared scheme, recognizing added tokens.
func (t *Tokenizer) Encode(text string) ([]int, error) {
	return t.encode(text, true)
}

func (t *Tokenizer) encode(text string, parseAdded bool) ([]int, error) {
	if t.decodeMarker != "" {
		return nil, fmt.Errorf("metaspace decoding is supported; its normalization and encoding pipeline is not compiled")
	}
	if t.normalizerErr != nil {
		return nil, t.normalizerErr
	}
	if t.preTokenizerErr != nil {
		return nil, t.preTokenizerErr
	}
	if (t.normalizeNFC || t.preTokenize != nil) && !utf8.ValidString(text) {
		return nil, fmt.Errorf("declared tokenizer encoding requires valid UTF-8 input")
	}
	// An empty added token matches before every character, so the split around it would never shorten its span.
	if _, empty := t.special[""]; empty && parseAdded {
		return nil, fmt.Errorf("the tokenizer's added vocabulary holds an empty token, which no text can be split around")
	}
	var ids []int
	for _, part := range t.addedParts(text, parseAdded) {
		if part.added {
			ids = append(ids, part.id)
			continue
		}
		seg := part.text
		if t.spaceMarker != "" {
			segIDs, err := t.encodeSentencepiece(seg)
			if err != nil {
				return nil, err
			}
			ids = append(ids, segIDs...)
			continue
		}
		var pieces []string
		if t.preTokenize == nil {
			pieces = gpt2Pretokenize(seg)
		} else {
			pieces = t.preTokenize(seg)
		}
		for _, piece := range pieces {
			var sb strings.Builder
			for i := range len(piece) {
				encoded := string(t.b2u[piece[i]])
				// Hugging Face BPE with no unknown token or byte fallback
				// drops absent initial byte symbols before ranked merging.
				// Preserve the deployed undeclared scanner's error contract.
				if t.preTokenize != nil && !t.byteFallback {
					if _, present := t.vocab[encoded]; !present {
						continue
					}
				}
				sb.WriteString(encoded)
			}
			for _, tok := range t.bpe(sb.String()) {
				id, ok := t.vocab[tok]
				if !ok {
					return nil, fmt.Errorf("token %q not in vocab", tok)
				}
				ids = append(ids, id)
			}
		}
	}
	return ids, nil
}

func (t *Tokenizer) encodeSentencepiece(seg string) ([]int, error) {
	var ids []int
	for _, tok := range t.bpe(strings.ReplaceAll(seg, " ", t.spaceMarker)) {
		if id, ok := t.vocab[tok]; ok {
			ids = append(ids, id)
			continue
		}
		if !t.byteFallback {
			return nil, fmt.Errorf("token %q not in vocab (no byte fallback)", tok)
		}
		for i := range len(tok) {
			bt := fmt.Sprintf("<0x%02X>", tok[i])
			id, ok := t.vocab[bt]
			if !ok {
				return nil, fmt.Errorf("byte-fallback token %s not in vocab", bt)
			}
			ids = append(ids, id)
		}
	}
	return ids, nil
}

func (t *Tokenizer) buildID2Vocab() {
	t.id2tok = make(map[int]string, len(t.vocab))
	for tok, id := range t.vocab {
		t.id2tok[id] = tok
	}
	for sp, id := range t.special {
		t.id2tok[id] = sp
	}
}

// Decode: token ids -> UTF-8 string (specials decode to their literals).
func (t *Tokenizer) Decode(ids []int) string {
	decoded, _ := t.decode(ids, false, false)
	return decoded
}

// DecodeStrict rejects unknown IDs and non-UTF-8 output. It is intended for
// persisted inference results, where silently dropping model output is unsafe.
func (t *Tokenizer) DecodeStrict(ids []int) (string, error) {
	return t.decode(ids, true, false)
}

// DecodeText strictly decodes generated text while omitting only tokens marked
// special in the artifact. Ordinary added tokens remain part of the output.
func (t *Tokenizer) DecodeText(ids []int) (string, error) {
	return t.decode(ids, true, true)
}

// TokenBytes are the bytes each token of ids spells, in order, as Decode joins them before it strips anything: what a
// reader aligns stretches of an encoded text to its tokens by. An id the vocabulary does not hold is refused.
func (t *Tokenizer) TokenBytes(ids []int) ([][]byte, error) {
	pieces := make([][]byte, len(ids))
	for index, id := range ids {
		piece, err := t.decodeBytes([]int{id}, true, false)
		if err != nil {
			return nil, err
		}
		pieces[index] = piece
	}
	return pieces, nil
}

func (t *Tokenizer) decode(ids []int, strict, skipSpecial bool) (string, error) {
	bytes, err := t.decodeBytes(ids, strict, skipSpecial)
	if err != nil {
		return "", err
	}
	if strict && !utf8.Valid(bytes) {
		return "", fmt.Errorf("decoded token sequence is not UTF-8")
	}
	text := string(bytes)
	if t.stripDecodePrefix {
		text = strings.TrimPrefix(text, " ")
	}
	return text, nil
}

func (t *Tokenizer) decodeBytes(ids []int, strict, skipSpecial bool) ([]byte, error) {
	var bytes []byte
	for _, id := range ids {
		tok, ok := t.id2tok[id]
		if !ok {
			if strict {
				return nil, fmt.Errorf("token id %d not in vocab", id)
			}
			continue
		}
		if skipSpecial && t.omitSpecial[id] {
			continue
		}
		if t.decodeMarker != "" {
			bytes = append(bytes, []byte(strings.ReplaceAll(tok, t.decodeMarker, " "))...)
			continue
		}
		if _, isSpecial := t.special[tok]; isSpecial {
			bytes = append(bytes, []byte(tok)...)
			continue
		}
		if t.spaceMarker != "" {
			if b, ok := parseByteFallbackToken(tok); ok {
				bytes = append(bytes, b)
				continue
			}
			bytes = append(bytes, []byte(strings.ReplaceAll(tok, t.spaceMarker, " "))...)
			continue
		}
		for _, r := range tok {
			if r >= 0 && int(r) < len(t.u2bDense) {
				if b := t.u2bDense[r]; b >= 0 {
					bytes = append(bytes, byte(b))
				}
			}
		}
	}
	return bytes, nil
}

func parseByteFallbackToken(tok string) (byte, bool) {
	if len(tok) != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>' {
		return 0, false
	}
	hex := func(c byte) (byte, bool) {
		switch {
		case c >= '0' && c <= '9':
			return c - '0', true
		case c >= 'A' && c <= 'F':
			return c - 'A' + 10, true
		case c >= 'a' && c <= 'f':
			return c - 'a' + 10, true
		}
		return 0, false
	}
	hi, ok1 := hex(tok[3])
	lo, ok2 := hex(tok[4])
	if !ok1 || !ok2 {
		return 0, false
	}
	return hi<<4 | lo, true
}

// SpecialID: resolves a special-token literal to its id.
func (t *Tokenizer) SpecialID(lit string) (int, bool) {
	id, ok := t.special[lit]
	return id, ok
}

// addedPart is one span of text to encode, or an added token matched there.
type addedPart struct {
	text  string
	id    int
	added bool
}

// addedParts splits text as Hugging Face's added vocabulary does: the raw added tokens in the text first, then, in each
// span between them once it is normalized, the normalized ones. With parseAdded false the text is one normalized span.
func (t *Tokenizer) addedParts(text string, parseAdded bool) []addedPart {
	if !parseAdded {
		if t.normalizeNFC {
			text = unicodenorm.NFC(text)
		}
		return []addedPart{{text: text}}
	}
	var parts []addedPart
	for _, raw := range splitAdded(text, t.specials, t.rawSpecial) {
		if id, ok := t.rawSpecial[raw]; ok {
			parts = append(parts, addedPart{text: raw, id: id, added: true})
			continue
		}
		if t.normalizeNFC {
			raw = unicodenorm.NFC(raw)
		}
		for _, normalized := range splitAdded(raw, t.normalizedSpecials, t.normalizedSpecial) {
			id, ok := t.normalizedSpecial[normalized]
			parts = append(parts, addedPart{text: normalized, id: id, added: ok})
		}
	}
	return parts
}

// splitAdded splits text around each of tokens, longest first, leaving a span that is already one of ids whole.
func splitAdded(text string, tokens []string, ids map[string]int) []string {
	segs := []string{text}
	for _, sp := range tokens {
		var next []string
		for _, s := range segs {
			if _, isSpecial := ids[s]; isSpecial {
				next = append(next, s)
				continue
			}
			for {
				idx := strings.Index(s, sp)
				if idx < 0 {
					if s != "" {
						next = append(next, s)
					}
					break
				}
				if idx > 0 {
					next = append(next, s[:idx])
				}
				next = append(next, sp)
				s = s[idx+len(sp):]
			}
		}
		segs = next
	}
	return segs
}

func (t *Tokenizer) bpe(word string) []string {
	// Hugging Face ignore_merges emits a whole pre-tokenized piece directly
	// when it already has a vocabulary ID; otherwise ranked BPE still runs.
	if t.ignoreMerges {
		if _, found := t.vocab[word]; found {
			return []string{word}
		}
	}
	if t.rankBPE {
		return tokenizer.MergeBPE(strings.Split(word, ""), func(left, right string) (int, bool) {
			rank, ok := t.vocab[left+right]
			return rank, ok
		})
	}
	return tokenizer.MergeBPE(strings.Split(word, ""), func(left, right string) (int, bool) {
		rank, ok := t.mergeRank[left+" "+right]
		return rank, ok
	})
}

// gpt2Pretokenize: hand-written scanner reproducing the GPT-2/Qwen2 regex
// alternation (Go RE2 cannot express the trailing-space lookahead).
func gpt2Pretokenize(s string) []string {
	runes := []rune(s)
	var out []string
	i := 0
	n := len(runes)
	isL := func(r rune) bool { return unicode.IsLetter(r) }
	isN := func(r rune) bool { return unicode.IsNumber(r) }
	isSpace := func(r rune) bool { return unicode.IsSpace(r) }
	for i < n {
		if runes[i] == '\'' && i+1 < n {
			if m := matchContraction(runes, i); m > 0 {
				out = append(out, string(runes[i:i+m]))
				i += m
				continue
			}
		}
		if j := matchOptPrefixThenClass(runes, i, isL); j > i {
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}
		if isN(runes[i]) {
			out = append(out, string(runes[i:i+1]))
			i++
			continue
		}
		if j := matchPunct(runes, i, isL, isN, isSpace); j > i {
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}
		if isSpace(runes[i]) {
			j := i
			for j < n && isSpace(runes[j]) {
				j++
			}
			if j < n && j-1 > i {
				nxt := runes[j]
				if isL(nxt) || (!isSpace(nxt) && !isN(nxt)) {
					out = append(out, string(runes[i:j-1]))
					i = j - 1
					continue
				}
			}
			out = append(out, string(runes[i:j]))
			i = j
			continue
		}
		out = append(out, string(runes[i:i+1]))
		i++
	}
	return out
}

func matchContraction(r []rune, i int) int {
	rest := strings.ToLower(string(r[i:min(i+3, len(r))]))
	for _, c := range []string{"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"} {
		if strings.HasPrefix(rest, c) {
			return len(c)
		}
	}
	return 0
}

func matchOptPrefixThenClass(r []rune, i int, cls func(rune) bool) int {
	n := len(r)
	j := i
	if j < n && r[j] != '\r' && r[j] != '\n' && !unicode.IsLetter(r[j]) && !unicode.IsNumber(r[j]) {
		if j+1 < n && cls(r[j+1]) {
			j++
		} else {
			return i
		}
	}
	if j >= n || !cls(r[j]) {
		return i
	}
	for j < n && cls(r[j]) {
		j++
	}
	return j
}

func matchPunct(r []rune, i int, isL, isN, isSpace func(rune) bool) int {
	n := len(r)
	j := i
	start := i
	if j < n && r[j] == ' ' {
		if j+1 < n && !isSpace(r[j+1]) && !isL(r[j+1]) && !isN(r[j+1]) {
			j++
		} else {
			return i
		}
	}
	k := j
	for k < n && !isSpace(r[k]) && !isL(r[k]) && !isN(r[k]) {
		k++
	}
	if k == j {
		return start
	}
	for k < n && (r[k] == '\r' || r[k] == '\n') {
		k++
	}
	return k
}
