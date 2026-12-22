package latentimage

import (
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"os"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/dataroot/readnotes"
	tokens "overgo/internal/tokenizer"
)

// fluxDevTokens follows FluxCLIPEmbedder in stable-diffusion.cpp 532d2c15c4.
// Its two vocabularies are the unmodified arrays in src/tokenizers/vocab/{clip_merges,t5}.hpp.
func fluxDevTokens(clipVocab, t5Vocab, prompt string) ([]int32, []int32, error) {
	if !utf8.ValidString(prompt) {
		return nil, nil, errors.New("latent image: FLUX prompt is not valid UTF-8")
	}
	// The pinned attention parser restarts its search at each capital B.
	// Even the suffix of DAYBREAK starts a weighted span there.
	for rest := prompt; ; {
		_, tail, found := strings.Cut(rest, "BREAK")
		if !found {
			break
		}
		if tail == "" || !isWordByte(tail[0]) {
			return nil, nil, errors.New("latent image: FLUX requires a single unweighted prompt")
		}
		rest = tail
	}
	parts := zImageSpans(prompt)
	if len(parts) > 1 || len(parts) == 1 && parts[0].weight != unweighted {
		return nil, nil, errors.New("latent image: FLUX requires a single unweighted prompt")
	}
	plain := cleanText(parts)
	clip, err := fluxDevCLIP(clipVocab, plain)
	if err != nil {
		return nil, nil, err
	}
	t5, err := fluxDevT5(t5Vocab, plain)
	if err != nil {
		return nil, nil, err
	}
	return clip, t5, nil
}

// fluxDevParts splits out each encoder's literal special tokens before word segmentation.
func fluxDevParts(text string, special map[string]int32) iter.Seq2[string, int32] {
	return func(yield func(string, int32) bool) {
		for text != "" {
			at, token := len(text), ""
			for literal := range special {
				if i := strings.Index(text, literal); i >= 0 && i < at {
					at, token = i, literal
				}
			}
			if at > 0 && !yield(text[:at], -1) {
				return
			}
			if token != "" && !yield(token, special[token]) {
				return
			}
			text = text[at+len(token):]
		}
	}
}

func fluxDevVocab(path, digest string) ([]byte, error) {
	data, err := os.ReadFile(readnotes.Path(path))
	if err != nil {
		return nil, err
	}
	if artifact.SHA256Hex(data) != digest {
		return nil, fmt.Errorf("latent image: %s differs from the pinned FLUX vocabulary", path)
	}
	return data, nil
}

func fluxDevCLIP(path, prompt string) ([]int32, error) {
	data, err := fluxDevVocab(path, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a")
	if err != nil {
		return nil, err
	}

	// CLIP assigns the visible byte alphabet first, then the remaining bytes
	// from U+0100. Each byte also has an end-of-word entry 256 rows later.
	const suffix = "</w>"
	const bos, eos = 49406, 49407
	var alphabet [256]string
	vocab := make(map[string]int32, bos)
	add := func(b int, r rune) {
		word := string(r)
		alphabet[b] = word
		id := int32(len(vocab) / 2)
		vocab[word], vocab[word+suffix] = id, id+256
	}
	for b := range alphabet {
		if b >= '!' && b <= '~' || b >= 161 && b <= 172 || b >= 174 {
			add(b, rune(b))
		}
	}
	next := rune(256)
	for b, word := range alphabet {
		if word == "" {
			add(b, next)
			next++
		}
	}
	_, merges, _ := strings.Cut(string(data), "\n")
	ranks := make(map[[2]string]int, bos-len(vocab))
	for line := range strings.Lines(merges) {
		left, right, _ := strings.Cut(strings.TrimSuffix(line, "\n"), " ")
		ranks[[2]string{left, right}] = len(ranks)
		vocab[left+right] = int32(len(vocab))
	}
	rank := func(left, right string) (int, bool) {
		r, ok := ranks[[2]string{left, right}]
		return r, ok
	}
	ids := []int32{bos}
	encode := func(word string) {
		symbols := make([]string, len(word))
		for i := range len(word) {
			symbols[i] = alphabet[word[i]]
		}
		symbols[len(symbols)-1] += suffix
		for _, piece := range tokens.MergeBPE(symbols, rank) {
			ids = append(ids, vocab[piece])
		}
	}

	// CLIP uses GPT-2 contractions and character classes, omits spaces,
	// matches numbers one rune at a time, and lowercases only ASCII bytes.
	split, _, err := tokens.CompileBPESplit(tokens.BPEPatternGPT2)
	if err != nil {
		return nil, err
	}
	prompt = strings.Map(func(r rune) rune {
		if r >= 'A' && r <= 'Z' {
			return r + 'a' - 'A'
		}
		return r
	}, prompt)
	for part, id := range fluxDevParts(prompt, map[string]int32{"<|startoftext|>": bos, "<|endoftext|>": eos}) {
		if id >= 0 {
			ids = append(ids, id)
			continue
		}
		for field := range strings.FieldsSeq(part) {
			for _, word := range split(field) {
				first, _ := utf8.DecodeRuneInString(word)
				if unicode.IsNumber(first) {
					for _, digit := range word {
						encode(string(digit))
					}
				} else {
					encode(word)
				}
			}
		}
	}
	if len(ids) >= 77 {
		return nil, errors.New("latent image: FLUX prompt exceeds one CLIP segment")
	}
	for len(ids) < 77 {
		ids = append(ids, eos)
	}
	return ids, nil
}

type fluxDevPiece struct {
	id    int32
	score float32
}

type fluxDevUnigram struct {
	pieces  map[string]fluxDevPiece
	longest int
	unknown fluxDevPiece
}

func fluxDevT5(path, prompt string) ([]int32, error) {
	data, err := fluxDevVocab(path, "3166cd247de723aaa827b0c868b201d2b56f48a9cee0f5c4781a6afb1b32994e")
	if err != nil {
		return nil, err
	}
	var file struct {
		Model struct{ Vocab [][2]any }
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return nil, err
	}
	table := fluxDevUnigram{pieces: make(map[string]fluxDevPiece, len(file.Model.Vocab))}
	var lowest float32
	for id, pair := range file.Model.Vocab {
		word, score := pair[0].(string), float32(pair[1].(float64))
		table.pieces[word] = fluxDevPiece{int32(id), score}
		table.longest = max(table.longest, len(word))
		lowest = min(lowest, score)
	}
	table.unknown = fluxDevPiece{2, lowest - 10}
	var ids []int32
	for part, id := range fluxDevParts(prompt, map[string]int32{"<pad>": 0, "</s>": 1, "<unk>": 2}) {
		if id >= 0 {
			ids = append(ids, id)
			continue
		}
		// Metaspace collapses runs of literal spaces, retains one leading
		// space before the first word and drops the trailing delimiter.
		var text strings.Builder
		text.WriteString("▁")
		space := false
		for _, r := range part {
			if r == ' ' {
				space = true
				continue
			}
			if space {
				text.WriteString("▁")
				space = false
			}
			text.WriteRune(r)
		}
		ids = table.appendPieces(ids, text.String())
	}
	if len(ids) >= 256 {
		return nil, errors.New("latent image: FLUX prompt exceeds one T5 segment")
	}
	padded := make([]int32, 256)
	copy(padded, ids)
	padded[len(ids)] = 1
	return padded, nil
}

// appendPieces follows T5UniGramTokenizer::EncodeOptimized. The shared Unigram
// adds scores in float64. Rounding each addition to float32 changes which path
// wins for "a photo of 77777", and this model scores each unknown rune separately.
func (t fluxDevUnigram) appendPieces(ids []int32, text string) []int32 {
	type step struct {
		from  int
		id    int32
		score float32
	}
	best := make([]step, len(text)+1)
	for i := range best {
		best[i].from = -1
	}
	for start := range text {
		_, width := utf8.DecodeRuneInString(text[start:])
		for end := start + width; end <= min(len(text), start+t.longest); end++ {
			piece, ok := t.pieces[text[start:end]]
			if !ok {
				if end != start+width {
					continue
				}
				piece = t.unknown
			}
			score := best[start].score + piece.score
			if best[end].from < 0 || score > best[end].score {
				best[end] = step{start, piece.id, score}
			}
		}
	}
	base := len(ids)
	for end := len(text); end > 0; end = best[end].from {
		ids = append(ids, best[end].id)
	}
	slices.Reverse(ids[base:])
	return ids
}
