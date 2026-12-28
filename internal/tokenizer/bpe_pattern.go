package tokenizer

import (
	"cmp"
	"errors"
	"strings"
)

// Exact artifact expressions select shared native scanners. The RxBrain
// stages are partial matches and preserve unmatched spans as separate pieces.
// CompileBPESplit recognizes artifact syntax, not model names.
const (
	// BPEPatternGPT4O splits o200k words by case before the merge policy applies.
	BPEPatternGPT4O = `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	// BPEPatternGPT2 is the default byte-level split expression declared by HF.
	BPEPatternGPT2 = `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
	// BPEPatternQwen2 splits digits individually and groups adjacent letters.
	BPEPatternQwen2 = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	// BPEPatternQwen35 includes combining marks in the letter run.
	BPEPatternQwen35 = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	bpePatternLlama3 = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	// bpePatternNumberRuns is bpePatternLlama3 with number runs of any length.
	bpePatternNumberRuns = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	bpePatternRxNumber   = "\\p{N}{1,3}"
	rxCJKClass           = "一-龥぀-ゟ゠-ヿ"
	bpePatternRxCJK      = "[" + rxCJKClass + "]+"
	bpePatternRxUnicode  = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
	// BPEPatternKimi is the exact Split declaration used by Colibri's
	// tiktoken-derived Kimi tokenizer. It also selects its rank-vocabulary BPE.
	BPEPatternKimi = `[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
)

// CompileBPESplit returns an exact native scanner and whether its matches
// cover every input rune. Unknown expressions never acquire another scanner.
func CompileBPESplit(pattern string) (func(string) []string, bool, error) {
	switch pattern {
	case BPEPatternGPT4O:
		return preTokenizeGPT4O, true, nil
	case BPEPatternGPT2:
		return preTokenizeGPT2, true, nil
	case BPEPatternQwen35:
		return preTokenizeQwen35, true, nil
	case BPEPatternQwen2:
		return preTokenizeQwen2, true, nil
	case bpePatternLlama3:
		return preTokenizeLlama3, true, nil
	case bpePatternNumberRuns:
		return func(text string) []string { return preTokenizeLetterRuns(text, 0) }, true, nil
	case bpePatternRxNumber:
		return preTokenizeRxNumber, false, nil
	case bpePatternRxCJK:
		return preTokenizeRxCJK, false, nil
	case bpePatternRxUnicode:
		return preTokenizeRxUnicode, false, nil
	case BPEPatternKimi:
		return preTokenizeKimi, false, nil
	default:
		return nil, false, errors.New("unsupported BPE split expression")
	}
}

// LongestFirst orders texts longest first and those of one length by their bytes, the order literal matching tries
// overlapping candidates in.
func LongestFirst(left, right string) int {
	return cmp.Or(cmp.Compare(len(right), len(left)), strings.Compare(left, right))
}
