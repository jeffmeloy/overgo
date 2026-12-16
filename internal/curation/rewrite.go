package curation

import (
	"crypto/sha256"
	"encoding/hex"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

// combine_sharegpt 6dfb8ff6, rewrite/assemble.py hit_sentences and
// rewrite/deslop.py sentence_units. Identical sentences share attempts
// only when their preceding sentence within the turn also matches.
type rewriteUnit struct{ sentence, context string }
type rewriteUnits map[rewriteUnit]map[string]bool

func (units rewriteUnits) sentence(text []rune, spans []textSentence, at int) map[string]bool {
	prose := func(span textSentence) string {
		return strings.TrimFunc(string(text[span.start:span.end]), dataset.PythonIsSpace)
	}
	key := rewriteUnit{sentence: prose(spans[at])}
	for i := at - 1; i >= 0; i-- {
		if !spans[i].block {
			key.context = prose(spans[i])
			break
		}
	}
	if units[key] == nil {
		units[key] = map[string]bool{}
	}
	return units[key]
}

// digest hashes the sorted rewrite_unit dump. Only its count and digest
// cross the fit boundary into a development report.
func (units rewriteUnits) digest() (string, error) {
	rows := make([]string, 0, len(units))
	for key, phrases := range units {
		sentence, err := artifact.RecordTextHash(key.sentence)
		if err != nil {
			return "", err
		}
		context, err := artifact.RecordTextHash(key.context)
		if err != nil {
			return "", err
		}
		rows = append(rows, dumpRow(map[string]any{
			"sentence_hash": sentence, "context_hash": context,
			"phrases": string(canonicalJSON(slices.Sorted(maps.Keys(phrases)))),
		}))
	}
	slices.Sort(rows)
	h := sha256.New()
	for _, row := range rows {
		h.Write([]byte(row + "\n"))
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
