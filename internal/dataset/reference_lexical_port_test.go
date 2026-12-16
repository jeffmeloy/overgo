package dataset

import (
	"cmp"
	"math"
	"slices"
	"strconv"
	"strings"
)

// rows are the lexical tables as dump rows (store.py lexical_state): lexical_doc, posting and term_df.
func (index *lexicalIndex) rows() map[string][]string {
	tables := map[string][]string{}
	for id, document := range index.documents {
		tables["lexical_doc"] = append(tables["lexical_doc"], dumpRow(map[string]any{"conv_id": id, "length": int64(document.length)}))
		for _, posting := range document.terms {
			tables["posting"] = append(tables["posting"], dumpRow(map[string]any{"conv_id": id, "term": posting.term, "tf": int64(posting.tf)}))
		}
	}
	for term, holders := range index.postings {
		tables["term_df"] = append(tables["term_df"], dumpRow(map[string]any{"df": int64(len(holders)), "term": term}))
	}
	for _, rows := range tables {
		slices.Sort(rows)
	}
	return tables
}

// lexicalPairs are the near-candidate stage's lexical pairs over the searched conversations (candidates.py
// lexical_pairs): a conversation's query is its settings.queryTerms terms of highest ln(N/df), ties by term; each other
// document's BM25 for it over its own gives a ratio; its settings.neighbours best others, ratio descending then id, at
// or above settings.floor are kept. A pair is keyed smaller id first and holds the larger of its two ratios.
func (index *lexicalIndex) lexicalPairs(searched []string, settings lexicalSettings) map[[2]string]float64 {
	found := map[[2]string]float64{}
	documents := float64(len(index.documents))
	for _, id := range searched {
		terms := slices.Clone(index.documents[id].terms)
		if len(terms) == 0 {
			continue
		}
		weight := func(posting lexicalTerm) float64 {
			return -math.Log(documents / float64(len(index.postings[posting.term])))
		}
		slices.SortFunc(terms, func(left, right lexicalTerm) int {
			return cmp.Or(cmp.Compare(weight(left), weight(right)), strings.Compare(left.term, right.term))
		})
		var query []string
		for _, posting := range terms[:min(settings.queryTerms, len(terms))] {
			query = append(query, posting.term)
		}
		scores := index.scores(query, settings)
		own := scores[id]
		if own <= 0 {
			continue
		}
		type ranked struct {
			other string
			ratio float64
		}
		var others []ranked
		for other, score := range scores {
			if other != id {
				others = append(others, ranked{other, score / own})
			}
		}
		slices.SortFunc(others, func(left, right ranked) int {
			return cmp.Or(cmp.Compare(right.ratio, left.ratio), strings.Compare(left.other, right.other))
		})
		for _, neighbour := range others[:min(settings.neighbours, len(others))] {
			if neighbour.ratio >= settings.floor {
				key := [2]string{min(id, neighbour.other), max(id, neighbour.other)}
				found[key] = max(found[key], neighbour.ratio)
			}
		}
	}
	return found
}

// lexicalCandidateRows are lexical pairs as the near_candidate columns they set: a, b and the ratio written with six
// decimals (candidates.py f"{ratio:.6f}").
func lexicalCandidateRows(pairs map[[2]string]float64) []string {
	var rows []string
	for key, ratio := range pairs {
		rows = append(rows, dumpRow(map[string]any{"a": key[0], "b": key[1], "lexical": strconv.FormatFloat(ratio, 'f', 6, 64)}))
	}
	slices.Sort(rows)
	return rows
}

// lexicalUnits are term-df's units for the exact stages' result (df.py units, store.py kept_clean_hashes): every
// conversation with neither dup_of nor prefix_of, with its clean hash and the texts of its cleaned user and assistant
// text turns.
func (exact referenceExact) lexicalUnits() []lexicalUnit {
	var units []lexicalUnit
	for id, conversation := range exact.conversations {
		if exact.dupOf[id] == "" && exact.prefixOf[id] == "" {
			units = append(units, conversationLexicalUnit(conversation))
		}
	}
	return units
}

// conversationLexicalUnit is a conversation's term-df unit.
func conversationLexicalUnit(conversation referenceConversation) lexicalUnit {
	unit := lexicalUnit{id: conversation.id, cleanHash: conversation.cleanHash}
	for _, turn := range conversation.cleaned {
		if turn.Kind == turnText && (turn.Role == "user" || turn.Role == "assistant") {
			unit.texts = append(unit.texts, turn.Text)
		}
	}
	return unit
}
