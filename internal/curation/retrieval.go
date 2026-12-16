package curation

import (
	"fmt"
	"math"

	"overgo/internal/dataset"
)

// retrievalView fits both searches on one membership. Filtering the results of a global BM25 search would
// still let sealed turns alter the document count, average length and document frequencies.
type retrievalView struct {
	words   *lexicalIndex
	meaning map[string][][]float32
}

func (run *nearRun) retrievalView(view dataset.Membership) (retrievalView, error) {
	if err := view.ValidateIdentity(); err != nil {
		return retrievalView{}, err
	}
	index := retrievalView{words: newLexicalIndex(), meaning: map[string][][]float32{}}
	units := make([]lexicalUnit, 0, len(view.Records))
	for _, record := range view.Records {
		id := record.ID
		conversation, found := run.conversations[id]
		if !found {
			return retrievalView{}, fmt.Errorf("dataset: missing retrieval record %s", id)
		}
		unit := lexicalUnit{id: id}
		for _, turn := range conversation.turns {
			if turn.kind == dataset.TurnText && (turn.role == dataset.RoleUser || turn.role == dataset.RoleAssistant) {
				unit.texts = append(unit.texts, turn.text)
			}
		}
		units = append(units, unit)
		if vectors := run.turnVectors(id, dataset.RoleUser); len(vectors) > 0 {
			index.meaning[id] = vectors
		}
	}
	index.words.pass(units, true)
	return index, nil
}

func (index retrievalView) scores(text string, vector []float32, settings lexicalSettings) map[string]map[string]float64 {
	words := index.words.scores(proseTokens(text), settings)
	for id, score := range words {
		words[id] = roundDecimals(score)
	}
	meaning := make(map[string]float64, len(index.meaning))
	for id, turns := range index.meaning {
		best := math.Inf(-1)
		for _, v := range turns {
			best = max(best, dot(v, vector))
		}
		meaning[id] = roundDecimals(best)
	}
	return map[string]map[string]float64{"words": words, "meaning": meaning}
}
