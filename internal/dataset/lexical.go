package dataset

import (
	"maps"
	"math"
	"slices"
)

// The reference's lexical stage (combine_sharegpt lexical/df.py TermDf, lexical/bm25.py Index and the lexical half of
// dedup/candidates.py lexical_pairs, at the pin; SPEC §16 and §17): every kept conversation is a document of the prose
// tokens of its cleaned user and assistant text turns, its postings and length are held by conversation, and BM25
// reads the corpus statistics (document count, mean length, each term's document frequency) when it scores, so a
// change to any document moves every score.

// lexicalSettings are BM25's constants k1 and b and the near-candidate stage's lexical settings: the terms of a query,
// the neighbours kept per conversation and the ratio a pair reaches (candidates.py query_terms, neighbours and
// lexical_floor).
type lexicalSettings struct {
	k1, b, floor           float64
	queryTerms, neighbours int
}

// lexicalUnit is one unit of term-df (df.py units): a kept conversation, its clean hash (the unit's input hash) and the
// texts of its cleaned user and assistant text turns.
type lexicalUnit struct {
	id, cleanHash string
	texts         []string
}

// lexicalTerm is one posting of a document: a term and its count there.
type lexicalTerm struct {
	term string
	tf   int
}

// lexicalDocument is an indexed conversation: the clean hash it was indexed at, its length in tokens and its postings
// by term.
type lexicalDocument struct {
	cleanHash string
	length    int
	terms     []lexicalTerm
}

// lexicalIndex holds the lexical tables. A term's document frequency is the number of its postings and the document
// count is the number of documents, so neither can drift from the postings they count; totalLength is the sum of the
// documents' lengths. writes counts the posting rows inserted or deleted, by conversation.
type lexicalIndex struct {
	documents   map[string]lexicalDocument
	postings    map[string]map[string]int
	totalLength int
	writes      map[string]int
}

func newLexicalIndex() *lexicalIndex {
	return &lexicalIndex{documents: map[string]lexicalDocument{}, postings: map[string]map[string]int{}, writes: map[string]int{}}
}

// lexicalPass is what one pass did: the conversations whose postings it retracted and those it applied, each sorted.
// A conversation that changed is in both; every other is in neither, and none of its postings was written.
type lexicalPass struct {
	retracted, applied []string
}

// pass runs term-df over the units in order, as the stage runner runs a map stage (stage.py _run_map): a unit indexed
// at its clean hash is done and skipped; one indexed at another clean hash is retracted and applied again; a new one is
// applied. Only a complete pass knows the current set, so only it retracts the documents no unit named (vanished: a
// conversation deleted, edited into another or demoted to a duplicate or prefix); an interrupted pass leaves them.
func (index *lexicalIndex) pass(units []lexicalUnit, complete bool) lexicalPass {
	var done lexicalPass
	seen := map[string]bool{}
	for _, unit := range units {
		seen[unit.id] = true
		held, indexed := index.documents[unit.id]
		if indexed && held.cleanHash == unit.cleanHash {
			continue
		}
		if indexed {
			index.retract(unit.id)
			done.retracted = append(done.retracted, unit.id)
		}
		index.apply(unit)
		done.applied = append(done.applied, unit.id)
	}
	if complete {
		for _, id := range slices.Sorted(maps.Keys(index.documents)) {
			if !seen[id] {
				index.retract(id)
				done.retracted = append(done.retracted, id)
			}
		}
	}
	slices.Sort(done.retracted)
	slices.Sort(done.applied)
	return done
}

// apply indexes a unit (df.py process and apply): its prose tokens counted over its texts, its length their total.
func (index *lexicalIndex) apply(unit lexicalUnit) {
	counts := map[string]int{}
	document := lexicalDocument{cleanHash: unit.cleanHash}
	for _, text := range unit.texts {
		for _, token := range proseTokens(text) {
			counts[token]++
			document.length++
		}
	}
	for _, term := range slices.Sorted(maps.Keys(counts)) {
		document.terms = append(document.terms, lexicalTerm{term, counts[term]})
		if index.postings[term] == nil {
			index.postings[term] = map[string]int{}
		}
		index.postings[term][unit.id] = counts[term]
	}
	index.documents[unit.id] = document
	index.totalLength += document.length
	index.writes[unit.id] += len(document.terms)
}

// retract removes a document's postings (store.py remove_lexical_document); a term no other document holds goes.
func (index *lexicalIndex) retract(id string) {
	document := index.documents[id]
	for _, posting := range document.terms {
		delete(index.postings[posting.term], id)
		if len(index.postings[posting.term]) == 0 {
			delete(index.postings, posting.term)
		}
	}
	delete(index.documents, id)
	index.totalLength -= document.length
	index.writes[id] += len(document.terms)
}

// scores are the BM25 scores of every document holding a query term (bm25.py Index.scores), each the sum over the
// distinct terms in term order of idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl)) with
// idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)). Each operation is Python's, in its order, rounded to float64 on its own:
// the conversions keep the compiler from fusing a multiply and an add.
func (index *lexicalIndex) scores(terms []string, settings lexicalSettings) map[string]float64 {
	found := map[string]float64{}
	if len(index.documents) == 0 || index.totalLength == 0 {
		return found
	}
	k1, b := settings.k1, settings.b
	documents := len(index.documents)
	averageLength := float64(index.totalLength) / float64(documents)
	for _, term := range slices.Compact(slices.Sorted(slices.Values(terms))) {
		holders := index.postings[term]
		if len(holders) == 0 {
			continue
		}
		idf := math.Log(1 + (float64(documents-len(holders))+0.5)/(float64(len(holders))+0.5))
		for _, id := range slices.Sorted(maps.Keys(holders)) {
			tf := float64(holders[id])
			norm := float64(float64(1-b) + float64(b*float64(index.documents[id].length))/averageLength)
			found[id] = float64(found[id] + float64(float64(idf*tf)*float64(k1+1))/float64(tf+float64(k1*norm)))
		}
	}
	return found
}
