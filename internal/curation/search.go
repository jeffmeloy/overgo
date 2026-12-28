package curation

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
)

var (
	searchIndexContract = artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/lexical-index/v1"}
	searchRanksContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/lexical-ranks/v1"}
)

// SearchRequest supplies either new local documents or the exact pair of
// identities returned by a previous search. Duplicate queries are distinct
// observations, including when neither matches anything.
type SearchRequest struct {
	// Resolve plus Corpus is a read-only lookup, independent of ranking.
	Resolve   *dataset.PassageLocator  `json:"resolve,omitempty"`
	Documents []dataset.SearchDocument `json:"documents,omitempty"`
	Corpus    artifact.ID              `json:"corpus,omitzero"`
	Index     artifact.ID              `json:"index,omitzero"`
	Queries   []string                 `json:"queries"`
}

type QueryRanks struct {
	Query string       `json:"query"`
	Hits  []LexicalHit `json:"hits"`
}

type SearchReport struct {
	// Sources is keyed by hit name once across all queries. Within each
	// document, locations retain source order, including repeated labels.
	Sources  map[string][]dataset.PassageLocator `json:"sources,omitempty"`
	Resolved *dataset.Passage                    `json:"resolved,omitempty"`
	Corpus   artifact.ID                         `json:"corpus"`
	Index    artifact.ID                         `json:"index,omitzero"`
	Ranks    []QueryRanks                        `json:"ranks,omitzero"`
	Receipt  artifact.ID                         `json:"receipt,omitzero"`
}

type lexicalProfile struct {
	Analyzer  string  `json:"analyzer"`
	K1        float64 `json:"k1"`
	B         float64 `json:"b"`
	Reference string  `json:"reference"`
}

func documentProfile() lexicalProfile {
	settings := referenceCandidates.lexical
	return lexicalProfile{
		Analyzer: "overgo/proseTokens/v1 (title and passage text, distinct query terms)",
		K1:       settings.k1, B: settings.b,
		// DR-Tulu2's Python 3.12 image pins LiteRegistry. Its LuceneBM25 opens
		// LuceneSearcher without setters. SimpleSearcher supplies SearchCollection.Args
		// to BM25Similarity, overriding Lucene's no-argument 1.2 and 0.75.
		Reference: "DR-Tulu2 9ef5fd0, LiteRegistry 1.0.63, Pyserini 2.3.0, Anserini 2.2.0. BM25 k1=0.9 b=0.4 over document text. DefaultEnglishAnalyzer uses StandardTokenizer, English possessives, lowercase, English stop words and Porter stemming.",
	}
}

type documentIndex struct {
	Corpus   artifact.ID               `json:"corpus"`
	Profile  lexicalProfile            `json:"profile"`
	Postings map[string]map[string]int `json:"postings"`
}

// SearchDocuments fits once, or opens an index by digest and checks it
// against the requested corpus before scoring the first query.
func SearchDocuments(ctx context.Context, store artifact.Repository, request SearchRequest) (SearchReport, error) {
	if request.Resolve != nil {
		if len(request.Queries) != 0 || request.Index.Valid() || len(request.Documents) != 0 || !request.Corpus.Valid() {
			return SearchReport{}, errors.New("curation: resolve needs only a corpus and a passage locator")
		}
		p, err := dataset.ResolvePassage(ctx, store, request.Corpus, *request.Resolve)
		if err != nil {
			return SearchReport{}, err
		}
		return SearchReport{Corpus: request.Corpus, Resolved: &p}, nil
	}
	if len(request.Queries) == 0 {
		return SearchReport{}, errors.New("curation: missing search queries")
	}
	terms := make([][]string, len(request.Queries))
	wanted := map[string]bool{}
	for i, query := range request.Queries {
		if !utf8.ValidString(query) {
			return SearchReport{}, errors.New("curation: invalid query text")
		}
		terms[i] = proseTokens(query)
		for _, term := range terms[i] {
			wanted[term] = true
		}
	}
	report := SearchReport{Corpus: request.Corpus, Index: request.Index}
	if len(request.Documents) != 0 {
		if report.Corpus.Valid() || report.Index.Valid() {
			return SearchReport{}, errors.New("curation: supply documents or a corpus and index pair")
		}
		id, err := dataset.PublishSearchCorpus(ctx, store, request.Documents)
		if err != nil {
			return SearchReport{}, err
		}
		report.Corpus = id
	} else if !report.Corpus.Valid() || !report.Index.Valid() {
		return SearchReport{}, errors.New("curation: replay requires both corpus and index identities")
	}
	index, err := openDocuments(ctx, store, report.Corpus, report.Index, func(asset dataset.Asset, doc dataset.SearchDocument, tokens []string) {
		if slices.ContainsFunc(tokens, func(term string) bool { return wanted[term] }) {
			if report.Sources == nil {
				report.Sources = make(map[string][]dataset.PassageLocator)
			}
			locs := make([]dataset.PassageLocator, len(doc.Passages))
			for i, p := range doc.Passages {
				locs[i] = asset.Locate(i+1, p)
			}
			report.Sources[doc.Name] = locs
		}
	})
	if err != nil {
		return SearchReport{}, err
	}
	if !report.Index.Valid() {
		record := documentIndex{report.Corpus, documentProfile(), index.words.postings}
		id, err := publishSearch(ctx, store, searchIndexContract, record, report.Corpus)
		if err != nil {
			return SearchReport{}, err
		}
		report.Index = id
	}
	for i, query := range request.Queries {
		if err := ctx.Err(); err != nil {
			return SearchReport{}, err
		}
		report.Ranks = append(report.Ranks, QueryRanks{query, index.Rank(terms[i])})
	}
	id, err := publishSearch(ctx, store, searchRanksContract, report, report.Index)
	if err != nil {
		return SearchReport{}, err
	}
	report.Receipt = id
	return report, nil
}

// OpenDocumentSearch verifies the saved postings once. A reader can retain
// the corresponding revisions and rank further queries without writing receipts.
func OpenDocumentSearch(ctx context.Context, store artifact.Reader, corpus, saved artifact.ID, visit func(dataset.Asset, dataset.SearchDocument)) (func(string) []LexicalHit, error) {
	if !saved.Valid() || visit == nil {
		return nil, errors.New("curation: missing saved index or document reader")
	}
	index, err := openDocuments(ctx, store, corpus, saved, func(a dataset.Asset, d dataset.SearchDocument, _ []string) { visit(a, d) })
	if err != nil {
		return nil, err
	}
	return func(query string) []LexicalHit { return index.Rank(proseTokens(query)) }, nil
}

// SearchPassage uses the index analyzer to select the first matching
// passage. A title-only hit opens at the start of the document.
func SearchPassage(d dataset.SearchDocument, query string) int {
	terms := termCounts(proseTokens(query))
	for i, p := range d.Passages {
		for _, token := range proseTokens(p.Text) {
			if terms[token] != 0 {
				return i + 1
			}
		}
	}
	return 1
}

// A replay checks every term count against its source and counts all rows
// to reject extra postings too. Only one document's tokens are live at once.
// Labels, locators and media never contribute words.
func openDocuments(ctx context.Context, store artifact.Reader, corpus, id artifact.ID, visit func(dataset.Asset, dataset.SearchDocument, []string)) (*LexicalIndex, error) {
	index := NewLexicalIndex(proseTokens)
	replay := id.Valid()
	words := index.words
	var remaining int
	if replay {
		saved, err := artifact.RequireJSON[documentIndex](ctx, store, searchIndexContract, id)
		if err != nil {
			return nil, err
		}
		if saved.Corpus != corpus || saved.Profile != documentProfile() {
			return nil, errors.New("curation: stale lexical index corpus or profile")
		}
		words.postings = saved.Postings
		for _, holders := range words.postings {
			if len(holders) == 0 {
				return nil, errors.New("curation: empty lexical posting")
			}
			remaining += len(holders)
		}
	}
	err := dataset.ReadSearchCorpus(ctx, store, corpus, func(asset dataset.Asset, doc dataset.SearchDocument) error {
		tokens := words.analyze(doc.Title)
		for _, passage := range doc.Passages {
			tokens = append(tokens, words.analyze(passage.Text)...)
		}
		visit(asset, doc, tokens)
		if !replay {
			words.hold(doc.Name, "", tokens)
			return nil
		}
		for term, count := range termCounts(tokens) {
			if words.postings[term][doc.Name] != count {
				return fmt.Errorf("curation: stale lexical posting for %q", doc.Name)
			}
			remaining--
		}
		words.documents[doc.Name] = lexicalDocument{length: len(tokens)}
		words.totalLength += len(tokens)
		return nil
	})
	if err != nil {
		return nil, err
	}
	if remaining != 0 {
		return nil, errors.New("curation: extra lexical postings")
	}
	return index, nil
}

func publishSearch(ctx context.Context, store artifact.Repository, contract artifact.DocumentContract, value any, parent artifact.ID) (artifact.ID, error) {
	content, err := artifact.JSONContent(contract, value)
	if err != nil {
		return artifact.ID{}, err
	}
	id := content.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "curation/search/" + id.String(), Contents: []artifact.Content{content}, Lineage: artifact.DependencyLineage(id, parent)})
	return id, err
}
