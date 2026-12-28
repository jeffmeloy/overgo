package curation

import (
	"fmt"
	"maps"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/embedding"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// The former per-query repair path, including its positional tie break.
// Keep the original k1 and b independent of today's profile.
func perCallRanking(documents map[string][]string, query []string) []LexicalHit {
	index := newLexicalIndex()
	for name, terms := range documents {
		index.hold(name, "", terms)
	}
	scores := index.scores(query, lexicalSettings{k1: 1.2, b: 0.75})
	names := slices.Sorted(maps.Keys(scores))
	ranked := make([]embedding.Neighbour, len(names))
	for i, name := range names {
		ranked[i] = embedding.Neighbour{Position: i, Score: scores[name]}
	}
	slices.SortFunc(ranked, embedding.RankNeighbours)
	hits := make([]LexicalHit, len(ranked))
	for i, hit := range ranked {
		hits[i] = LexicalHit{names[hit.Position], hit.Score}
	}
	return hits
}

func TestHeldLexicalIndexRanksAsThePerCallOne(t *testing.T) {
	t.Run("admitted documents", func(t *testing.T) {
		docs := map[string]string{"z": "lane commit", "a": "lane commit", "b": "commit commit worker", "empty": ""}
		held := NewLexicalIndex(strings.Fields)
		check := func() {
			t.Helper()
			held.Fit(docs)
			tokens := map[string][]string{}
			for name, text := range docs {
				tokens[name] = strings.Fields(text)
			}
			writes := maps.Clone(held.words.writes)
			for _, query := range []string{"lane", "commit worker commit", "worker commit", "absent", "", "lane"} {
				terms := strings.Fields(query)
				if got, want := held.Rank(terms), perCallRanking(tokens, terms); !reflect.DeepEqual(got, want) {
					t.Fatalf("%q: %+v, want %+v", query, got, want)
				}
			}
			held.Fit(docs)
			if !maps.Equal(writes, held.words.writes) {
				t.Fatal("unchanged fit rewrote postings")
			}
		}
		check()
		if hits := held.Rank([]string{"lane"}); len(hits) != 2 || hits[0].Name != "a" || hits[0].Score != hits[1].Score {
			t.Fatalf("tie: %+v", hits)
		}
		delete(docs, "b")
		docs["z"] = "worker"
		check()
		if held.words.writes["a"] != 2 {
			t.Fatal("changed membership reindexed an unchanged document")
		}
		clear(docs)
		check()
	})
	t.Run("corpus and query replay", testDocumentSearch)
}

func testDocumentSearch(t *testing.T) {
	ctx := t.Context()
	path := filepath.Join(t.TempDir(), "store")
	db := testcheck.Must(overgodb.Create(path))(t)
	media := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "audio/L16", Schema: "test/pcm/v1"}.ContentBytes([]byte{0, 1, 0, 2, 0, 3}))(t)
	testcheck.Must(artifact.CommitBatch(ctx, db, artifact.Batch{Key: "samples", Contents: []artifact.Content{media}}))(t)
	docs := []dataset.SearchDocument{
		{Name: "b", Title: "Budget", Media: media.Descriptor.ID, Samples: 3, Passages: []dataset.Passage{{Label: "abstract", Text: "Annual review", Start: 1, End: 3}}},
		{Name: "a", Title: "Budget", Passages: []dataset.Passage{{Label: "caption", Text: "Annual review", Page: 2}}},
	}
	request := SearchRequest{Documents: docs, Queries: []string{"ANNUAL", "absent", "budget", "caption", "ANNUAL"}}
	first := testcheck.Must(SearchDocuments(ctx, db, request))(t)
	head, _ := db.Head()
	testcheck.NoError(t, db.Close())
	store := overgodbtest.Open(t, path)
	replay := SearchRequest{Corpus: first.Corpus, Index: first.Index, Queries: request.Queries}
	again := testcheck.Must(SearchDocuments(ctx, store, replay))(t)
	slices.Reverse(docs)
	repeated := testcheck.Must(SearchDocuments(ctx, store, request))(t)
	if after, _ := store.Head(); head != after || !reflect.DeepEqual(first, again) || !reflect.DeepEqual(first, repeated) {
		t.Fatalf("replay changed report or store: %+v / %+v / %+v", first, again, repeated)
	}
	var read []dataset.SearchDocument
	testcheck.NoError(t, dataset.ReadSearchCorpus(ctx, store, first.Corpus, func(d dataset.SearchDocument) error { read = append(read, d); return nil }))
	if !reflect.DeepEqual(docs, read) {
		t.Fatalf("changed source locations: %+v", read)
	}
	saved := testcheck.Must(artifact.RequireJSON[SearchReport](ctx, store, searchRanksContract, first.Receipt))(t)
	saved.Receipt = first.Receipt
	if !reflect.DeepEqual(saved, first) || len(saved.Ranks) != len(request.Queries) {
		t.Fatalf("incomplete ranks: %+v", saved)
	}
	for i, row := range saved.Ranks {
		want := perCallRanking(map[string][]string{"a": {"budget", "annual", "review"}, "b": {"budget", "annual", "review"}}, strings.Fields(strings.ToLower(request.Queries[i])))
		if row.Query != request.Queries[i] || !reflect.DeepEqual(row.Hits, want) {
			t.Fatalf("query %d: %+v, want %+v", i, row, want)
		}
	}
	version, found, err := dataset.Load(ctx, store, first.Corpus)
	testcheck.NoError(t, err)
	if !found || len(version.Assets) != len(docs) {
		t.Fatal("lost membership")
	}
	for _, edge := range []artifact.Lineage{
		{Child: first.Receipt, Parent: first.Index, Relation: artifact.RelationDependsOn},
		{Child: first.Index, Parent: first.Corpus, Relation: artifact.RelationDependsOn},
		{Child: first.Corpus, Parent: version.Assets[1].Artifact, Relation: artifact.RelationContains},
		{Child: version.Assets[1].Artifact, Parent: media.Descriptor.ID, Relation: artifact.RelationDependsOn},
	} {
		if parents := testcheck.Must(store.Parents(ctx, edge.Child))(t); !slices.Contains(parents, edge) {
			t.Fatalf("missing provenance %+v in %+v", edge, parents)
		}
	}
	docs[0].Passages[0].Page++
	moved := testcheck.Must(SearchDocuments(ctx, store, request))(t)
	if moved.Corpus == first.Corpus || moved.Index == first.Index || !reflect.DeepEqual(moved.Ranks, first.Ranks) {
		t.Fatal("a page move must change identity and preserve scores")
	}
	refuse := func(r SearchRequest, reason string) {
		t.Helper()
		head, _ := store.Head()
		_, err := SearchDocuments(ctx, store, r)
		if after, _ := store.Head(); err == nil || !strings.Contains(err.Error(), reason) || after != head {
			t.Fatalf("expected rejection %q without a write, got %v", reason, err)
		}
	}
	stale := replay
	stale.Corpus = moved.Corpus
	refuse(stale, "stale lexical index")
	index := testcheck.Must(artifact.RequireJSON[documentIndex](ctx, store, searchIndexContract, first.Index))(t)
	if index.Profile.K1 != 1.2 || index.Profile.B != 0.75 || !strings.Contains(index.Profile.Reference, "9ef5fd0") ||
		!strings.Contains(index.Profile.Reference, "k1=0.9 b=0.4") || !strings.Contains(index.Profile.Reference, "Porter") || index.Profile.Analyzer == "" {
		t.Fatalf("lost search profile %+v", index.Profile)
	}
	index.Profile.Analyzer = "other"
	stale = replay
	stale.Index = testcheck.Must(publishSearch(ctx, store, searchIndexContract, index, first.Corpus))(t)
	refuse(stale, "stale lexical index")
	index.Profile = documentProfile()
	index.Postings["budget"]["b"]++
	stale.Index = testcheck.Must(publishSearch(ctx, store, searchIndexContract, index, first.Corpus))(t)
	refuse(stale, "stale lexical posting")
	docs[1].Passages[0].End++
	refuse(request, "invalid passage")
	docs[1].Passages[0].End--
	docs[1].Passages[0].Page = 1
	refuse(request, "invalid passage")
	docs[1].Passages[0].Page = 0
	docs[1].Media = testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("missing")))(t)
	refuse(request, "lineage parent is unknown")
	refuse(SearchRequest{Corpus: first.Corpus, Queries: request.Queries}, "requires both")
	refuse(SearchRequest{Index: first.Index, Documents: docs, Queries: request.Queries}, "documents or")
}

func BenchmarkRepeatedLexicalQueries(b *testing.B) {
	docs := map[string]string{}
	terms := map[string][]string{}
	for i := range 512 {
		name := fmt.Sprintf("doc-%d", i)
		docs[name] = fmt.Sprintf("worker test lane commit commit path%d group%d", i, i%16)
		terms[name] = strings.Fields(docs[name])
	}
	queries := [][]string{{"lane", "group1"}, {"path18"}, {"absent"}, {"group3", "group3", "group9"}}
	b.Run("per-call", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; b.Loop(); i++ {
			perCallRanking(terms, queries[i%len(queries)])
		}
	})
	held := NewLexicalIndex(strings.Fields)
	held.Fit(docs)
	b.Run("refit", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; b.Loop(); i++ {
			held.Fit(docs)
			held.Rank(queries[i%len(queries)])
		}
	})
	b.Run("held", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; b.Loop(); i++ {
			held.Rank(queries[i%len(queries)])
		}
	})
}
