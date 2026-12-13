package overgodb

import (
	"fmt"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestQueryScansProportionalToItsPage holds a document read to its own
// schema and page. One schema's documents are interleaved, commit by commit,
// with many more of another schema. The read's candidates are exactly the
// queried schema's records, however much else the store holds. Paging by
// cursor, oldest-first and newest-first, returns every document exactly
// once in commit order, truncating only while more remain. The explicit
// census counts them all.
func TestQueryScansProportionalToItsPage(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	contract := func(schema string) artifact.DocumentContract {
		return artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/json", Schema: schema}
	}
	queried, other := contract("test/paged/v1"), contract("test/crowd/v1")
	document := func(c artifact.DocumentContract, body string) artifact.Content {
		data := fmt.Appendf(nil, "{%q:%q}", c.Schema, body)
		id := testcheck.Must(artifact.IdentifyBytes(c.Kind, data))(t)
		return artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: c.MediaType, Schema: c.Schema}, Data: data}
	}
	const pagedCount, crowdPerCommit = 7, 20
	var want []artifact.ID
	for commit := range pagedCount {
		batch := artifact.Batch{Key: fmt.Sprintf("paged/%d", commit)}
		for index := range crowdPerCommit {
			batch.Contents = append(batch.Contents, document(other, fmt.Sprintf("%d-%d", commit, index)))
		}
		paged := document(queried, fmt.Sprint(commit))
		batch.Contents = append(batch.Contents, paged)
		want = append(want, paged.Descriptor.ID)
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
	}
	store.mu.RLock()
	candidates := len(store.state.artifacts.documentPositions([]artifact.DocumentContract{queried}))
	store.mu.RUnlock()
	if candidates != pagedCount {
		t.Fatalf("the read's candidates are %d records, want the queried schema's %d of %d", candidates, pagedCount, pagedCount*(crowdPerCommit+1))
	}
	for _, order := range []DocumentOrder{DocumentOldestFirst, DocumentNewestFirst} {
		query := DocumentQuery{Contracts: []artifact.DocumentContract{queried}, Order: order, MaxResults: 3}
		var got []artifact.ID
		for pages := 0; ; pages++ {
			var page []artifact.ID
			result, err := store.VisitDocuments(t.Context(), query, func(view DocumentView) error {
				page = append(page, view.Content.Descriptor.ID)
				return nil
			})
			if err != nil || len(page) > query.MaxResults || pages > pagedCount {
				t.Fatalf("order %v page %d = %v, %v", order, pages, page, err)
			}
			got = append(got, page...)
			if !result.Truncated {
				break
			}
			query.Cursor = result.Next
		}
		expected := slices.Clone(want)
		if order == DocumentNewestFirst {
			slices.Reverse(expected)
		}
		if !slices.Equal(got, expected) {
			t.Fatalf("order %v paged %v, want %v", order, got, expected)
		}
	}
	count, err := store.ReadAtHead().CountDocuments(t.Context(), DocumentQuery{Contracts: []artifact.DocumentContract{queried}, Order: DocumentOldestFirst})
	if err != nil || count != pagedCount {
		t.Fatalf("census = %d, %v; want %d", count, err, pagedCount)
	}
}

// TestAliasPrefixReadScansItsOwnNames holds a read an alias prefix selects
// to the documents its names bind. A few documents named under the prefix
// stand among many more of the same schema, each bound under another prefix.
// The read's candidates are exactly the named documents, however many the
// schema holds. Paging by cursor, both orders, returns each once in commit
// order, and the census counts them. A read bound before a name moved still
// sees the document the name bound at its head; a read after sees the move.
func TestAliasPrefixReadScansItsOwnNames(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	contract := []artifact.DocumentContract{{Kind: artifact.KindEvidence, MediaType: "application/json", Schema: "test/named/v1"}}
	document := func(body string) artifact.Content {
		data := fmt.Appendf(nil, "{\"body\":%q}", body)
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindEvidence, data))(t)
		return artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: contract[0].MediaType, Schema: contract[0].Schema}, Data: data}
	}
	commit := func(key string, content artifact.Content, alias artifact.AliasBinding) {
		_, err := store.Commit(t.Context(), artifact.Batch{Key: key, Contents: []artifact.Content{content}, Aliases: []artifact.AliasBinding{alias}})
		testcheck.NoError(t, err)
	}
	const crowd, every = 30, 10
	var named []artifact.ID
	for index := range crowd {
		other := document(fmt.Sprint("crowd ", index))
		commit(fmt.Sprint("crowd/", index), other, artifact.AliasBinding{Name: fmt.Sprint("crowd/", index), Target: other.Descriptor.ID})
		if index%every == every/2 {
			mine := document(fmt.Sprint("mine ", index))
			commit(fmt.Sprint("mine/", index), mine, artifact.AliasBinding{Name: fmt.Sprint("mine/", len(named)), Target: mine.Descriptor.ID})
			named = append(named, mine.Descriptor.ID)
		}
	}
	prefixes := []string{"mine/"}
	store.mu.RLock()
	candidates := len(store.state.documentWindow(contract, store.state.aliasesByTarget(prefixes)))
	schema := len(store.state.artifacts.documentPositions(contract))
	store.mu.RUnlock()
	if candidates != len(named) {
		t.Fatalf("the read's candidates are %d records, want its %d names' documents of the schema's %d", candidates, len(named), schema)
	}
	read := func(at *HeadRead, order DocumentOrder) []artifact.ID {
		query := DocumentQuery{Contracts: contract, AliasPrefixes: prefixes, Order: order, MaxResults: 1}
		var got []artifact.ID
		for pages := 0; ; pages++ {
			result, err := at.VisitDocuments(t.Context(), query, func(view DocumentView) error {
				got = append(got, view.Content.Descriptor.ID)
				return nil
			})
			if err != nil || pages > crowd {
				t.Fatalf("order %v page %d: %v", order, pages, err)
			}
			if !result.Truncated {
				return got
			}
			query.Cursor = result.Next
		}
	}
	check := func(at *HeadRead, want []artifact.ID) {
		t.Helper()
		newest := slices.Clone(want)
		slices.Reverse(newest)
		oldest, latest := read(at, DocumentOldestFirst), read(at, DocumentNewestFirst)
		count, err := at.CountDocuments(t.Context(), DocumentQuery{Contracts: contract, AliasPrefixes: prefixes, Order: DocumentOldestFirst})
		if !slices.Equal(oldest, want) || !slices.Equal(latest, newest) || err != nil || count != len(want) {
			t.Fatalf("pages %v and %v, census %d (%v); want %v", oldest, latest, count, err, want)
		}
	}
	before := store.ReadAtHead()
	check(before, named)
	moved := document("moved")
	commit("moved", moved, artifact.AliasMove("mine/0", moved.Descriptor.ID, named[0]))
	check(before, named)
	check(store.ReadAtHead(), append(slices.Clone(named[1:]), moved.Descriptor.ID))
}
