package overgodb

import (
	"context"
	"errors"
	"fmt"
	"io"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestAHeadReadAnswersAtItsHeadWhateverCommitsAfter binds a read to a head,
// then commits beside it a new document, an edge, a manifest, an alias move,
// a first binding, an alias removal and location events. Every read through
// the bound read answers as the store stood at its head, its document pages
// and its catalog queries, plans included, continue there by cursor as the
// store's own did at that head, and a read bound by that head's sequence
// answers the same, its document census too; a head the chain does not hold
// there is ErrUnknownHead.
func TestAHeadReadAnswersAtItsHeadWhateverCommitsAfter(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/json", Schema: "test/head-read/v1"}
	document := func(body string) artifact.Content {
		data := fmt.Appendf(nil, "{%q:%q}", "body", body)
		id := testcheck.Must(artifact.IdentifyBytes(contract.Kind, data))(t)
		return artifact.Content{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: contract.MediaType, Schema: contract.Schema}, Data: data}
	}
	first, second, third, later := document("first"), document("second"), document("third"), document("later")
	location := func(value string) artifact.Location {
		return artifact.Location{Artifact: first.Descriptor.ID, Kind: artifact.LocationRemote, Value: value}
	}
	commit := func(batch artifact.Batch) {
		t.Helper()
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
	}
	component := fixtureDescriptor(t, artifact.KindTensorSet, "head-read-weights")
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: component.ID}}))(t)
	model := testcheck.Must(manifest.Descriptor())(t)
	commit(artifact.Batch{
		Key: "head-read/before", Contents: []artifact.Content{first, second, third}, Artifacts: []artifact.Descriptor{component, model},
		Aliases: []artifact.AliasBinding{
			artifact.AliasMove("doc/moved", first.Descriptor.ID, artifact.ID{}),
			artifact.AliasMove("doc/second", second.Descriptor.ID, artifact.ID{}),
			artifact.AliasMove("doc/third", third.Descriptor.ID, artifact.ID{}),
		},
		Lineage:   []artifact.Lineage{{Child: second.Descriptor.ID, Parent: first.Descriptor.ID, Relation: artifact.RelationDerivedFrom}},
		Locations: []artifact.LocationEvent{{Location: location("remote://kept"), Action: artifact.LocationAdd}, {Location: location("remote://removed"), Action: artifact.LocationAdd}},
	})
	// pages lists the documents a reader selects by alias, two to a page,
	// with each page's head.
	pages := func(reader DocumentReader) [][]string {
		t.Helper()
		query := DocumentQuery{Contracts: []artifact.DocumentContract{contract}, AliasPrefixes: []string{"doc/"}, Order: DocumentNewestFirst, MaxResults: 2}
		var listed [][]string
		for {
			page := testcheck.Must(reader.VisitDocuments(t.Context(), query, func(view DocumentView) error {
				listed = append(listed, append([]string{view.Content.Descriptor.ID.String()}, view.Aliases...))
				return nil
			}))(t)
			listed = append(listed, []string{page.Head.String()})
			if page.Next == nil {
				return listed
			}
			query.Cursor = page.Next
		}
	}
	want := pages(store)
	if len(want) != 5 || !slices.ContainsFunc(want, func(row []string) bool { return slices.Equal(row, []string{first.Descriptor.ID.String(), "doc/moved"}) }) {
		t.Fatalf("the store's own pages at the head are %v", want)
	}
	// queried answers the catalog queries a reader serves at its head: a
	// kind's page with every projection, an alias's lineage both ways, and
	// the commits through the head; and its census of the documents.
	queries := []Query{
		{Kind: artifact.KindEvidence, MaxResults: 8, Projection: projectAll},
		{Alias: "doc/moved", Follow: FollowBoth, MaxDepth: 2, MaxResults: 8, Projection: projectAll},
		{FromSequence: 1, MaxResults: 8, Projection: ProjectCommits},
	}
	queried := func(reader *HeadRead) []QueryResult {
		t.Helper()
		var results []QueryResult
		for _, query := range queries {
			result := testcheck.Must(reader.Query(t.Context(), query))(t)
			result.Plan = QueryPlanReport{}
			results = append(results, result)
		}
		count := testcheck.Must(reader.CountDocuments(t.Context(), DocumentQuery{Contracts: []artifact.DocumentContract{contract}, AliasPrefixes: []string{"doc/"}, Order: DocumentOldestFirst}))(t)
		return append(results, QueryResult{Matched: count})
	}
	wantQueried := queried(store.ReadAtHead())
	// paged pages each catalog query, one shape to each of the read's
	// facets, through query, plans included.
	paged := func(query func(context.Context, Query) (QueryResult, error)) [][]QueryResult {
		t.Helper()
		var results [][]QueryResult
		for _, shape := range []Query{
			{Kind: artifact.KindEvidence, MaxResults: 1, Projection: ProjectArtifacts | ProjectAliases | ProjectContentPresence},
			{Kind: artifact.KindModel, MaxResults: 4, Projection: ProjectArtifacts | ProjectManifests},
			{Artifact: &first.Descriptor.ID, Follow: FollowChildren, MaxDepth: 1, MaxResults: 8, Projection: ProjectCatalog | ProjectParents},
			{Alias: "doc/moved", MaxResults: 4, Projection: ProjectArtifacts | ProjectAliases},
			{FromSequence: 1, MaxResults: 8, Projection: ProjectCommits},
		} {
			var pages []QueryResult
			for {
				page := testcheck.Must(query(t.Context(), shape))(t)
				if pages = append(pages, page); page.Next == nil {
					break
				}
				shape.Cursor = page.Next
			}
			results = append(results, pages)
		}
		return results
	}
	wantPaged := paged(store.Query)
	if len(wantPaged[0]) != 3 || len(wantPaged[2][0].Lineage) != 1 || len(wantPaged[4][0].Commits) != 1 {
		t.Fatalf("the store's own queries at the head are %+v", wantPaged)
	}
	read := store.ReadAtHead()
	head, sequence := read.Head()
	commit(artifact.Batch{
		Key: "head-read/after", Contents: []artifact.Content{later},
		Manifests: []artifact.Manifest{manifest},
		Aliases: []artifact.AliasBinding{
			artifact.AliasMove("doc/moved", later.Descriptor.ID, first.Descriptor.ID),
			artifact.AliasMove("doc/new", later.Descriptor.ID, artifact.ID{}),
			artifact.AliasRemoval("doc/third", third.Descriptor.ID),
		},
		Lineage:   []artifact.Lineage{{Child: later.Descriptor.ID, Parent: first.Descriptor.ID, Relation: artifact.RelationDerivedFrom}},
		Locations: []artifact.LocationEvent{{Location: location("remote://added"), Action: artifact.LocationAdd}, {Location: location("remote://removed"), Action: artifact.LocationRemove}},
	})
	if current, _ := store.Head(); current == head {
		t.Fatal("the later commit did not move the store's head")
	}
	again := testcheck.Must(store.ReadAt(t.Context(), head, sequence))(t)
	for name, bound := range map[string]*HeadRead{"bound": read, "rebound": again} {
		if _, found, err := bound.Artifact(t.Context(), later.Descriptor.ID); err != nil || found {
			t.Errorf("%s: a record committed after the head reads found=%v, %v", name, found, err)
		}
		if _, _, found, err := bound.OpenContent(t.Context(), later.Descriptor.ID); err != nil || found {
			t.Errorf("%s: content committed after the head reads found=%v, %v", name, found, err)
		}
		if _, payload, found, err := bound.OpenContent(t.Context(), first.Descriptor.ID); err != nil || !found || string(testcheck.Must(io.ReadAll(payload))(t)) != string(first.Data) {
			t.Errorf("%s: content at the head reads found=%v, %v", name, found, err)
		}
		if _, found, err := bound.Manifest(t.Context(), model.ID); err != nil || found {
			t.Errorf("%s: a manifest committed after the head reads found=%v, %v", name, found, err)
		}
		children := testcheck.Must(bound.Children(t.Context(), first.Descriptor.ID))(t)
		if len(children) != 1 || children[0].Child != second.Descriptor.ID {
			t.Errorf("%s: children at the head are %+v, want only %s", name, children, second.Descriptor.ID)
		}
		if parents := testcheck.Must(bound.Parents(t.Context(), later.Descriptor.ID))(t); len(parents) != 0 {
			t.Errorf("%s: an edge committed after the head is read: %+v", name, parents)
		}
		for alias, held := range map[string]artifact.ID{"doc/moved": first.Descriptor.ID, "doc/new": {}, "doc/third": third.Descriptor.ID, "doc/second": second.Descriptor.ID} {
			target, found, err := bound.ResolveAlias(t.Context(), alias)
			if err != nil || found != held.Valid() || target != held {
				t.Errorf("%s: alias %s resolves to %s found=%v %v, want %s", name, alias, target, found, err, held)
			}
		}
		locations := testcheck.Must(bound.Locations(t.Context(), first.Descriptor.ID))(t)
		values := []string{}
		for _, held := range locations {
			values = append(values, held.Value)
		}
		slices.Sort(values)
		if !slices.Equal(values, []string{"remote://kept", "remote://removed"}) {
			t.Errorf("%s: locations at the head are %v", name, values)
		}
		if got := paged(bound.Query); !reflect.DeepEqual(got, wantPaged) {
			t.Errorf("%s: paged queries at the head are %+v, want %+v", name, got, wantPaged)
		}
		listed := pages(bound)
		if !slices.EqualFunc(listed, want, slices.Equal) {
			t.Errorf("%s: documents at the head are %v, want %v", name, listed, want)
		}
		if got := queried(bound); !reflect.DeepEqual(got, wantQueried) {
			t.Errorf("%s: queries at the head answer\n%+v\nwant\n%+v", name, got, wantQueried)
		}
	}
	if current := queried(store.ReadAtHead()); reflect.DeepEqual(current, wantQueried) {
		t.Errorf("queries at the current head do not see the later commit: %+v", current)
	}
	if _, err := store.ReadAt(t.Context(), head, sequence+1); !errors.Is(err, ErrUnknownHead) {
		t.Fatalf("a head named at another sequence binds a read: %v", err)
	}
}

// TestAHeadReadReadsBackAtMostTheStoresTail binds a read and commits past
// its head: within the store's checkpoint tail a read that reads back
// answers at the head, one commit past it the read is ErrHeadReadExpired,
// while a read that needs nothing read back still answers; a cancelled
// read is refused before it reads.
func TestAHeadReadReadsBackAtMostTheStoresTail(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	store.tail = 1
	first, moved := fixtureDescriptor(t, artifact.KindEvidence, "tail-first"), fixtureDescriptor(t, artifact.KindEvidence, "tail-moved")
	commit := func(key string, batch artifact.Batch) {
		t.Helper()
		batch.Key = key
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
	}
	commit("tail/head", artifact.Batch{Artifacts: []artifact.Descriptor{first}, Aliases: []artifact.AliasBinding{artifact.AliasMove("tail/alias", first.ID, artifact.ID{})}})
	read := store.ReadAtHead()
	commit("tail/within", artifact.Batch{Artifacts: []artifact.Descriptor{moved}, Aliases: []artifact.AliasBinding{artifact.AliasMove("tail/alias", moved.ID, first.ID)}})
	if target, found, err := read.ResolveAlias(t.Context(), "tail/alias"); err != nil || !found || target != first.ID {
		t.Fatalf("a read one commit behind resolves %s found=%v %v, want %s", target, found, err, first.ID)
	}
	commit("tail/past", artifact.Batch{Artifacts: []artifact.Descriptor{fixtureDescriptor(t, artifact.KindEvidence, "tail-past")}})
	if _, _, err := read.ResolveAlias(t.Context(), "tail/alias"); !errors.Is(err, ErrHeadReadExpired) {
		t.Fatalf("a read two commits behind a tail of one resolves an alias: %v", err)
	}
	if _, found, err := read.Artifact(t.Context(), first.ID); err != nil || !found {
		t.Fatalf("a read that reads nothing back expired: found=%v %v", found, err)
	}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := store.ReadAtHead().ResolveAlias(cancelled, "tail/alias"); !errors.Is(err, context.Canceled) {
		t.Fatalf("a cancelled read resolves an alias: %v", err)
	}
}

// TestAHeadReadMapsItsAliasesOnce pages an alias query through one read.
// Which names bound each target at the read's head is the same at every
// read through it, so the read maps them once: a page it serves again
// allocates the same however many aliases the store holds, and a visitor
// that clears its view's names changes nothing a later page answers.
func TestAHeadReadMapsItsAliasesOnce(t *testing.T) {
	// Serial: AllocsPerRun counts every goroutine's allocations, a parallel test's among them.
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/json", Schema: "test/head-read-aliases/v1"}
	aliased := func(index int) {
		t.Helper()
		data := fmt.Appendf(nil, "{%q:%d}", "body", index)
		id := testcheck.Must(artifact.IdentifyBytes(contract.Kind, data))(t)
		if _, err := store.Commit(t.Context(), artifact.Batch{
			Key:      fmt.Sprintf("head-read-aliases/%d", index),
			Contents: []artifact.Content{{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: contract.MediaType, Schema: contract.Schema}, Data: data}},
			Aliases:  []artifact.AliasBinding{artifact.AliasMove(fmt.Sprintf("doc/%d", index), id, artifact.ID{})},
		}); err != nil {
			t.Fatal(err)
		}
	}
	// page serves the oldest aliased document, a page of one, through read:
	// AllocsPerRun serves it once before it counts, and its average over the
	// runs it counts leaves out an allocation the runtime makes beside them.
	query := DocumentQuery{Contracts: []artifact.DocumentContract{contract}, AliasPrefixes: []string{"doc/"}, Order: DocumentOldestFirst, MaxResults: 1}
	page := func(read *HeadRead) float64 {
		t.Helper()
		var names []string
		allocations := testing.AllocsPerRun(100, func() {
			names = nil
			if _, err := read.VisitDocuments(t.Context(), query, func(view DocumentView) error {
				names = append(names, view.Aliases...)
				clear(view.Aliases)
				return nil
			}); err != nil {
				t.Fatal(err)
			}
		})
		if !slices.Equal(names, []string{"doc/0"}) {
			t.Fatalf("a page served again names %q, want [doc/0]", names)
		}
		return allocations
	}
	aliased(0)
	aliased(1)
	few := page(store.ReadAtHead())
	aliased(2)
	if many := page(store.ReadAtHead()); many != few {
		t.Fatalf("a page served again allocates %v with three aliases in the store and %v with two", many, few)
	}
}
