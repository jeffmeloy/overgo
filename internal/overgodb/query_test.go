package overgodb

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestQueryFiltersAndFollowsImmutableCatalog(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	tensorID := testutil.ArtifactID(t, artifact.KindTensorSet, "tensor")
	datasetID := testutil.ArtifactID(t, artifact.KindDataset, "dataset")
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: tensorID,
	}}))(t)
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "fixture/query/base",
		Artifacts: []artifact.Descriptor{
			{ID: tensorID, Size: 6}, {ID: datasetID, Size: 7},
		},
		Manifests: []artifact.Manifest{manifest},
		Aliases:   []artifact.AliasBinding{{Name: "model/active", Target: manifest.ID}},
	}); err != nil {
		t.Fatal(err)
	}
	outputID := testutil.ArtifactID(t, artifact.KindOutput, "output")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "fixture/query/output",
		Artifacts: []artifact.Descriptor{{ID: outputID, Size: 6}},
		Lineage: []artifact.Lineage{{
			Child: outputID, Parent: manifest.ID, Relation: artifact.RelationProducedBy,
		}},
	}); err != nil {
		t.Fatal(err)
	}

	models := testcheck.Must(store.Query(t.Context(), Query{
		Kind: artifact.KindModel, MaxResults: 10, Projection: ProjectCatalog,
	}))(t)
	if len(models.Artifacts) != 1 || models.Artifacts[0].ID != manifest.ID ||
		len(models.Manifests) != 1 || len(models.Aliases) != 1 {
		t.Fatalf("model query = %+v", models)
	}

	followed := testcheck.Must(store.Query(t.Context(), Query{
		Alias: "model/active", Follow: FollowBoth, MaxDepth: 2, MaxResults: 10, Projection: ProjectCatalog,
	}))(t)
	if len(followed.Artifacts) != 3 || len(followed.Lineage) != 2 || followed.Truncated {
		t.Fatalf("follow query = %+v", followed)
	}

	produced := testcheck.Must(store.Query(t.Context(), Query{
		Artifact: &manifest.ID, Relation: artifact.RelationProducedBy,
		Follow: FollowChildren, MaxDepth: 1, MaxResults: 10, Projection: ProjectCatalog,
	}))(t)
	if len(produced.Artifacts) != 2 || len(produced.Lineage) != 1 || produced.Lineage[0].Child != outputID {
		t.Fatalf("relation query = %+v", produced)
	}

	commits := testcheck.Must(store.Query(t.Context(), Query{
		FromSequence: 2, ToSequence: 2, MaxResults: 10, Projection: ProjectCatalog,
	}))(t)
	if len(commits.Commits) != 1 || commits.Commits[0].Key != "fixture/query/output" || len(commits.Artifacts) != 0 {
		t.Fatalf("commit query = %+v", commits)
	}
}

func TestArtifactIntroductionBindsFirstDurableContentCommit(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	store := testcheck.Must(Create(root))(t)
	ctx := t.Context()
	introduced := fixtureDescriptor(t, artifact.KindEvidence, "introduced")
	content := artifact.Content{Descriptor: introduced, Data: []byte("introduced")}
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "fixture/introduction/descriptor", Artifacts: []artifact.Descriptor{introduced},
	}); err != nil {
		t.Fatal(err)
	}
	if authority, found, err := store.ArtifactIntroduction(ctx, introduced.ID); err != nil || found {
		t.Fatalf("descriptor reservation established introduction: (%+v, %v, %v)", authority, found, err)
	}
	contentCommit := testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key: "fixture/introduction/content", Contents: []artifact.Content{content},
	}))(t)
	other := artifact.Content{
		Descriptor: fixtureDescriptor(t, artifact.KindEvidence, "introduced-later"),
		Data:       []byte("introduced-later"),
	}
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "fixture/introduction/repeated", Contents: []artifact.Content{content, other},
	}); err != nil {
		t.Fatal(err)
	}

	requireIntroduction := func(t *testing.T, store *Store) {
		t.Helper()
		authority, found, err := store.ArtifactIntroduction(ctx, introduced.ID)
		if err != nil || !found {
			t.Fatalf("artifact introduction = (%+v, %v): %v", authority, found, err)
		}
		if authority.Artifact != introduced.ID || authority.Commit != contentCommit || authority.Sequence != 2 {
			t.Fatalf("artifact introduction = %+v, want %s at %s@2", authority, introduced.ID, contentCommit)
		}
		missing := testutil.ArtifactID(t, artifact.KindEvidence, "not-introduced")
		if _, found, err := store.ArtifactIntroduction(ctx, missing); err != nil || found {
			t.Fatalf("missing artifact introduction found=%v err=%v", found, err)
		}
	}
	requireIntroduction(t, store)
	if _, err := store.Snapshot(ctx); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())

	store = testcheck.Must(OpenReadOnly(root))(t)
	if replay := store.SnapshotReplay(); !replay.Loaded || replay.Path != filepath.Join(root, checkpointDirectory) {
		t.Fatalf("content checkpoint was not replayed: %+v", replay)
	}
	requireIntroduction(t, store)
	testcheck.NoError(t, store.Close())

	testcheck.NoError(t, os.RemoveAll(filepath.Join(root, checkpointDirectory)))
	store = testcheck.Must(OpenReadOnly(root))(t)
	if replay := store.SnapshotReplay(); replay.Loaded || replay.Fallback == "" {
		t.Fatalf("an open with no checkpoint generation did not replay the journal: %+v", replay)
	}
	requireIntroduction(t, store)
	testcheck.NoError(t, store.Close())

	store = testcheck.Must(OpenReadOnly(root))(t)
	defer store.Close()
	if replay := store.SnapshotReplay(); replay.Loaded {
		t.Fatalf("journal replay unexpectedly used an anchor: %+v", replay)
	}
	requireIntroduction(t, store)
}

func TestQueryBoundsAndCycleRejection(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	parent := testutil.ArtifactID(t, artifact.KindEvidence, "parent")
	child := testutil.ArtifactID(t, artifact.KindEvidence, "child")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "fixture/query/cycle-base",
		Artifacts: []artifact.Descriptor{{ID: parent, Size: 6}, {ID: child, Size: 5}},
		Lineage: []artifact.Lineage{{
			Child: child, Parent: parent, Relation: artifact.RelationDerivedFrom,
		}},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "fixture/query/cycle-attempt",
		Lineage: []artifact.Lineage{{
			Child: parent, Parent: child, Relation: artifact.RelationDerivedFrom,
		}},
	}); !errors.Is(err, ErrLineageCycle) {
		t.Fatalf("cycle error = %v", err)
	}
	result := testcheck.Must(store.Query(t.Context(), Query{MaxResults: 1, Projection: ProjectArtifacts}))(t)
	if len(result.Artifacts) != 1 || !result.Truncated {
		t.Fatalf("bounded query = %+v", result)
	}
	if _, err := store.Query(t.Context(), Query{MaxResults: 1}); err == nil {
		t.Fatal("projection-free query accepted")
	}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := store.Query(cancelled, Query{MaxResults: 1, Projection: ProjectArtifacts}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled query error = %v", err)
	}
}

func TestServingObservationDescriptorIndexes(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	const (
		servingMedia  = "application/vnd.overgo.serving-observation+json"
		servingSchema = "overgo/serving-observation/v1"
		otherSchema   = "overgo/other/v1"
	)
	serving := fixtureDescriptor(t, artifact.KindEvidence, "serving-observation")
	serving.MediaType, serving.Schema = servingMedia, servingSchema
	other := fixtureDescriptor(t, artifact.KindEvidence, "other-observation")
	other.MediaType, other.Schema = servingMedia, otherSchema
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "fixture/query/descriptor-indexes", Artifacts: []artifact.Descriptor{serving, other},
	}); err != nil {
		t.Fatal(err)
	}
	result := testcheck.Must(store.Query(t.Context(), Query{
		Kind: artifact.KindEvidence, MediaType: servingMedia, Schema: servingSchema, MaxResults: 2,
		Projection: ProjectArtifacts,
	}))(t)
	if len(result.Artifacts) != 1 || result.Artifacts[0] != serving || result.Truncated {
		t.Fatalf("descriptor query = %+v", result)
	}
	if _, err := store.Query(t.Context(), Query{MediaType: " invalid", MaxResults: 1, Projection: ProjectArtifacts}); err == nil {
		t.Fatal("invalid media filter accepted")
	}
}

func TestQueryCursorBindsHeadAndContract(t *testing.T) {
	t.Parallel()
	const pageSize = 2
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	descriptors := []artifact.Descriptor{
		fixtureDescriptor(t, artifact.KindEvidence, "cursor-a"),
		fixtureDescriptor(t, artifact.KindEvidence, "cursor-b"),
		fixtureDescriptor(t, artifact.KindEvidence, "cursor-c"),
	}
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/query/cursor", Artifacts: descriptors}); err != nil {
		t.Fatal(err)
	}
	query := Query{Kind: artifact.KindEvidence, MaxResults: pageSize, Projection: ProjectArtifacts}
	first, err := store.Query(t.Context(), query)
	if err != nil || len(first.Artifacts) != pageSize || first.Next == nil {
		t.Fatalf("first page = (%+v, %v)", first, err)
	}
	query.Cursor = first.Next
	second, err := store.Query(t.Context(), query)
	if err != nil || len(second.Artifacts) != len(descriptors)-pageSize || second.Next != nil {
		t.Fatalf("second page = (%+v, %v)", second, err)
	}
	query.Kind = artifact.KindRun
	if _, err := store.Query(t.Context(), query); err == nil {
		t.Fatal("cursor accepted for another query contract")
	}
	query.Kind = artifact.KindEvidence
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "fixture/query/cursor-tail",
		Artifacts: []artifact.Descriptor{fixtureDescriptor(t, artifact.KindEvidence, "cursor-tail")},
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Query(t.Context(), query); err == nil {
		t.Fatal("cursor accepted after catalog head changed")
	}
}

// TestAPagedQueryAnswersEveryAliasAndEdgeOfItsRecords pages recipes one
// to a page, each recipe holding more aliases and parent edges than a page
// holds records. The cursor advances by record, so every binding and edge
// of a page's records answers on that page: none is cut from it and left
// behind the cursor.
func TestAPagedQueryAnswersEveryAliasAndEdgeOfItsRecords(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	parents := []artifact.Descriptor{fixtureDescriptor(t, artifact.KindModel, "paged-parent-a"), fixtureDescriptor(t, artifact.KindModel, "paged-parent-b")}
	batch := artifact.Batch{Key: "fixture/query/paged-attachments", Artifacts: slices.Clone(parents)}
	var wantAliases []AliasView
	var wantEdges []artifact.Lineage
	for _, name := range []string{"a", "b", "c"} {
		record := fixtureDescriptor(t, artifact.KindRecipe, "paged-recipe-"+name)
		batch.Artifacts = append(batch.Artifacts, record)
		for _, parent := range parents {
			alias := "paged/" + name + "/" + parent.ID.String()
			batch.Aliases = append(batch.Aliases, artifact.AliasMove(alias, record.ID, artifact.ID{}))
			wantAliases = append(wantAliases, AliasView{Name: alias, Target: record.ID})
			edge := artifact.Lineage{Child: record.ID, Parent: parent.ID, Relation: artifact.RelationDerivedFrom}
			batch.Lineage = append(batch.Lineage, edge)
			wantEdges = append(wantEdges, edge)
		}
	}
	testcheck.Must(store.Commit(t.Context(), batch))(t)
	query := Query{Kind: artifact.KindRecipe, MaxResults: 1, Projection: ProjectAliases | ProjectParents}
	var aliases []AliasView
	var edges []artifact.Lineage
	for pages := 0; ; pages++ {
		if pages > len(batch.Artifacts) {
			t.Fatalf("paging does not end: %d pages", pages)
		}
		page := testcheck.Must(store.Query(t.Context(), query))(t)
		aliases, edges = append(aliases, page.Aliases...), append(edges, page.Lineage...)
		if page.Next == nil {
			break
		}
		query.Cursor = page.Next
	}
	slices.SortFunc(aliases, func(left, right AliasView) int { return strings.Compare(left.Name, right.Name) })
	slices.SortFunc(wantAliases, func(left, right AliasView) int { return strings.Compare(left.Name, right.Name) })
	if !slices.Equal(aliases, wantAliases) {
		t.Errorf("paged aliases are %+v, want %+v", aliases, wantAliases)
	}
	sortLineage(edges)
	sortLineage(wantEdges)
	if !slices.Equal(edges, wantEdges) {
		t.Errorf("paged parent edges are %+v, want %+v", edges, wantEdges)
	}
}

func TestQueryProjectionReturnsRequestedFactsOnly(t *testing.T) {
	t.Parallel()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()
	content := artifact.Content{
		Descriptor: fixtureDescriptor(t, artifact.KindEvidence, fixturePayload),
		Data:       []byte(fixturePayload),
	}
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/query/projection", Contents: []artifact.Content{content}}); err != nil {
		t.Fatal(err)
	}
	result, err := store.Query(t.Context(), Query{
		Artifact: &content.Descriptor.ID, MaxResults: 1, Projection: ProjectContentPresence,
	})
	if err != nil || len(result.Artifacts) != 0 || len(result.Contents) != 1 ||
		result.Contents[0].Artifact != content.Descriptor.ID {
		t.Fatalf("projected content presence = (%+v, %v)", result, err)
	}
}

func TestTypedDocumentScan(t *testing.T) {
	t.Parallel()
	store, contract, contents := documentQueryFixture(t)
	defer store.Close()
	var got []artifact.ID
	query := DocumentQuery{Contracts: []artifact.DocumentContract{contract}, Order: DocumentOldestFirst}
	page, err := store.VisitDocuments(t.Context(), query, func(view DocumentView) error {
		got = append(got, view.Content.Descriptor.ID)
		return nil
	})
	count, countErr := store.ReadAtHead().CountDocuments(t.Context(), query)
	if err != nil || countErr != nil || !slices.Equal(got, []artifact.ID{contents[0].Descriptor.ID, contents[1].Descriptor.ID}) ||
		count != len(contents) || page.Truncated {
		t.Fatalf("document scan = (%v, %+v, %d, %v, %v)", got, page, count, err, countErr)
	}
}

func TestNewestFirstCursor(t *testing.T) {
	t.Parallel()
	store, contract, contents := documentQueryFixture(t)
	defer store.Close()
	query := DocumentQuery{Contracts: []artifact.DocumentContract{contract}, Order: DocumentNewestFirst, MaxResults: 1}
	var got []artifact.ID
	first, err := store.VisitDocuments(t.Context(), query, func(view DocumentView) error {
		got = append(got, view.Content.Descriptor.ID)
		return nil
	})
	if err != nil || first.Next == nil || !first.Truncated || !slices.Equal(got, []artifact.ID{contents[1].Descriptor.ID}) {
		t.Fatalf("first document page = (%v, %+v, %v)", got, first, err)
	}
	query.Cursor = first.Next
	second, err := store.VisitDocuments(t.Context(), query, func(view DocumentView) error {
		got = append(got, view.Content.Descriptor.ID)
		return nil
	})
	if err != nil || second.Next != nil || second.Truncated || !slices.Equal(got, []artifact.ID{
		contents[1].Descriptor.ID, contents[0].Descriptor.ID,
	}) {
		t.Fatalf("document pages = (%v, %+v, %v)", got, second, err)
	}
	root := store.root
	if _, err := store.Snapshot(t.Context()); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())
	store = testcheck.Must(OpenReadOnly(root))(t)
	defer store.Close()
	query.Cursor, got = nil, nil
	_, err = store.VisitDocuments(t.Context(), query, func(view DocumentView) error {
		got = append(got, view.Content.Descriptor.ID)
		return nil
	})
	if err != nil || !slices.Equal(got, []artifact.ID{contents[1].Descriptor.ID}) {
		t.Fatalf("snapshot document page = (%v, %v)", got, err)
	}
}

func TestAliasPrefix(t *testing.T) {
	t.Parallel()
	store, contract, contents := documentQueryFixture(t)
	defer store.Close()
	var got []DocumentView
	query := DocumentQuery{
		Contracts: []artifact.DocumentContract{contract}, AliasPrefixes: []string{"fixture/active/"}, Order: DocumentOldestFirst,
	}
	page, err := store.VisitDocuments(t.Context(), query, func(view DocumentView) error {
		got = append(got, view)
		return nil
	})
	count, countErr := store.ReadAtHead().CountDocuments(t.Context(), query)
	if err != nil || countErr != nil || len(got) != 1 || got[0].Content.Descriptor.ID != contents[1].Descriptor.ID ||
		!slices.Equal(got[0].Aliases, []string{"fixture/active/current"}) || count != 1 {
		t.Fatalf("aliased documents = (%+v, %+v, %d, %v, %v)", got, page, count, err, countErr)
	}
}

func documentQueryFixture(t *testing.T) (*Store, artifact.DocumentContract, []artifact.Content) {
	t.Helper()
	store := testcheck.Must(Open(t.TempDir()))(t)
	contract := artifact.DocumentContract{
		Kind: artifact.KindEvidence, MediaType: "application/vnd.overgo.query-fixture+json", Schema: "overgo/query-fixture/v1",
	}
	contents := make([]artifact.Content, 2)
	keys := []string{"fixture/document-query/first", "fixture/document-query/second"}
	for index, payload := range []string{`{"value":"first"}`, `{"value":"second"}`} {
		contents[index] = testcheck.Must(contract.ContentBytes([]byte(payload)))(t)
		batch := artifact.Batch{Key: keys[index], Contents: []artifact.Content{contents[index]}}
		if index == len(contents)-1 {
			batch.Aliases = []artifact.AliasBinding{{Name: "fixture/active/current", Target: contents[index].Descriptor.ID}}
		}
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
	}
	return store, contract, contents
}
