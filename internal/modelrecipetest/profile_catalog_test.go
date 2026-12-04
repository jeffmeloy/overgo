package modelrecipetest

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestPublishArchitectureProfileCatalogIsIdempotent(t *testing.T) {
	ctx := t.Context()
	root := t.TempDir()
	store := testcheck.Must(overgodb.Create(root))(t)

	empty := testcheck.Must(modelrecipe.InspectArchitectureProfileCatalog(ctx, store))(t)
	if empty.Registered == 0 || empty.Published != 0 || empty.Complete {
		t.Fatalf("empty coverage = %+v", empty)
	}
	if _, err := modelrecipe.ResolveRegisteredArchitectureProfile(ctx, store, empty.Entries[0].Architecture); err == nil {
		t.Fatal("missing registered profile resolved")
	}
	first := testcheck.Must(PublishArchitectureProfileCatalog(ctx, store))(t)
	if !first.Changed || !first.Coverage.Complete || first.Coverage.Published != first.Coverage.Registered {
		t.Fatalf("first publication = %+v", first)
	}
	resolved := testcheck.Must(modelrecipe.ResolveRegisteredArchitectureProfile(ctx, store, first.Coverage.Entries[0].Architecture))(t)
	if resolved.ID != first.Coverage.Entries[0].Expected {
		t.Fatalf("resolved profile = %s, expected %s", resolved.ID, first.Coverage.Entries[0].Expected)
	}
	_, sequence := store.Head()
	testcheck.NoError(t, store.Close())
	store = overgodbtest.Create(t, root)
	second := testcheck.Must(PublishArchitectureProfileCatalog(ctx, store))(t)
	_, repeatedSequence := store.Head()
	if second.Changed || second.Commit != first.Commit || repeatedSequence != sequence {
		t.Fatalf("repeated publication = %+v, sequence %d -> %d", second, sequence, repeatedSequence)
	}
}

func TestPublishArchitectureProfileCatalogSupersedesStaleAlias(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	documents := testcheck.Must(compileArchitectureProfileCatalog())(t)
	stale := testcheck.Must(artifact.JSONContent(
		artifact.JSONContract(artifact.KindProfile, "test/stale-profile/v1"),
		map[string]string{"state": "stale"},
	))(t)
	alias := modelrecipe.RegisteredProfileAliasPrefix + documents[0].Architecture
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "test/profile-catalog/stale", Contents: []artifact.Content{stale},
		Aliases: []artifact.AliasBinding{{Name: alias, Target: stale.Descriptor.ID}},
	}); err != nil {
		t.Fatal(err)
	}
	publication := testcheck.Must(PublishArchitectureProfileCatalog(ctx, store))(t)
	if !publication.Changed || !publication.Coverage.Complete {
		t.Fatalf("publication = %+v", publication)
	}
	target, found, err := store.ResolveAlias(ctx, alias)
	if err != nil || !found || target != documents[0].ID {
		t.Fatalf("alias target = %s, found=%t, err=%v", target, found, err)
	}
}
