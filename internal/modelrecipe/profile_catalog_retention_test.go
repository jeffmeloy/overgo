// Package modelrecipe_test holds the recipe catalogs to the store's contracts through the package's exported surface:
// a release keeps the architecture profiles, and an evaluation promotes a capability recipe.
package modelrecipe_test

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/model"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

// releaseEverything admits every class: a consumer that still works after it
// needs nothing outside the live set.
func releaseEverything(artifact.Descriptor) bool { return true }

func TestProfileCatalogReleaseRetainsArchitectureAuthority(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	source := testcheck.Must(overgodb.Create(filepath.Join(t.TempDir(), "source")))(t)
	defer source.Close()
	names := model.SupportedArchitectures()
	batch := artifact.Batch{Key: "profile-catalog-retention"}
	for _, name := range names {
		profile, ok := model.LookupArchitecture(name)
		if !ok {
			t.Fatalf("registered architecture %q is absent", name)
		}
		derivation := testcheck.Must(modelrecipe.NewCatalogProfileDerivation(profile))(t)
		document := testcheck.Must(modelrecipe.NewProfileDocument(profile))(t)
		data := testcheck.Must(document.Content())(t)
		batch.Contents = append(batch.Contents,
			testcheck.Must(derivation.Content())(t),
			artifact.Content{
				Descriptor: artifact.Descriptor{
					ID: document.ID, Size: uint64(len(data)),
					MediaType: modelrecipe.ProfileMediaType, Schema: modelrecipe.ProfileSchema,
				},
				Data: data,
			},
		)
		batch.Lineage = append(batch.Lineage, artifact.Lineage{
			Child: document.ID, Parent: derivation.ID, Relation: artifact.RelationDerivedFrom,
		})
		batch.Aliases = append(batch.Aliases, artifact.AliasBinding{
			Name: modelrecipe.RegisteredProfileAliasPrefix + name, Target: document.ID,
		})
	}
	if _, err := artifact.CommitBatch(ctx, source, batch); err != nil {
		t.Fatal(err)
	}
	if _, err := overgodb.Release(ctx, source, nil, overgodb.RetentionPolicy{}, releaseEverything); err != nil {
		t.Fatal(err)
	}
	coverage := testcheck.Must(modelrecipe.InspectArchitectureProfileCatalog(ctx, source))(t)
	if !coverage.Complete || coverage.Published != len(names) {
		t.Fatalf("released coverage = %+v", coverage)
	}
}
