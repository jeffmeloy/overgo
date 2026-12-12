package discovery

import (
	"context"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestCapabilityCatalogReadsEveryActivation pins the alias paging: a store
// holding more recipe artifacts than one query page still reports every
// activation, and the entry bound alone decides truncation.
func TestCapabilityCatalogReadsEveryActivation(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	const bound = 64
	descriptors := make([]artifact.Descriptor, 0, 4*bound)
	for index := range 4 * bound {
		descriptors = append(descriptors, artifact.Descriptor{ID: testutil.ArtifactID(t, artifact.KindRecipe, "paged-recipe-"+strconv.Itoa(index))})
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "fixture/discovery/paged-recipes", Artifacts: descriptors}); err != nil {
		t.Fatal(err)
	}
	weights := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("paged-weights"))
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: weights,
	}}))(t)
	if _, err := store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/paged-model",
		Artifacts: []artifact.Descriptor{{ID: weights, Size: uint64(len("paged-weights"))}},
		Manifests: []artifact.Manifest{manifest},
	}); err != nil {
		t.Fatal(err)
	}
	modelID := manifest.ID
	publishVerifiedActivation(t, store, modelID, "paged")

	entries, truncated, err := CapabilityCatalog(ctx, store, bound, LoadMemo(ctx, store))
	testcheck.NoError(t, err)
	if truncated {
		t.Fatal("one activated model reported as a truncated catalog")
	}
	for _, entry := range entries {
		if entry.Model != modelID {
			continue
		}
		for _, capability := range entry.Capabilities {
			if capability.Task == recipe.TaskInference && capability.Stale == "" {
				return
			}
		}
		t.Fatalf("catalog entry lacks the inference activation: %+v", entry.Capabilities)
	}
	t.Fatalf("catalog of %d entries omits the activated model behind %d recipe artifacts", len(entries), len(descriptors))
}

// TestCapabilityCatalogAcrossCommit reads a catalog whose activations span
// more than one alias page while a write commits between the walk's reads:
// an unrelated artifact, or a second model's activation. The walk answers
// the catalog at the head it began at, the same models in the same order
// and the same truncation, and a catalog read after the write lists the
// second model.
func TestCapabilityCatalogAcrossCommit(t *testing.T) {
	for _, write := range []string{"unrelated", "matching"} {
		t.Run(write, func(t *testing.T) {
			ctx := t.Context()
			store := overgodbtest.Open(t, t.TempDir())
			const bound = 4
			descriptors := make([]artifact.Descriptor, 0, 4*bound)
			for index := range 4 * bound {
				descriptors = append(descriptors, artifact.Descriptor{ID: testutil.ArtifactID(t, artifact.KindRecipe, "walked-recipe-"+strconv.Itoa(index))})
			}
			testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/discovery/walked-recipes", Artifacts: descriptors}))(t)
			model := func(name string) artifact.ID {
				weights := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte(name))
				manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
					Role: artifact.ComponentWeights, Name: "weights", Artifact: weights,
				}}))(t)
				testcheck.Must(store.Commit(ctx, artifact.Batch{
					Key:       "fixture/discovery/" + name,
					Artifacts: []artifact.Descriptor{{ID: weights, Size: uint64(len(name))}},
					Manifests: []artifact.Manifest{manifest},
				}))(t)
				publishVerifiedActivation(t, store, manifest.ID, name)
				return manifest.ID
			}
			first := model("walked-first")
			memo := LoadMemo(ctx, store)
			want, wantTruncated, err := CapabilityCatalog(ctx, store, bound, memo)
			testcheck.NoError(t, err)
			if len(want) != 1 || want[0].Model != first || wantTruncated {
				t.Fatalf("catalog before the walk = %+v (truncated %t), want the model %s", want, wantTruncated, first)
			}
			var second artifact.ID
			walk, wrote := overgodbtest.CommitDuringWalk(t, func(context.Context) {
				if write == "unrelated" {
					testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "fixture/discovery/unrelated", Artifacts: []artifact.Descriptor{
						{ID: testutil.ArtifactID(t, artifact.KindDataset, "walked-unrelated")},
					}}))(t)
					return
				}
				second = model("walked-second")
			})
			walked, truncated, err := CapabilityCatalog(walk, store, bound, memo)
			if !wrote() {
				t.Fatal("the walk made fewer than two store reads")
			}
			if err != nil {
				t.Fatalf("catalog across a commit: %v", err)
			}
			if truncated != wantTruncated || !slices.EqualFunc(walked, want, func(left, right CatalogEntry) bool {
				return left.Model == right.Model && slices.Equal(left.Capabilities, right.Capabilities)
			}) {
				t.Fatalf("catalog across a commit = %+v (truncated %t), want the catalog at its head %+v", walked, truncated, want)
			}
			fresh, _, err := CapabilityCatalog(ctx, store, bound, LoadMemo(ctx, store))
			testcheck.NoError(t, err)
			models := []artifact.ID{first}
			if write == "matching" {
				models = append(models, second)
				slices.SortFunc(models, artifact.CompareID)
			}
			if !slices.Equal(catalogModels(fresh), models) {
				t.Fatalf("catalog after the walk lists %v, want %v", catalogModels(fresh), models)
			}
		})
	}
}

func catalogModels(entries []CatalogEntry) []artifact.ID {
	models := make([]artifact.ID, 0, len(entries))
	for _, entry := range entries {
		models = append(models, entry.Model)
	}
	return models
}
