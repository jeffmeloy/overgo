package server

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestBrowserJourneyPreparation requires preparation to retain
// its catalog hashes even for media models not selected for text serving.
func TestBrowserJourneyPreparation(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots := dataroot.ForBase(t.TempDir())
	testcheck.NoError(t, os.MkdirAll(roots.Models, 0o700))
	root := roots.Store
	store := testcheck.Must(overgodb.Create(root))(t)
	t.Cleanup(func() { store.Close() })
	payload := []byte("lane fixture weights")
	weights := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: weights}}))(t)
	path := filepath.Join(roots.Models, "weights.bin")
	testcheck.NoError(t, os.WriteFile(path, payload, 0o600))
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key: "lane-fixture/model", Artifacts: []artifact.Descriptor{{ID: weights, Size: uint64(len(payload))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{Artifact: weights, Kind: artifact.LocationFile, Value: path}, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskForecast, manifest.ID))(t)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "lane-fixture/active", definition))
	testcheck.NoError(t, store.Close())
	if servable, multimodal, err := smallestServables(ctx, root); err != nil || len(servable) != 0 || len(multimodal) != 0 {
		t.Fatalf("non-inference selection = %v, %v, %v", servable, multimodal, err)
	}
	store = testcheck.Must(overgodb.Create(root))(t)
	before, bound, err := artifact.ResolveAlias(ctx, store, discovery.IdentityEvidenceAlias)
	if err != nil || !bound {
		t.Fatalf("preparation did not persist identities: %v, %v", bound, err)
	}
	memo := discovery.LoadMemo(ctx, store)
	entries, _, err := discovery.CapabilityCatalog(ctx, store, laneCatalogLimit, memo)
	if err != nil || len(entries) != 1 || !entries[0].Present {
		t.Fatalf("fresh reader = %+v, %v", entries, err)
	}
	testcheck.NoError(t, discovery.PublishMemo(ctx, store, memo))
	after, _, err := artifact.ResolveAlias(ctx, store, discovery.IdentityEvidenceAlias)
	if err != nil || before != after {
		t.Fatalf("unchanged identities republished: %v -> %v, %v", before, after, err)
	}
	testcheck.NoError(t, os.WriteFile(path, []byte("changed lane fixture weights"), 0o600))
	entries, _, err = discovery.CapabilityCatalog(ctx, store, laneCatalogLimit, discovery.LoadMemo(ctx, store))
	if err != nil || len(entries) != 1 || entries[0].Present {
		t.Fatalf("changed model bytes admitted: %+v, %v", entries, err)
	}
}
