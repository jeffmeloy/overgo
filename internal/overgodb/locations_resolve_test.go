package overgodb

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestStoreLocationsResolveRelativeToStoreFolder verifies SQA-622:
// Store.Locations resolves managed:<role>/<relative> locations against the
// folder the store itself lies in (ignoring OVERGO_DATA_ROOT and cwd), while
// Store.RawLocations keeps the managed spelling and an unreadable store root
// fails the read rather than handing back unresolved managed strings.
func TestStoreLocationsResolveRelativeToStoreFolder(t *testing.T) {
	dataRoot := t.TempDir()
	storeRoot := filepath.Join(dataRoot, "overgodb-store")
	modelFile := filepath.Join(dataRoot, "models", "sample", "weights.safetensors")
	datasetFile := filepath.Join(dataRoot, "datasets", "corpus.txt")
	for _, p := range []string{modelFile, datasetFile} {
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
		testcheck.NoError(t, os.WriteFile(p, []byte("bytes"), 0o600))
	}
	// Point OVERGO_DATA_ROOT elsewhere (and unset) to prove store resolution uses
	// the store's own folder, not the process environment.
	t.Setenv(dataroot.Env, "")

	ctx := t.Context()
	store := testcheck.Must(Create(storeRoot))(t)
	defer store.Close()

	modelID := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte("model")))(t)
	datasetID := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, []byte("dataset")))(t)
	testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key: "fixture/overgodb/resolve-at-read",
		Artifacts: []artifact.Descriptor{
			{ID: modelID, Size: 5},
			{ID: datasetID, Size: 5},
		},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: modelID, Kind: artifact.LocationFile, Value: "managed:models/sample/weights.safetensors"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: datasetID, Kind: artifact.LocationFile, Value: "managed:datasets/corpus.txt"}, Action: artifact.LocationAdd},
		},
	}))(t)

	gotModel := testcheck.Must(store.Locations(ctx, modelID))(t)
	if len(gotModel) != 1 || gotModel[0].Value != modelFile {
		t.Fatalf("Store.Locations(managed model) = %+v, want %q", gotModel, modelFile)
	}
	rawModel := testcheck.Must(store.RawLocations(ctx, modelID))(t)
	if len(rawModel) != 1 || rawModel[0].Value != "managed:models/sample/weights.safetensors" {
		t.Fatalf("Store.RawLocations(managed model) = %+v, want managed spelling", rawModel)
	}
	gotDataset := testcheck.Must(store.Locations(ctx, datasetID))(t)
	if len(gotDataset) != 1 || gotDataset[0].Value != datasetFile {
		t.Fatalf("Store.Locations(managed dataset) = %+v, want %q", gotDataset, datasetFile)
	}

	outside := testcheck.Must(store.OutsideLocations(ctx, []string{dataRoot}))(t)
	if len(outside) != 0 {
		t.Fatalf("OutsideLocations(%q) flagged resolved managed locations: %+v", dataRoot, outside)
	}

	// Unreadable data root stops the read with an error rather than returning raw managed strings.
	store.mu.Lock()
	savedRoot := store.root
	store.root = filepath.Join(t.TempDir(), "missing-parent", "overgodb-store")
	store.mu.Unlock()
	_, readErr := store.Locations(ctx, modelID)
	store.mu.Lock()
	store.root = savedRoot
	store.mu.Unlock()
	if readErr == nil {
		t.Fatal("Store.Locations succeeded with an unreadable data root; want error")
	}
}
