package overgodb

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestStoreLocationsResolveManagedAndLegacyAtRead verifies SQA-622: Store.Locations
// resolves managed: and legacy Windows recorded locations through the bound data
// roots so every reader sees local paths by construction, while Store.RawLocations
// keeps the raw journal spelling for migration inspection.
func TestStoreLocationsResolveManagedAndLegacyAtRead(t *testing.T) {
	dataRoot := t.TempDir()
	modelFile := filepath.Join(dataRoot, "models", "sample", "weights.safetensors")
	datasetFile := filepath.Join(dataRoot, "datasets", "corpus.txt")
	for _, p := range []string{modelFile, datasetFile} {
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(p), 0o755))
		testcheck.NoError(t, os.WriteFile(p, []byte("bytes"), 0o600))
	}
	t.Setenv(dataroot.Env, dataRoot)

	ctx := t.Context()
	store := testcheck.Must(Open(t.TempDir()))(t)
	defer store.Close()

	modelID := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte("model")))(t)
	datasetID := testcheck.Must(artifact.IdentifyBytes(artifact.KindDataset, []byte("dataset")))(t)
	legacyID := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte("legacy")))(t)
	testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key: "fixture/overgodb/resolve-at-read",
		Artifacts: []artifact.Descriptor{
			{ID: modelID, Size: 5},
			{ID: datasetID, Size: 5},
			{ID: legacyID, Size: 5},
		},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: modelID, Kind: artifact.LocationFile, Value: "managed:models/sample/weights.safetensors"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: datasetID, Kind: artifact.LocationFile, Value: "managed:datasets/corpus.txt"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: legacyID, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\overgo_data\models\sample\weights.safetensors`}, Action: artifact.LocationAdd},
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
	gotLegacy := testcheck.Must(store.Locations(ctx, legacyID))(t)
	if len(gotLegacy) != 1 || gotLegacy[0].Value != modelFile {
		t.Fatalf("Store.Locations(legacy windows model) = %+v, want %q", gotLegacy, modelFile)
	}

	// Committing both legacy and managed spellings for one artifact deduplicates
	// to a single local location at read so store copies never hit duplicate mutations.
	dupID := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("dup")))(t)
	testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key:       "fixture/overgodb/resolve-dedup",
		Artifacts: []artifact.Descriptor{{ID: dupID, Size: 3}},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: dupID, Kind: artifact.LocationFile, Value: "managed:models/sample/weights.safetensors"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: dupID, Kind: artifact.LocationFile, Value: `C:\Users\jeffm\overgo_data\models\sample\weights.safetensors`}, Action: artifact.LocationAdd},
		},
	}))(t)
	gotDup := testcheck.Must(store.Locations(ctx, dupID))(t)
	if len(gotDup) != 1 || gotDup[0].Value != modelFile {
		t.Fatalf("Store.Locations(legacy+managed duplicate) = %+v, want single %q", gotDup, modelFile)
	}

	outside := testcheck.Must(store.OutsideLocations(ctx, []string{dataRoot}))(t)
	if len(outside) != 0 {
		t.Fatalf("OutsideLocations(%q) flagged resolved managed locations: %+v", dataRoot, outside)
	}
}
