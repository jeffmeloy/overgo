package modelrecipe

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
)

// TestRecordsPathAndDeadResolveManagedModelLocations verifies SQA-622: models
// recorded under managed:models/... resolve at the store read boundary so
// recordsPath fires its overwrite refusal and dead detects live model files.
func TestRecordsPathAndDeadResolveManagedModelLocations(t *testing.T) {
	dataRoot := t.TempDir()
	weightsPath := filepath.Join(dataRoot, "models", "demo", "model.gguf")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(weightsPath), 0o755))
	testcheck.NoError(t, os.WriteFile(weightsPath, []byte("weights"), 0o600))
	t.Setenv(dataroot.Env, dataRoot)

	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	componentID := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte("weights")))(t)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: componentID,
	}}))(t)
	testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key:       "fixture/modelrecipe/managed-locations",
		Artifacts: []artifact.Descriptor{{ID: componentID, Size: 7}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: componentID, Kind: artifact.LocationFile, Value: "managed:models/demo/model.gguf"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: manifest.ID, Kind: artifact.LocationFile, Value: "managed:models/demo/model.gguf"}, Action: artifact.LocationAdd},
		},
	}))(t)

	canonical := testcheck.Must(pathidentity.Canonical(weightsPath))(t)
	if recorded := testcheck.Must(recordsPath(ctx, store, manifest.ID, canonical))(t); !recorded {
		t.Fatalf("recordsPath(%q) = false against managed:models/demo/model.gguf, want true", canonical)
	}
	if _, refusal := dead(ctx, store, manifest.ID, nil); !errors.Is(refusal, ErrTrustedActivation) {
		t.Fatalf("dead(managed:models/demo/model.gguf) refusal = %v, want ErrTrustedActivation", refusal)
	}
}
