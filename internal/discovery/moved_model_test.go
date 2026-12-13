package discovery

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMovedModelResolvesByIdentity moves a registered model's weights from
// their recorded directory under the checkpoints into the models directory
// of the data root its store lies in: discovery finds them there by their
// recorded identity, and refuses different bytes at the same relative path.
func TestMovedModelResolvesByIdentity(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	payload := []byte("moved-model-weights")
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	recorded := filepath.Join(roots.Checkpoints, "family-1.0", "head", "model.safetensors")
	writeFile(t, recorded, payload)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
	}}))(t)
	if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
		Key:       "fixture/discovery/moved/facts",
		Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len(payload))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{
			Artifact: component, Kind: artifact.LocationFile, Value: recorded,
		}, Action: artifact.LocationAdd}},
	}); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, os.Remove(recorded))
	moved := filepath.Join(roots.Models, "family-1.0", "head", "model.safetensors")
	writeFile(t, moved, []byte("different-model-bytes"))
	if location, present, err := presence(ctx, store, store.DataRoots(), manifest, map[string]fileIdentity{}, nil); err != nil || present {
		t.Fatalf("different bytes at %s resolved as the model (%v)", location, err)
	}
	writeFile(t, moved, payload)
	location, present, err := presence(ctx, store, store.DataRoots(), manifest, map[string]fileIdentity{}, nil)
	if err != nil || !present || location != moved {
		t.Fatalf("presence = %q, %t (%v); want %q, true", location, present, err, moved)
	}
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
}
