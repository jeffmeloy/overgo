package discovery

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestMovedModelResolvesByIdentity moves a registered model's weights from
// their recorded directory into the data root's models directory: discovery
// finds them there by their recorded identity, and refuses different bytes
// at the same relative path.
// Serial: sets OVERGO_DATA_ROOT.
func TestMovedModelResolvesByIdentity(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	payload := []byte("moved-model-weights")
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, payload)
	recorded := filepath.Join(roots.Models, "family-1.0", "head", "model.safetensors")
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
	base := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(dataroot.ForBase(base).Store, 0o700))
	t.Setenv(dataroot.Env, base)
	testcheck.NoError(t, os.Remove(recorded))
	moved := filepath.Join(base, "models", "family-1.0", "head", "model.safetensors")
	writeFile(t, moved, []byte("different-model-bytes"))
	if location, present := presence(ctx, store, manifest, map[string]fileIdentity{}, nil); present {
		t.Fatalf("different bytes at %s resolved as the model", location)
	}
	writeFile(t, moved, payload)
	location, present := presence(ctx, store, manifest, map[string]fileIdentity{}, nil)
	if !present || location != moved {
		t.Fatalf("presence = %q, %t; want %q, true", location, present, moved)
	}
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0o700))
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
}
