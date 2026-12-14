package discovery

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// windowsRegistration is the directory a model was registered from on Windows, which the data root's store still
// records beside its Linux one. On Linux it is a relative path no absolute path can be spelled from.
const windowsRegistration = `C:\Users\jeffm`

// windowsEraLocations is a store that records, for one manifest, the directory it was registered from on Windows ahead
// of the ones the store holds, as the data root's store does for models registered before Linux.
type windowsEraLocations struct {
	artifact.Reader
	manifest artifact.ID
}

// Locations is the store's locations of id, the Windows registration first for the manifest.
func (s windowsEraLocations) Locations(ctx context.Context, id artifact.ID) ([]artifact.Location, error) {
	locations, err := s.Reader.Locations(ctx, id)
	if id != s.manifest {
		return locations, err
	}
	return append([]artifact.Location{{Artifact: id, Kind: artifact.LocationDirectory, Value: windowsRegistration}}, locations...), err
}

// TestAComponentBesideAnUnrelatableRootIsServable holds a model whose recorded directories include a Windows-era root
// beside its Linux one to being served from its Linux directory: a root no path of the model can be spelled from holds
// none of its files, and is no failure. Since 255ba75cd it was one: presence returned filepath.Rel's refusal ("can't
// make .../self_forcing_dmd.pt relative to C:\Users\jeffm"), and the scorecard's gap check died before judging
// (unrelatable-roots).
func TestAComponentBesideAnUnrelatableRootIsServable(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "Self-Forcing")
	checkpoint := filepath.Join(directory, "checkpoints", "self_forcing_dmd.safetensors")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(checkpoint), 0o755))
	testcheck.NoError(t, safetensors.Save(checkpoint, map[string][]float32{"w": {1, 2}}, map[string][]int{"w": {2}}, nil))
	inventory := testcheck.Must(modelartifact.FromFiles(ctx, directory, []modelartifact.FileSpec{
		{Path: checkpoint, Name: "student/weights", Role: artifact.ComponentWeights},
	}, nil))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, testcheck.Must(inventory.Batch("test/self-forcing"))(t)))(t)
	manifest, found, err := store.Manifest(ctx, inventory.Manifest.ID)
	testcheck.NoError(t, err)
	if !found {
		t.Fatalf("manifest %s absent", inventory.Manifest.ID)
	}

	reader := windowsEraLocations{Reader: store, manifest: manifest.ID}
	location, present, err := presence(ctx, reader, store.DataRoots(), manifest, map[string]fileIdentity{}, LoadMemo(ctx, store))
	if err != nil || !present || LocationName(location) != filepath.Base(directory) {
		t.Fatalf("a model whose directories include the Windows-era %s is served from %q (present %t, error %v), want from its directory %s",
			windowsRegistration, location, present, err, directory)
	}
}
