package overgodb

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// TestTheStoreListsTheLocationsItHoldsOutsideItsRoots holds the store's listing
// of artifacts whose resolved managed locations lie outside a set of bounds:
// one live outside is listed as live, one missing outside is listed as lost,
// while one with a live copy inside, held content, or a remote location is not.
func TestTheStoreListsTheLocationsItHoldsOutsideItsRoots(t *testing.T) {
	t.Parallel()
	dataRoot := t.TempDir()
	store := testcheck.Must(Create(filepath.Join(dataRoot, "overgodb-store")))(t)
	defer store.Close()

	roots := store.DataRoots()
	write := func(rel string) (string, string) {
		full := filepath.Join(roots.Models, filepath.FromSlash(rel))
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(full), 0o755))
		testcheck.NoError(t, os.WriteFile(full, []byte("bytes"), 0o600))
		return full, "managed:models/" + rel
	}
	insideFull, insideManaged := write("kept/in.bin")
	outsideFull, outsideManaged := write("outside/only.bin")
	_, alsoOutsideManaged := write("outside/copy.bin")
	goneFull := filepath.Join(roots.Models, "outside", "removed.safetensors")
	goneManaged := "managed:models/outside/removed.safetensors"

	place := func(name string, content bool, locations ...artifact.Location) artifact.ID {
		descriptor := fixtureDescriptor(t, artifact.KindFile, name)
		batch := artifact.Batch{Key: "fixture/outside/" + name, Artifacts: []artifact.Descriptor{descriptor}}
		if content {
			batch = artifact.Batch{Key: batch.Key, Contents: []artifact.Content{{Descriptor: descriptor, Data: []byte(name)}}}
		}
		for _, location := range locations {
			location.Artifact = descriptor.ID
			batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
		}
		testcheck.Must(store.Commit(t.Context(), batch))(t)
		return descriptor.ID
	}
	file := func(val string) artifact.Location {
		return artifact.Location{Kind: artifact.LocationFile, Value: val}
	}
	onlyOutside := place("only-outside", false, file(outsideManaged))
	lost := place("lost", false, file(goneManaged))
	place("kept-inside", false, file(alsoOutsideManaged), file(insideManaged))
	place("inside-only", false, file(insideManaged))
	place("held-content", true, file(goneManaged))
	place("remote", false, artifact.Location{Kind: artifact.LocationRemote, Value: "remote://lane/model"})

	allowed := filepath.Dir(insideFull)
	listed := testcheck.Must(store.OutsideLocations(t.Context(), []string{allowed}))(t)
	if len(listed) != 2 {
		t.Fatalf("the store lists %+v outside %q; want the artifact live only outside and the lost one", listed, allowed)
	}
	for _, entry := range listed {
		switch entry.Artifact {
		case onlyOutside:
			if entry.Lost() || !slices.Equal(entry.Live, []string{outsideFull}) {
				t.Errorf("the artifact live only outside lists as %+v; want %q", entry, outsideFull)
			}
		case lost:
			if !entry.Lost() || !slices.Equal(entry.Gone, []string{goneFull}) {
				t.Errorf("the lost artifact lists as %+v; want %q", entry, goneFull)
			}
		default:
			t.Errorf("the store lists %+v; want only the artifact live only outside and the lost one", entry)
		}
	}
}
