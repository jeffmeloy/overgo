package discovery

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/hfconvert"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestADirectoryModelIsItsViewsIdentity holds the catalog to a model registered from its own files: its directory is
// present as the bytes hfconvert.OpenDirectory serves from it, the identity its inventory names, remembered under the signature of
// the files the directory holds, so the next listing and a load's claim answer without reading them again; a change to
// any of its files ends the claim, and a directory the converter does not serve names nothing.
func TestADirectoryModelIsItsViewsIdentity(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	directory := filepath.Join(roots.Models, "qwen35")
	testcheck.NoError(t, os.Rename(testutil.Qwen35Directory(t), directory))
	file := testcheck.Must(hfconvert.OpenDirectory(directory))(t)
	inventory, _, err := modelartifact.FromGGUFClaimed(file, artifact.KindModel, nil)
	if closeErr := file.Close(); err != nil || closeErr != nil {
		t.Fatal(err, closeErr)
	}
	want := inventory.Components[0]
	memo := NewMemo()
	identity := testcheck.Must(identifyLocation(directory, artifact.KindTensorSet, directoryViews[0], map[string]fileIdentity{}, memo))(t)
	if !identity.present || identity.id != want.ID || identity.size != want.Size {
		t.Fatalf("the directory's identity = %+v, want present as %s of %d bytes", identity, want.ID, want.Size)
	}
	if id, size, claimed := memo.Claim(directory); !claimed || id != want.ID || size != want.Size {
		t.Fatalf("the directory's claim = %s, %d, %t; want the identity it was found as", id, size, claimed)
	}
	later := time.Now().Add(time.Hour)
	testcheck.NoError(t, os.Chtimes(filepath.Join(directory, "config.json"), later, later))
	if _, _, claimed := memo.Claim(directory); claimed {
		t.Error("the claim outlived a change to a file the directory holds")
	}
	if empty, err := identifyLocation(t.TempDir(), artifact.KindTensorSet, directoryViews[0], map[string]fileIdentity{}, memo); !errors.Is(err, errNoView) || empty.present {
		t.Errorf("a directory gguf does not serve = %+v (%v), want nothing, no view of it served", empty, err)
	}
	// A command that names the directory selects the model it serves, as one naming a file selects that file's.
	batch := artifact.Batch{Key: "fixture/directory-model", Manifests: []artifact.Manifest{inventory.Manifest}, Artifacts: inventory.Components, Locations: make([]artifact.LocationEvent, 0, len(inventory.Locations))}
	for _, location := range inventory.Locations {
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	}
	if _, err := artifact.CommitBatch(t.Context(), store, batch); err != nil {
		t.Fatal(err)
	}
	if selected, err := matchesSelectedInput(t.Context(), store, inventory.Manifest, []string{directory}); err != nil || !selected {
		t.Errorf("naming the directory selects its model: %t, %v; want selected", selected, err)
	}
}
