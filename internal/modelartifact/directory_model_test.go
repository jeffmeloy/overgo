package modelartifact

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestADirectoryModelIsItsViewsIdentity holds a model registered from its own files to the identity its conversion's
// bytes would have: a view of a directory (gguf.View) is one component, the view's image identified as a written
// conversion's bytes are, located at the directory with its manifest. A claim the directory's memo makes stands in for
// the hash while the directory is unchanged, as a file's does. Once a file in it changes, the image's hash proves a
// true claim and refuses another, and stops for a caller that has stopped.
func TestADirectoryModelIsItsViewsIdentity(t *testing.T) {
	t.Parallel()
	directory := t.TempDir()
	stored := []byte("eight by two values of the directory's weights, read in place....")
	file := testcheck.Must(gguf.View([]gguf.Metadata{gguf.StringMetadata("general.architecture", "fixture")},
		[]gguf.ViewTensor{{Name: "weights", Shape: []uint64{uint64(len(stored))}, Type: gguf.DTypeI8, Payload: bytes.NewReader(stored)}},
		gguf.WriteOptions{}, directory))(t)
	defer file.Close()
	shard := file.Shards()[0]
	image := make([]byte, shard.Size)
	if _, err := shard.Source.ReadAt(image, 0); err != nil {
		t.Fatal(err)
	}
	want, _, err := artifact.Identify(artifact.KindTensorSet, bytes.NewReader(image))
	testcheck.NoError(t, err)
	inventory, hashed, err := FromGGUFClaimed(file, artifact.KindModel, nil)
	testcheck.NoError(t, err)
	if len(inventory.Components) != 1 || inventory.Components[0].ID != want || inventory.Components[0].Size != shard.Size ||
		len(inventory.Manifest.Components) != 1 || inventory.Manifest.Components[0].Artifact != want || !hashed {
		t.Fatalf("the directory's inventory = %+v, hashed %t; want its view's image %s as its one hashed component", inventory, hashed, want)
	}
	for _, location := range inventory.Locations {
		if location.Kind != artifact.LocationDirectory || !strings.EqualFold(filepath.Clean(location.Value), filepath.Clean(directory)) {
			t.Errorf("a location of the directory's model is %+v, want the directory %s", location, directory)
		}
	}
	claimed, hashed, err := FromGGUFClaimed(file, artifact.KindModel, inventory.Claim)
	if err != nil || hashed || len(claimed.Claims) != 1 || claimed.Claims[0].ID != want {
		t.Fatalf("the claimed inventory's claims = %v, hashed %t, %v; want the remembered identity", claimed.Claims, hashed, err)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "notes.txt"), []byte("no weights"), 0o600))
	if err := VerifyClaims(t.Context(), file, claimed.Claims); err != nil {
		t.Errorf("the view's true claim was refused: %v", err)
	}
	stopped, stop := context.WithCancel(t.Context())
	stop()
	if err := VerifyClaims(stopped, file, claimed.Claims); !errors.Is(err, context.Canceled) {
		t.Errorf("the view's claim for a stopped caller = %v, want its cancellation", err)
	}
	claimed.Claims[0].ID = testutil.ArtifactID(t, artifact.KindTensorSet, "another image")
	if err := VerifyClaims(t.Context(), file, claimed.Claims); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Errorf("another claim on the view = %v, want a content mismatch", err)
	}
}
