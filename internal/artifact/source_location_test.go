package artifact

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestASourceLocationResolvesInTheDataRootItReadsFrom holds the location of a file in the data root a private root
// reads from, read-only (store-pins/staging): a link to it in the private root, canonicalized as a store records it, is
// spelled source:<role>/<relative> and resolves to the file where it lies; the spelling round-trips; and neither a root
// that reads from no data root nor the source's store gives a source location.
func TestASourceLocationResolvesInTheDataRootItReadsFrom(t *testing.T) {
	t.Parallel()
	source := dataroot.ForBase(t.TempDir())
	testcheck.WriteTextFile(t, source.Checkpoints, "demo.gguf", "demo conversion")
	live := filepath.Join(source.Checkpoints, "demo.gguf")
	private := dataroot.ForBase(t.TempDir())
	private.Source = filepath.Dir(source.Store)
	linked := filepath.Join(private.Models, "demo.gguf")
	testcheck.NoError(t, os.MkdirAll(private.Models, 0o700))
	testcheck.NoError(t, os.Symlink(live, linked))
	id := testcheck.Must(IdentifyBytes(KindTensorSet, []byte("demo conversion")))(t)
	location := testcheck.Must(CanonicalManagedLocation(private, id, LocationFile, linked))(t)
	if location.Value != "source:checkpoints/demo.gguf" {
		t.Fatalf("the linked file is recorded as %q, want source:checkpoints/demo.gguf", location.Value)
	}
	managed, parsed := ParseManagedLocation(location.Value)
	if !parsed || !managed.Source || managed.String() != location.Value {
		t.Fatalf("source:checkpoints/demo.gguf parses as %+v (%t)", managed, parsed)
	}
	if resolved := testcheck.Must(managed.Resolve(private))(t); resolved != live {
		t.Fatalf("the source location resolves to %s, want %s", resolved, live)
	}
	unsourced := private
	unsourced.Source = ""
	if _, err := CanonicalManagedLocation(unsourced, id, LocationFile, linked); err == nil {
		t.Fatal("a root that reads from no data root recorded a file outside it")
	}
	if _, parsed := ParseManagedLocation("source:" + string(dataroot.RoleStore) + "/journal"); parsed {
		t.Fatal("a source location named the source's store")
	}
}
