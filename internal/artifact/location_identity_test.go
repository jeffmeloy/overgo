package artifact

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
)

func TestCanonicalLocalLocationContract(t *testing.T) {
	root := t.TempDir()
	file := filepath.Join(root, "dataset.jsonl")
	testcheck.NoError(t, os.WriteFile(file, []byte("{}\n"), 0o600))
	id := identifyLocationFixture(t, KindDataset, file)
	first := testcheck.Must(CanonicalLocalLocation(id, LocationFile, file))(t)
	second := testcheck.Must(CanonicalLocalLocation(id, LocationFile, filepath.Join(root, ".", "dataset.jsonl")))(t)
	if first.Value != second.Value || !filepath.IsAbs(first.Value) {
		t.Fatalf("canonical locations = (%+v, %+v)", first, second)
	}
	if first.Artifact != id || first.Value == id.String() {
		t.Fatalf("physical location replaced content identity: %+v", first)
	}
	if _, err := CanonicalLocalLocation(id, LocationDirectory, file); err == nil {
		t.Fatal("file admitted as a directory location")
	}
	testcheck.NoError(t, os.Remove(file))
	if _, err := CanonicalLocalLocation(id, LocationFile, file); err == nil {
		t.Fatal("missing file admitted as a live location")
	}
}

func identifyLocationFixture(t *testing.T, kind Kind, filename string) ID {
	t.Helper()
	file := testcheck.Must(os.Open(filename))(t)
	defer file.Close()
	id, _, err := Identify(kind, file)
	testcheck.NoError(t, err)
	return id
}

type staticLocationsReader struct {
	Reader
	locations []Location
}

func (r staticLocationsReader) Locations(context.Context, ID) ([]Location, error) {
	return r.locations, nil
}

func TestAvailablePathPrefersRecordedDirectory(t *testing.T) {
	root := t.TempDir()
	nested := filepath.Join(root, "classification")
	testcheck.NoError(t, os.Mkdir(nested, 0o700))
	weights := filepath.Join(nested, "model.safetensors")
	testcheck.NoError(t, os.WriteFile(weights, []byte("weights"), 0o600))
	id := identifyLocationFixture(t, KindModel, weights)
	reader := staticLocationsReader{locations: []Location{
		{Artifact: id, Kind: LocationFile, Value: weights},
		{Artifact: id, Kind: LocationDirectory, Value: root},
	}}
	got := testcheck.Must(AvailablePath(t.Context(), reader, id, LocationDirectory))(t)
	want := testcheck.Must(pathidentity.Canonical(root))(t)
	if got != want {
		t.Fatalf("AvailablePath(LocationDirectory) = %q, want recorded directory %q", got, want)
	}
	fallbackOnly := staticLocationsReader{locations: []Location{
		{Artifact: id, Kind: LocationFile, Value: weights},
	}}
	gotFallback := testcheck.Must(AvailablePath(t.Context(), fallbackOnly, id, LocationDirectory))(t)
	wantFallback := testcheck.Must(pathidentity.Canonical(nested))(t)
	if gotFallback != wantFallback {
		t.Fatalf("AvailablePath fallback = %q, want file parent %q", gotFallback, wantFallback)
	}
}
