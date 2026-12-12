// Package dataset_test holds the dataset catalog to what survives a store's release.
package dataset_test

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func TestDatasetCatalogCompactionRetainsAuthorityAndLocation(t *testing.T) {
	t.Parallel()
	ctx, root := t.Context(), t.TempDir()
	datasetsDir := filepath.Join(root, "datasets", "fixture")
	testcheck.NoError(t, os.MkdirAll(datasetsDir, 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(datasetsDir, "fixture.txt"), []byte("x"), 0o600))
	source := testcheck.Must(overgodb.Create(filepath.Join(root, "overgodb-store")))(t)
	defer source.Close()
	if _, err := dataset.RegisterDirectoryDatasetAs(ctx, source, "fixture", datasetsDir, ""); err != nil {
		t.Fatal(err)
	}
	if _, err := overgodb.Release(ctx, source, nil, overgodb.RetentionPolicy{}, func(artifact.Descriptor) bool { return true }); err != nil {
		t.Fatal(err)
	}
	coverage := testcheck.Must(dataset.InspectCatalog(ctx, source))(t)
	if !coverage.Complete || coverage.Available != coverage.Registered {
		t.Fatalf("coverage = %+v", coverage)
	}
}
