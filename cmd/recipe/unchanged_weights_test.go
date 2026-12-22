package main

import (
	"errors"
	"os"
	"testing"

	"overgo/internal/discovery"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// A warm lookup must still notice new bytes under the old size and mtime.
func TestUnchangedWeightsAreNotRehashed(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	directory, path, _, _, _ := measuredFixture(t)
	store := overgodbtest.Open(t, directory)
	_, _, err := discovery.RegisteredCatalog(ctx, store, discovery.CatalogBound, nil)
	testcheck.NoError(t, errors.Join(err, store.Close()))
	model, _, _, err := measuredRequest(ctx, directory, path)
	testcheck.NoError(t, err)

	info := testcheck.Must(os.Stat(path))(t)
	file := testcheck.Must(os.OpenFile(path, os.O_RDWR, 0))(t)
	last := make([]byte, 1)
	testcheck.Must(file.ReadAt(last, info.Size()-int64(len(last))))(t)
	last[0] ^= 1
	testcheck.Must(file.WriteAt(last, info.Size()-int64(len(last))))(t)
	testcheck.NoError(t, file.Close())
	testcheck.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
	if changed, _, _, err := measuredRequest(ctx, directory, path); err == nil && changed == model {
		t.Fatalf("a measurement named weights whose bytes changed as the model they had been read as, %s", model)
	}
}
