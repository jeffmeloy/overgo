package main

import (
	"errors"
	"os"
	"testing"
	"time"

	"overgo/internal/discovery"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestUnchangedWeightsAreNotRehashed holds a measurement's naming of the inference model it measures to the claims of
// the store's digest memo: the model's GGUF, read by the catalog validate's selection lists before any cell
// (discovery.RegisteredCatalog), is not read again while its size and modification time are those it was read under,
// and is once its time moves. Each measurement had read every inference model's weights whole to name it, some 200 GB
// a preflight (SQA-756). That the file is not read is the memo's own evidence: its bytes rewritten under the size and
// time they were read under name the model they were read as, which a reading of them would not.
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
	if again, _, requests, err := measuredRequest(ctx, directory, path); err != nil || again != model || len(requests) == 0 {
		t.Fatalf("a measurement read again the weights the catalog read, of the size and time they were read under: model %s, then %s (%v)", model, again, err)
	}
	moved := info.ModTime().Add(time.Second)
	testcheck.NoError(t, os.Chtimes(path, moved, moved))
	if changed, _, _, err := measuredRequest(ctx, directory, path); err == nil && changed == model {
		t.Fatalf("a measurement named weights whose time moved as the model they had been read as, %s", model)
	}
}
