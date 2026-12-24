package modeldevice

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/model"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// TestAFileReadAheadIsResident holds ReadAhead to leaving a file's every byte in the page cache (cold-read-ahead): a
// file of more than one block, written to a disk and dropped, holds none of its bytes resident, and all of them once
// the read ahead is waited for. The file is kept in the user's cache folder, on a disk as the data root is: a tmpfs's
// pages are its files, which no drop puts out of memory.
func TestAFileReadAheadIsResident(t *testing.T) {
	cache := testcheck.Must(os.UserCacheDir())(t)
	testcheck.NoError(t, os.MkdirAll(cache, 0o700))
	kept := testcheck.Must(os.MkdirTemp(cache, ".read-ahead-"))(t)
	t.Cleanup(func() { testcheck.NoError(t, os.RemoveAll(kept)) })
	path := filepath.Join(kept, "weights")
	file := testcheck.Must(os.Create(path))(t)
	// A block and a page more, so two readers each have a block to read.
	_, err := file.Write(make([]byte, model.WeightChunkSize+os.Getpagesize()))
	testcheck.NoError(t, errors.Join(err, file.Sync(), file.Close()))
	size, dropped, err := processmeasure.DropFromPageCache(path)
	testcheck.NoError(t, err)
	if dropped != 0 {
		t.Fatalf("the file holds %d of %d bytes resident after its drop; want none to read ahead of", dropped, size)
	}
	testcheck.NoError(t, ReadAhead(t.Context(), path)())
	if _, resident, err := processmeasure.PageCacheResident(path); err != nil || resident != size {
		t.Errorf("read ahead left %d of the file's %d bytes resident (%v); want all", resident, size, err)
	}
}
