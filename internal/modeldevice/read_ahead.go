package modeldevice

import (
	"context"
	"errors"
	"os"
	"sync"

	"overgo/internal/model"
	"overgo/internal/processmeasure"
)

// ReadAhead brings the files at paths into the page cache, one after another in the order given, each by loadReaders
// readers at once, and returns at once. A load that reads its weights in one stream behind it then reads at the page
// cache's rate: from dropped files one reader got 3.4 GB/s of the development machine's disk and four got 7, and
// Z-Image's first picture from dropped files trailed sd-server's by a second for it (measured 2026-12-24). A file
// wholly resident costs one look at its pages and no read. wait returns once every file is read or ctx has ended, with
// what a read failed by.
func ReadAhead(ctx context.Context, paths ...string) (wait func() error) {
	var ahead sync.WaitGroup
	var failed error
	ahead.Go(func() {
		for _, path := range paths {
			// A folder of weights, or a file that is not there, is left to the load that reads it.
			if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
				continue
			}
			size, resident, err := processmeasure.PageCacheResident(path)
			if err == nil && resident < size {
				err = readAhead(ctx, path)
			}
			failed = errors.Join(failed, err)
		}
	})
	return func() error {
		ahead.Wait()
		return failed
	}
}

// readAhead reads the file at path once in blocks, each reader every loadReaders-th block through its own handle, as a
// load's pass reads a shard, and keeps none of it.
func readAhead(ctx context.Context, path string) error {
	failed := make([]error, loadReaders)
	var readers sync.WaitGroup
	for reader := range failed {
		readers.Go(func() {
			file, align, err := openShardFile(path)
			if err != nil {
				failed[reader] = err
				return
			}
			block := alignedBuffer(model.WeightChunkSize, align)
			for offset := uint64(reader * len(block)); err == nil && ctx.Err() == nil; offset += uint64(len(failed) * len(block)) {
				var read int
				if read, err = file.readAt(block, offset); read < len(block) {
					break
				}
			}
			failed[reader] = errors.Join(err, file.close())
		})
	}
	readers.Wait()
	return errors.Join(failed...)
}
