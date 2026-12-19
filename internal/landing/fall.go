package landing

import (
	"cmp"
	"errors"
	"io/fs"
	"path/filepath"
	"sync"

	"overgo/internal/processcontrol"
)

// VolumeFree reads how many bytes this process may still write on the volume
// that holds directory.
var VolumeFree = processcontrol.VolumeFree

// WatchFall reads the free space of the volume that holds directory as the watch starts, each time the volume
// reports a change, and as it stops, and keeps the greatest fall below where it stood at the start: what a run needed
// free, its own writes and those of whatever wrote beside it, with no clock to sample by. fall reads it so far, and
// stop ends the watch and reads it.
func WatchFall(directory string, free func(string) (uint64, error)) (fall func() uint64, stop func() (uint64, error), err error) {
	start, err := free(directory)
	if err != nil {
		return nil, nil, err
	}
	var mu sync.Mutex
	least := start
	// A reading the volume does not give is kept, the first of them, and stop says it.
	var unread error
	read := func() {
		now, err := free(directory)
		mu.Lock()
		defer mu.Unlock()
		if err != nil {
			unread = cmp.Or(unread, err)
			return
		}
		least = min(least, now)
	}
	fall = func() uint64 {
		mu.Lock()
		defer mu.Unlock()
		return start - least
	}
	end, err := processcontrol.WatchChanges(directory, read)
	if err != nil {
		return nil, nil, err
	}
	return fall, func() (uint64, error) {
		ended := end()
		read()
		mu.Lock()
		defer mu.Unlock()
		return start - least, errors.Join(ended, unread)
	}, nil
}

// watchWritten tracks the peak logical bytes of regular files written inside
// root above its starting total, waking on changes in root and any extraWatch
// subdirectories. Counting the landing's own written bytes instead of
// whole-volume free-space deltas eliminates flakes from unrelated processes and
// compressed filesystems such as btrfs compress=zstd or tmpfs (SQA-565).
func watchWritten(root string, extraWatch ...string) (written func() uint64, stop func() (uint64, error), err error) {
	start, err := directoryBytes(root)
	if err != nil {
		return nil, nil, err
	}
	var mu sync.Mutex
	var peak uint64
	// A count the tree does not give is kept, the first of them, and stop says it.
	var unread error
	read := func() {
		cur, err := directoryBytes(root)
		mu.Lock()
		defer mu.Unlock()
		if err != nil {
			unread = cmp.Or(unread, err)
			return
		}
		if cur > start {
			peak = max(peak, cur-start)
		}
	}
	dirs := append([]string{root}, extraWatch...)
	ends := make([]func() error, 0, len(dirs))
	for _, dir := range dirs {
		end, watchErr := processcontrol.WatchChanges(dir, read)
		if watchErr != nil {
			for _, prior := range ends {
				watchErr = errors.Join(watchErr, prior())
			}
			return nil, nil, watchErr
		}
		ends = append(ends, end)
	}
	written = func() uint64 {
		read()
		mu.Lock()
		defer mu.Unlock()
		return peak
	}
	stop = func() (uint64, error) {
		var joined error
		for _, end := range ends {
			joined = errors.Join(joined, end())
		}
		read()
		mu.Lock()
		defer mu.Unlock()
		return peak, errors.Join(joined, unread)
	}
	return written, stop, nil
}

// directoryBytes returns the sum of logical sizes of regular files under root,
// passing over entries removed while it walks, as files are created and
// removed beside it; a tree it cannot read otherwise is an error.
func directoryBytes(root string) (uint64, error) {
	var total uint64
	err := filepath.WalkDir(root, func(_ string, entry fs.DirEntry, err error) error {
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		if err != nil || !entry.Type().IsRegular() {
			return err
		}
		info, err := entry.Info()
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		total += uint64(max(info.Size(), 0))
		return nil
	})
	return total, err
}
