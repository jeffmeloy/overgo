package landing

import (
	"errors"
	"io/fs"
	"os"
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
	read := func() {
		if now, err := free(directory); err == nil {
			mu.Lock()
			least = min(least, now)
			mu.Unlock()
		}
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
		return fall(), ended
	}, nil
}

// watchWritten tracks the peak logical bytes of regular files written inside
// root above its starting total, waking on changes in root and any extraWatch
// subdirectories. Counting the landing's own written bytes instead of
// whole-volume free-space deltas eliminates flakes from unrelated processes and
// compressed filesystems such as btrfs compress=zstd or tmpfs (SQA-565).
func watchWritten(root string, extraWatch ...string) (written func() uint64, stop func() (uint64, error), err error) {
	start := directoryBytes(root)
	var mu sync.Mutex
	var peak uint64
	read := func() {
		cur := directoryBytes(root)
		mu.Lock()
		if cur > start {
			peak = max(peak, cur-start)
		}
		mu.Unlock()
	}
	dirs := append([]string{root}, extraWatch...)
	ends := make([]func() error, 0, len(dirs))
	for _, dir := range dirs {
		end, watchErr := processcontrol.WatchChanges(dir, read)
		if watchErr != nil {
			for _, prior := range ends {
				_ = prior()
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
		return peak, joined
	}
	return written, stop, nil
}

// directoryBytes returns the sum of logical sizes of regular files under root,
// ignoring transient missing entries while files are created or removed.
func directoryBytes(root string) uint64 {
	var total uint64
	_ = filepath.WalkDir(root, func(_ string, entry fs.DirEntry, err error) error {
		if err != nil {
			if os.IsNotExist(err) {
				return nil
			}
			return nil
		}
		if entry.Type().IsRegular() {
			if info, statErr := entry.Info(); statErr == nil && info.Size() > 0 {
				total += uint64(info.Size())
			}
		}
		return nil
	})
	return total
}
