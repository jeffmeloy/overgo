//go:build linux

package fsatomictest

import "overgo/internal/processmeasure"

// Evict puts the file at path out of the page cache, as memory pressure would (processmeasure.DropFromPageCache).
func Evict(path string) error {
	_, _, err := processmeasure.DropFromPageCache(path)
	return err
}
