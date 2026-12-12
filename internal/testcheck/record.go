package testcheck

import (
	"slices"
	"sync"
)

// Record is a list the goroutines of a test add to and the test reads, each under its lock.
type Record[T any] struct {
	mu    sync.Mutex
	items []T
}

// Add adds item to the end of the record.
func (record *Record[T]) Add(item T) {
	record.mu.Lock()
	record.items = append(record.items, item)
	record.mu.Unlock()
}

// Items answers what was added so far, in the order it was added.
func (record *Record[T]) Items() []T {
	record.mu.Lock()
	defer record.mu.Unlock()
	return slices.Clone(record.items)
}
