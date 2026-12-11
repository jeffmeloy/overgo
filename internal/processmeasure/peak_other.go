package processmeasure

import (
	"sync"
	"time"
)

// counterOrigin is the counter's arbitrary origin: the time of its first reading.
var counterOrigin = sync.OnceValue(time.Now)

// Counter returns a monotonic timestamp for interval subtraction.
// Its origin is arbitrary; it is not a wall-clock time or a persisted identity.
func Counter() (time.Duration, error) {
	return time.Since(counterOrigin()), nil
}

// ProcessCommit reads no other process's commit off Windows, where nothing waits on it.
func ProcessCommit(uint32) (uint64, error) { return 0, nil }
