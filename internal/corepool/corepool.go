// Package corepool runs the work a process splits across its processors on as many threads as the processor cores it
// may run on: a thread of each core. Every split of the process shares one budget, so splits running at once, or one
// inside another, never hold more threads at work than there are cores. A store's open decoded its checkpoint on both
// threads of every core, and spent 0.6 s more processor time an open than on one thread of each, in the same wall time
// (un0-processor): two threads of a core share it, and each runs about half as fast.
//
// A part runs on a goroutine the splitting goroutine starts, never on a worker kept between splits: a goroutine of a
// testing/synctest bubble must run its work inside the bubble, and a worker started outside it could not touch the
// bubble's channels, nor one started inside it ever let the bubble end.
package corepool

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"sync/atomic"

	"overgo/internal/processmeasure"
)

// Size is how much of the process's split work runs at once: the processor cores this process may run on, a thread of
// each (processmeasure.Cores), and no more than the processors Go schedules on now (GOMAXPROCS, which the runtime may
// move). Where the platform names no cores, or they are unread, each processor is one.
func Size() int {
	processors := runtime.GOMAXPROCS(0)
	if cores := cores(); cores > 0 {
		return min(cores, processors)
	}
	return processors
}

// cores is the processor cores this process may run on, read once; none where the platform names none or they are
// unread.
var cores = sync.OnceValue(func() int {
	cores, measured, err := processmeasure.Cores()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[corepool] the processor cores are unread: %v; each processor is taken for one\n", err)
		return 0
	}
	if !measured {
		return 0
	}
	return cores
})

// started is the goroutines the process's groups have at work beside the goroutines that split the work: never more
// than Size less one.
var started atomic.Int64

// claim takes a goroutine of the budget, if one is left.
func claim() bool {
	for {
		now := started.Load()
		if now >= int64(Size()-1) {
			return false
		}
		if started.CompareAndSwap(now, now+1) {
			return true
		}
	}
}

// Group is functions one goroutine hands the process's cores (Go) and then waits for (Wait). The zero Group is ready.
type Group struct {
	running sync.WaitGroup
}

// Go runs fn on a goroutine of its own while the budget has one left, and on the calling goroutine where it has none:
// that goroutine is at work either way, so no split puts more threads to work than there are cores, and Go never waits
// for a thread to come free.
func (g *Group) Go(fn func()) {
	if !claim() {
		fn()
		return
	}
	g.running.Go(func() {
		defer started.Add(-1)
		fn()
	})
}

// Wait returns once every function handed to Go has run.
func (g *Group) Wait() { g.running.Wait() }

// Split runs fn over [0, n) cut into parts ranges, each about as long as the others, and returns once all have run:
// the first on the calling goroutine and the rest handed to the cores (Group.Go). The ranges are disjoint, so a fn
// that writes only its own range's results gives what one run over [0, n) gives.
func Split(n, parts int, fn func(start, end int)) {
	var group Group
	for part := 1; part < parts; part++ {
		group.Go(func() { fn(n*part/parts, n*(part+1)/parts) })
	}
	fn(0, n/max(parts, 1))
	group.Wait()
}
