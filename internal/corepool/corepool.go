// Package corepool runs the work a process splits across its processors on one of three budgets of threads, each shared
// by every split on it, so splits running at once, or one inside another, never hold more threads at work than their
// budget: Cache, a thread of each core that shares one last-level cache; Cores, a thread of each processor core; and
// Threads, every processor Go schedules on, both threads of a core among them. A split takes the budget its work
// measures best on: cores that share no cache pass the data between them, two threads of a core share it, and whether
// either adds to the work's wall depends on the work.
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

// Budget is threads the process's splits share: how many (Size), and the goroutines the splits on it have at work
// beside the goroutines that split.
type Budget struct {
	size    func() int
	started atomic.Int64
}

// Cache is a thread of each of the cores that share one last-level cache (processmeasure.CacheCores), no more than
// Cores. A store's open decodes on it: on both threads of every core it spent 0.6 s more processor time an open than on
// one thread of each, in the same wall time (un0-processor), and on the 16 cores of two caches 1.23 s against 1.14 s on
// the 8 of one, the processor time a serial open spent, for 46 ms more of the open's wall, 196 ms against 150
// (host-compute-threads); no timed output includes the open.
var Cache = &Budget{size: cacheThreads}

// Cores is a thread of each processor core this process may run on (processmeasure.Cores), no more than the
// processors Go schedules on now (GOMAXPROCS, which the runtime may move); where the platform names no cores, or they
// are unread, each processor is one. A compute kernel whose calibration finds a core's second thread adds nothing
// splits on it (hostmath).
var Cores = &Budget{size: coreThreads}

// Threads is every processor Go schedules on now (GOMAXPROCS), both threads of a core among them. A split takes it
// where its own measurement finds the second thread of a core adds to the first (hostmath's dispatch calibration):
// ViTXL's reconstruction, compute on the host, came to its whole output in 3.78 s on a thread of each core and in
// 3.33 s on the threads its kernels measured fastest on, every one (host-compute-threads).
var Threads = &Budget{size: func() int { return runtime.GOMAXPROCS(0) }}

// coreThreads is Cores' size.
func coreThreads() int {
	processors := runtime.GOMAXPROCS(0)
	if cores := cores(); cores > 0 {
		return min(cores, processors)
	}
	return processors
}

// cacheThreads is Cache's size: the cores of one cache, no more than Cores; Cores where the platform names no caches.
func cacheThreads() int {
	if cache := cacheCores(); cache > 0 {
		return min(cache, coreThreads())
	}
	return coreThreads()
}

// cacheCores is the most cores of this process's that share one last-level cache, read at its first use (readCount).
var cacheCores = sync.OnceValue(func() int {
	return readCount(processmeasure.CacheCores, "caches", "the cores are taken for one cache")
})

// cores is the processor cores this process may run on, read at its first use (readCount).
var cores = sync.OnceValue(func() int {
	return readCount(processmeasure.Cores, "cores", "each processor is taken for one")
})

// readCount is a count of the machine's the platform reads (read); none where the platform names none, or where it is
// unread, which is said with what is taken instead.
func readCount(read func() (int, bool, error), what, instead string) int {
	count, measured, err := read()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[corepool] the processor %s are unread: %v; %s\n", what, err, instead)
		return 0
	}
	if !measured {
		return 0
	}
	return count
}

// Size is how much of the work split on b runs at once.
func (b *Budget) Size() int { return b.size() }

// claim takes a goroutine of b, if one is left: never more than its size less one at work beside the splitting ones.
func (b *Budget) claim() bool {
	for {
		now := b.started.Load()
		if now >= int64(b.Size()-1) {
			return false
		}
		if b.started.CompareAndSwap(now, now+1) {
			return true
		}
	}
}

// Group is functions one goroutine hands a budget's threads (Go) and then waits for (Wait). The zero Group splits on
// Cache, as the store's open does; Budget.Group names another.
type Group struct {
	running sync.WaitGroup
	budget  *Budget
}

// Group is a Group whose functions run on b.
func (b *Budget) Group() *Group { return &Group{budget: b} }

// Go runs fn on a goroutine of its own while the group's budget has one left, and on the calling goroutine where it has
// none: that goroutine is at work either way, so no split puts more threads to work than its budget, and Go never waits
// for a thread to come free.
func (g *Group) Go(fn func()) {
	budget := g.budget
	if budget == nil {
		budget = Cache
	}
	if !budget.claim() {
		fn()
		return
	}
	g.running.Go(func() {
		defer budget.started.Add(-1)
		fn()
	})
}

// Wait returns once every function handed to Go has run.
func (g *Group) Wait() { g.running.Wait() }

// Split runs fn over [0, n) cut into parts ranges, each about as long as the others, on b, and returns once all have
// run: the first on the calling goroutine and the rest handed to b (Group.Go). The ranges are disjoint, so a fn that
// writes only its own range's results gives what one run over [0, n) gives.
func (b *Budget) Split(n, parts int, fn func(start, end int)) {
	group := b.Group()
	for part := 1; part < parts; part++ {
		group.Go(func() { fn(n*part/parts, n*(part+1)/parts) })
	}
	fn(0, n/max(parts, 1))
	group.Wait()
}
