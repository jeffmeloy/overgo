package hostmath

import (
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/corepool"
)

// TestAComputeFanOutUsesTheThreadsItsCalibrationFindsFaster holds a compute-bound fan-out to the threads its
// calibration measured its kernel fastest on: where a split across every processor measured faster than across a
// thread of each core, it runs a part on every processor (corepool.Threads), both threads of each core; where it did
// not, a part on each core (corepool.Cores). Held to the cores whatever the measurement, ViTXL's reconstruction, compute
// on the host, came to its whole output 0.45 s later than on every thread (host-compute-threads). The parts wait for
// each other, so every part the fan-out took runs at once.
func TestAComputeFanOutUsesTheThreadsItsCalibrationFindsFaster(t *testing.T) {
	// Serial: the fan-out takes every goroutine of its budget, and a test beside it would hold some.
	previous := dispatchOnce
	t.Cleanup(func() { dispatchOnce = previous })
	for _, fastest := range []*corepool.Budget{corepool.Threads, corepool.Cores} {
		dispatchOnce = func() dispatchCalibration {
			return dispatchCalibration{perTaskNs: 1, macNs: [macRateCount]float64{1, 1}, threads: [macRateCount]*corepool.Budget{fastest, fastest}}
		}
		// Far more work than dispatching costs, in more units than any budget has threads.
		units, unitMACs := 4*corepool.Threads.Size(), 1<<20
		workers := dispatchWorkers(units, unitMACs, macF32)
		if workers != fastest.Size() {
			t.Fatalf("a compute-bound fan-out whose kernel measured fastest on %d threads takes %d", fastest.Size(), workers)
		}
		var arrived atomic.Int64
		var all sync.WaitGroup
		all.Add(workers)
		parallelRangeCost(units, unitMACs, macF32, func(int, int) {
			arrived.Add(1)
			all.Done()
			all.Wait()
		})
		if arrived.Load() != int64(workers) {
			t.Errorf("a fan-out of %d workers ran %d parts", workers, arrived.Load())
		}
	}
}
