// Worker fan-out for the host math primitives: chunked ranges on the threads the kernel's calibration measured it
// fastest on (corepool.Cores or corepool.Threads), a goroutine a chunk beside the caller's and never more than the
// budget's threads at once. Whether a call fans out at all, and across how
// many workers, is decided per call by the calibrated cost model in dispatch.go — measured host constants, no tuned
// thresholds — whose per-task cost is read through this same fan-out; spawning GOMAXPROCS goroutines on every call,
// whatever its size, had dominated the wall on codec/backbone paths that issue thousands of small dispatches per
// second. Chunks are independent, so the split is bit-identical to the serial loop.
package hostmath

import "overgo/internal/corepool"

// ParallelRangeF64: calibrated fan-out for capability-package f64-accumulate
// kernels (conv planes, attention heads, wide linears). Same fan-out and cost
// model as the in-package primitives; unitMACs prices one unit of n.
func ParallelRangeF64(n, unitMACs int, fn func(start, end int)) {
	parallelRangeCost(n, unitMACs, macF64, fn)
}

// parallelRangeCost: cost-modeled dispatch. unitMACs is the caller's per-unit
// work estimate (MACs of the rate's kernel class); dispatchWorkers turns it
// into serial-or-w-workers using the one-time host calibration.
func parallelRangeCost(n, unitMACs int, rate macRate, fn func(start, end int)) {
	workers := dispatchWorkers(n, unitMACs, rate)
	if workers < 2 {
		fn(0, n)
		return
	}
	fanOut(dispatchOnce().budget(rate), n, workers, fn)
}

// fanOut: unconditional chunked dispatch across workers (callers guarantee workers >= 2 and workers <= n), the caller
// working the first chunk and the rest on budget's threads, which run a chunk on the caller where every one is taken
// (nested or concurrent dispatch).
func fanOut(budget *corepool.Budget, n, workers int, fn func(start, end int)) {
	budget.Split(n, workers, fn)
}
