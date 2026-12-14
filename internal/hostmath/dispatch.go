// Calibrated dispatch: whether a fan-out pays, and across how many workers,
// is DERIVED from one-time host measurements rather than carried thresholds
// (a carried crossover goes stale with every host change; the calibration
// cannot). Ported from the reference implementation: adaptive extmodel
// hostDispatchCalibration + matrix.TimePerOpNs.
//
// Measured quantities:
//
//	perTaskNs    — no-op fanOut round trip / tasks submitted (one goroutine
//	               started, scheduled and joined per task, so total dispatch
//	               overhead is linear in tasks — structure, not tuning)
//	macNs[rate]  — inline per-MAC rate of the real range kernels
//
// Cost model for n units of unitMACs each at w workers (caller included):
//
//	wall(w) = S/w + perTaskNs*(w-1),  S = n*unitMACs*macNs
//
// Minimizing over w gives w* = sqrt(S/perTaskNs). Any w <= w* pays:
// w <= sqrt(S/perTaskNs) => S >= perTaskNs*w^2, so the time saved
// S*(1-1/w) = S*(w-1)/w >= perTaskNs*w*(w-1) >= perTaskNs*(w-1), the
// dispatch cost — a clamped w >= 2 already implies "pays"; no separate
// crossover check is needed.
package hostmath

import (
	"errors"
	"fmt"
	"math"
	"os"
	"sync"

	"overgo/internal/corepool"
	"overgo/internal/processmeasure"
)

// calibrationDim: square kernel shape; dim^2 = 2^18 MACs keeps one op
// ~100us of real work, far above the performance counter's step, so one op
// is a reading. Protocol size for timer signal, not a behavior threshold.
const calibrationDim = 1 << 9

// timePerOpNs: times op once per reading, for as long as each reading is
// smaller than the last, and returns the smallest. Minimum, not mean:
// contention can only inflate a timing, so the smallest reading is closest to
// the uncontended cost, and a reading of one op is the likeliest to run
// uninterrupted; the first is the coldest, and the readings end when one no
// longer falls. Readings had been doubling batches held to a 20 ms floor,
// three of them, which averaged a batch's interruptions into it and took
// 0.36 s per process, charged to the first timed request whose kernel fanned
// out: Un-0's 8 x 8 picture went from 0.06 s to 0.41 s when its decoder's
// convolution moved onto these primitives (conv-primitives). A counter that
// does not advance across an op has no signal to derive a dispatch from, and
// fails the measurement.
func timePerOpNs(op func()) (float64, error) {
	best := math.Inf(1)
	for {
		t0 := processmeasure.NewStopwatch()
		op()
		wall, err := t0.Elapsed()
		if err != nil {
			return 0, err
		}
		elapsed := float64(wall)
		if elapsed >= best {
			break
		}
		best = elapsed
	}
	if best == 0 {
		return 0, errors.New("the performance counter did not advance across an op")
	}
	return best, nil
}

// macRate selects which measured kernel rate prices a call's unitMACs.
type macRate int

const (
	macF32       macRate = iota // f32-accumulate dot (the Linear kernel)
	macF64                      // f64-accumulate MAC (conv/attention kernels)
	macRateCount int     = iota
)

type dispatchCalibration struct {
	perTaskNs float64
	macNs     [macRateCount]float64
	// threads, where set, are the threads each rate's kernels fan out on; a rate with none fans out on the threads its
	// kernel measures fastest on (fastestOn).
	threads [macRateCount]*corepool.Budget
}

// budget is the threads rate's kernels fan out on: the calibration's where it names them, else the threads the rate's
// kernel measured fastest on (fastestOn).
func (cal dispatchCalibration) budget(rate macRate) *corepool.Budget {
	if threads := cal.threads[rate]; threads != nil {
		return threads
	}
	return fastestOn(rate)
}

// dispatchOnce measures the host once; a failed measurement is reported
// once, and its calibration prices a dispatched task beyond any kernel's
// saving, so every kernel then runs serial.
var dispatchOnce = sync.OnceValue(func() dispatchCalibration {
	cal, err := measureDispatch()
	if err != nil {
		fmt.Fprintf(os.Stderr, "[hostmath-dispatch-calibration] failed: %v; every kernel runs serial\n", err)
		return dispatchCalibration{perTaskNs: math.Inf(1)}
	}
	return cal
})

// calibrationNop must be top-level so the overhead measurement times the
// dispatch machinery alone.
func calibrationNop(int, int) {}

func measureDispatch() (dispatchCalibration, error) {
	workers := max(corepool.Cores.Size(),
		// fanOut needs a task; a single-core host never dispatches anyway
		2)
	var cal dispatchCalibration
	// f32 rate: the exact Linear column kernel, one row; f64 rate: the exact CausalConv1d channel kernel, one channel.
	f32, err := timePerOpNs(calibrationKernel(macF32, 1)(0))
	if err != nil {
		return dispatchCalibration{}, err
	}
	cal.macNs[macF32] = f32 / float64(calibrationMACs)
	f64, err := timePerOpNs(calibrationKernel(macF64, 1)(0))
	if err != nil {
		return dispatchCalibration{}, err
	}
	cal.macNs[macF64] = f64 / float64(calibrationMACs)

	// A no-op round trip of the fan-out is some microseconds, a small part of a kernel op, and read alone it says
	// mostly how soon the workers woke. It is read in a batch that lasts as long as a kernel reading did: the trips
	// that fit one, by a first reading of a single trip.
	trip, err := timePerOpNs(func() {
		fanOut(corepool.Cores, workers, workers, calibrationNop)
	})
	if err != nil {
		return dispatchCalibration{}, err
	}
	trips := max(int(f32/trip), 1)
	batch, err := timePerOpNs(func() {
		for range trips {
			fanOut(corepool.Cores, workers, workers, calibrationNop)
		}
	})
	if err != nil {
		return dispatchCalibration{}, err
	}
	cal.perTaskNs = batch / float64(trips*(workers-1))

	// Loud one-line record of what this process derived its dispatch from: a
	// biased calibration is invisible in every downstream symptom (it just
	// makes different dispatch choices), so the evidence is emitted at the
	// moment it is measured.
	fmt.Fprintf(os.Stderr, "[hostmath-dispatch-calibration] task=%.0fns f32=%.4fns/mac f64=%.4fns/mac workers=%d\n",
		cal.perTaskNs, cal.macNs[macF32], cal.macNs[macF64], workers)
	return cal, nil
}

// calibrationMACs is the multiply-adds of one op of either rate's calibration kernel.
const calibrationMACs = calibrationDim * calibrationDim

// calibrationKernel is rate's calibration kernel, as many ops as parts, op(part) writing into a row of its part's own:
// Linear's column kernel over one row of a calibrationDim-square weight (f32), and CausalConv1d's channel kernel over
// one channel of calibrationDim frames, its inputs and taps realizing the same multiply-adds (f64).
func calibrationKernel(rate macRate, parts int) func(part int) func() {
	rows := make([][]float32, parts)
	for part := range rows {
		rows[part] = make([]float32, calibrationDim)
	}
	if rate == macF32 {
		x, w := calibrationValues(calibrationDim, 17), calibrationValues(calibrationDim*calibrationDim, 23)
		return func(part int) func() {
			return func() { linearCols(rows[part], x, w, 1, calibrationDim, calibrationDim, 0, calibrationDim) }
		}
	}
	// These protocol extents realize the same MAC budget as the square F32 calibration while keeping one output
	// channel; closure evidence owns both local constants.
	const cIn, ck = 1 << 6, 1 << 3
	cx, cw := calibrationValues(cIn*calibrationDim, 19), calibrationValues(cIn*ck, 23)
	return func(part int) func() {
		return func() {
			causalConv1dChannels(rows[part], cx, cw, nil, cIn, calibrationDim, calibrationDim, ck, 1, ck-1, 0, 1)
		}
	}
}

// calibrationValues is n values cycling through period steps of [0, 1).
func calibrationValues(n, period int) []float32 {
	values := make([]float32, n)
	for index := range values {
		values[index] = float32(index%period) / float32(period)
	}
	return values
}

// measuredThreads is the threads a rate's kernel measured fastest on, and the processors and cores it was measured
// with: measured again where either moves.
type measuredThreads struct {
	threads, cores int
	fastest        *corepool.Budget
}

var (
	// measuring holds a rate's measurement to one at a time.
	measuring sync.Mutex
	// measured is, by rate, its last measurement.
	measured [macRateCount]*measuredThreads
)

// fastestOn is the threads rate's kernels are fastest on: every processor (corepool.Threads) where a split of the
// rate's calibration kernel, one op a processor, takes less time across all of them than across a thread of each core
// (corepool.Cores), and the cores otherwise. Two threads of a core share it: the second adds to the first where the
// kernel leaves the core idle part of the time (ViTXL's reconstruction came to its whole output 0.45 s sooner on every
// thread, host-compute-threads), and takes from it where it does not. A rate is measured when a kernel of it first fans
// out, so a process measures the rates its kernels use and no other: measuring both spent about 60 ms of Un-0's
// processor time, where its decoder convolves alone. Where the processors are the cores there is nothing to measure,
// and a measurement that cannot be read fans out on the cores.
func fastestOn(rate macRate) *corepool.Budget {
	threads, cores := corepool.Threads.Size(), corepool.Cores.Size()
	if threads <= cores {
		return corepool.Cores
	}
	measuring.Lock()
	defer measuring.Unlock()
	if last := measured[rate]; last != nil && last.threads == threads && last.cores == cores {
		return last.fastest
	}
	kernel := calibrationKernel(rate, threads)
	split := func(budget *corepool.Budget) func() {
		return func() {
			budget.Split(threads, budget.Size(), func(first, end int) {
				for part := first; part < end; part++ {
					kernel(part)()
				}
			})
		}
	}
	fastest := corepool.Cores
	onCores, coresErr := timePerOpNs(split(corepool.Cores))
	onThreads, threadsErr := timePerOpNs(split(corepool.Threads))
	switch err := errors.Join(coresErr, threadsErr); {
	case err != nil:
		fmt.Fprintf(os.Stderr, "[hostmath-dispatch-calibration] rate %d: its threads are unmeasured (%v); it fans out on %d cores\n", rate, err, cores)
	case onThreads < onCores:
		fastest = corepool.Threads
	}
	if coresErr == nil && threadsErr == nil {
		fmt.Fprintf(os.Stderr, "[hostmath-dispatch-calibration] rate %d: %d ops took %.0fus on %d cores and %.0fus on %d threads; it fans out on %d\n",
			rate, threads, onCores/1e3, cores, onThreads/1e3, threads, fastest.Size())
	}
	measured[rate] = &measuredThreads{threads: threads, cores: cores, fastest: fastest}
	return fastest
}

// dispatchWorkers: worker count for n units of unitMACs each; 1 means run
// serial. w* = sqrt(S/perTaskNs) clamped to [1, min(n, the threads rate's kernels fan out on)]; per the model above,
// any clamped w >= 2 pays for its own dispatch, and a kernel that runs serial asks nothing of its threads.
func dispatchWorkers(n, unitMACs int, rate macRate) int {
	if n < 2 {
		return 1
	}
	cal := dispatchOnce()
	s := float64(n) * float64(unitMACs) * cal.macNs[rate]
	w := min(int(math.Sqrt(s/cal.perTaskNs)), n)
	if w < 2 {
		return 1
	}
	w = min(w, cal.budget(rate).Size())
	if w < 2 {
		return 1
	}
	return w
}
