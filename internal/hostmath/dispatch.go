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

// poolWorkerLimit is the most workers a fan-out takes, the caller among them: a thread of each processor core
// (corepool.Size).
func poolWorkerLimit() int { return corepool.Size() }

// calibrationNop must be top-level so the overhead measurement times the
// dispatch machinery alone.
func calibrationNop(int, int) {}

func measureDispatch() (dispatchCalibration, error) {
	workers := max(poolWorkerLimit(),
		// fanOut needs a task; a single-core host never dispatches anyway
		2)
	var cal dispatchCalibration
	// f32 rate: the exact Linear column kernel, one row.
	x := make([]float32, calibrationDim)
	w := make([]float32, calibrationDim*calibrationDim)
	out := make([]float32, calibrationDim)
	for i := range x {
		x[i] = float32(i%17) / 17
	}
	for i := range w {
		w[i] = float32(i%23) / 23
	}
	f32, err := timePerOpNs(func() {
		linearCols(out, x, w, 1, calibrationDim, calibrationDim, 0, calibrationDim)
	})
	if err != nil {
		return dispatchCalibration{}, err
	}
	cal.macNs[macF32] = f32 / float64(calibrationDim*calibrationDim)

	// f64 rate: the exact CausalConv1d channel kernel. These protocol extents
	// realize the same MAC budget as the square F32 calibration while keeping
	// one output channel; closure evidence owns both local constants.
	const cIn, ck = 1 << 6, 1 << 3
	cx := make([]float32, cIn*calibrationDim)
	cw := make([]float32, cIn*ck)
	cOut := make([]float32, calibrationDim)
	for i := range cx {
		cx[i] = float32(i%19) / 19
	}
	for i := range cw {
		cw[i] = float32(i%23) / 23
	}
	f64, err := timePerOpNs(func() {
		causalConv1dChannels(cOut, cx, cw, nil, cIn, calibrationDim, calibrationDim, ck, 1, ck-1, 0, 1)
	})
	if err != nil {
		return dispatchCalibration{}, err
	}
	cal.macNs[macF64] = f64 / float64(calibrationDim*cIn*ck)

	// A no-op round trip of the fan-out is some microseconds, a small part of a kernel op, and read alone it says
	// mostly how soon the workers woke. It is read in a batch that lasts as long as a kernel reading did: the trips
	// that fit one, by a first reading of a single trip.
	trip, err := timePerOpNs(func() {
		fanOut(workers, workers, calibrationNop)
	})
	if err != nil {
		return dispatchCalibration{}, err
	}
	trips := max(int(f32/trip), 1)
	batch, err := timePerOpNs(func() {
		for range trips {
			fanOut(workers, workers, calibrationNop)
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

// dispatchWorkers: worker count for n units of unitMACs each; 1 means run
// serial. w* = sqrt(S/perTaskNs) clamped to [1, min(n, poolWorkerLimit)]; per the
// model above, any clamped w >= 2 pays for its own dispatch.
func dispatchWorkers(n, unitMACs int, rate macRate) int {
	if n < 2 {
		return 1
	}
	limit := poolWorkerLimit()
	limit = min(limit, n)
	if limit < 2 {
		return 1
	}
	cal := dispatchOnce()
	s := float64(n) * float64(unitMACs) * cal.macNs[rate]
	w := int(math.Sqrt(s / cal.perTaskNs))
	w = min(w, limit)
	if w < 2 {
		return 1
	}
	return w
}
