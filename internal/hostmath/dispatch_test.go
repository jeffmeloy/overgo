package hostmath

import (
	"errors"
	"runtime"
	"slices"
	"testing"
)

// Scheduling partitions outputs, never the accumulation for one output.
func TestDispatchSchedulingPreservesResults(t *testing.T) {
	previous, processors := dispatchOnce, runtime.GOMAXPROCS(2)
	t.Cleanup(func() { dispatchOnce = previous; runtime.GOMAXPROCS(processors) })
	for _, failed := range []bool{false, true} {
		dispatchOnce = func() (dispatchCalibration, error) {
			if failed {
				return dispatchCalibration{}, errors.New("fixture counter unavailable")
			}
			return dispatchCalibration{perTaskNs: 1, macNs: [macRateCount]float64{1, 1}}, nil
		}
		for _, width := range []int{1, 3, 17} {
			const rows, input, frames, kernel = 3, 5, 7, 3
			values := func(n int) []float32 {
				result := make([]float32, n)
				for index := range result {
					result[index] = float32(index%7-3) / 4
				}
				return result
			}
			x, weights := values(rows*input), values(width*input)
			want, got := make([]float32, rows*width), make([]float32, rows*width)
			linearCols(want, x, weights, rows, input, width, 0, width)
			Linear(got, x, weights, rows, input, width)
			if !slices.Equal(got, want) {
				t.Fatalf("linear changed: failed=%t width=%d", failed, width)
			}
			x, weights, bias := values(input*frames), values(width*input*kernel), values(width)
			want = make([]float32, width*frames)
			causalConv1dChannels(want, x, weights, bias, input, frames, frames, kernel, 1, kernel-1, 0, width)
			got = CausalConv1dSuffix(x, input, frames, weights, bias, width, kernel, 1, 0)
			if !slices.Equal(got, want) {
				t.Fatalf("convolution changed: failed=%t width=%d", failed, width)
			}
			if workers := dispatchWorkers(width, rows*input, macF32); (workers == 1) != (failed || width == 1) {
				t.Fatalf("scheduling fixture missed its path: failed=%t width=%d workers=%d", failed, width, workers)
			}
		}
	}
}

// TestTimingAFastOpCostsLessThanOneSlowOp times an op of a few hundred additions and counts its runs: together they
// add fewer times than one op 256 times its length does once. The host's dispatch costs are read from single ops, a
// reading for as long as the readings fall, and no op is repeated until a time floor fills. Readings held to a 20 ms
// floor ran a fast op hundreds of thousands of times, and took 0.36 s of every process whose kernel fanned out, inside
// its first timed request, which is what Un-0's first output lost when its decoder's convolution moved onto these
// primitives (scorecard-regressed-4f4c71f5d82471cf).
func TestTimingAFastOpCostsLessThanOneSlowOp(t *testing.T) {
	const fast, slow = 1 << 8, 1 << 16
	ran, values := 0, make([]float64, fast)
	_, err := timePerOpNs(func() {
		ran++
		for index := range values {
			values[index]++
		}
	})
	if err != nil {
		t.Fatalf("timing an op of %d additions: %v", fast, err)
	}
	if ran*fast >= slow {
		t.Fatalf("timing an op of %d additions ran it %d times, %d additions; one op of %d additions is less work", fast, ran, ran*fast, slow)
	}
}
