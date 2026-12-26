package hostmath

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"golang.org/x/sys/cpu"
)

// Scheduling partitions outputs, never the accumulation for one output.
func TestDispatchSchedulingPreservesResults(t *testing.T) {
	previous, processors := dispatchOnce, runtime.GOMAXPROCS(2)
	t.Cleanup(func() { dispatchOnce = previous; runtime.GOMAXPROCS(processors) })
	for _, failed := range []bool{false, true} {
		dispatchOnce = func() dispatchCalibration {
			if failed {
				return dispatchCalibration{perTaskNs: math.Inf(1)}
			}
			return dispatchCalibration{perTaskNs: 1, macNs: [macRateCount]float64{1, 1}}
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

// Once a chunk has the full kernel history, both codec directions can
// bypass boundary checks. The same signal decoded from the start must
// give exactly the same suffix, including the last partial vector.
func TestCodecConvolutionSuffix(t *testing.T) {
	t.Parallel()
	values := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(i%29-14) / 17
		}
		return x
	}
	const in, out = 6, 4
	for _, n := range []int{1, 15, 16, 17, 32, 65} {
		for _, bias := range [][]float32{nil, values(out)} {
			check := func(whole, suffix []float32, skip int) {
				t.Helper()
				size := len(whole) / out
				if len(suffix) != out*(size-skip) {
					t.Fatalf("width %d, skip %d returned %d samples", size, skip, len(suffix))
				}
				for ch := range out {
					src := whole[ch*size+skip : (ch+1)*size]
					got := suffix[ch*len(src):]
					for i, v := range src {
						if math.Float32bits(v) != math.Float32bits(got[i]) {
							t.Fatalf("width %d, skip %d changed channel %d sample %d", size, skip, ch, i)
						}
					}
				}
			}
			for _, taps := range []int{3, 7} {
				length := n + taps - 1
				x, w := values(in*length), values(in*out*taps)
				draw := func(skip int) []float32 { return CausalConv1dSuffix(x, in, length, w, bias, out, taps, 1, skip) }
				whole := draw(0)
				check(whole, draw(taps-1), taps-1)
				// Isolate the handoff to the scalar tail. A portable build
				// leaves the entire row to the scalar kernel.
				dst := make([]float32, n)
				done := causalBlocks(dst, x, w, in, length, taps, 0)
				if done != 0 && done != n/16*16 || !slices.Equal(dst[done:], make([]float32, n-done)) {
					t.Fatalf("vector path touched a partial block of %d samples", n)
				}
				if bias == nil && !slices.Equal(dst[:done], whole[taps-1:taps-1+done]) {
					t.Fatal("vector prefix changed the convolution")
				}
			}
			for _, groups := range []int{1, 2} {
				for _, stride := range []int{2, 5, 8} {
					x, w := values(in*(n+1)), values(in*out/groups*stride*2)
					draw := func(skip int) []float32 {
						return ConvTranspose1dSuffix(x, in, n+1, w, bias, out, 2*stride, stride, groups, skip)
					}
					check(draw(0), draw(stride), stride)
				}
			}
		}
	}
}

func TestProjectionRowOrder(t *testing.T) {
	t.Parallel()
	for _, rows := range []int{15, 16, 17, 63, 64, 65} {
		const in, out = 71, 67
		values := func(n int) []float32 {
			a := make([]float32, n)
			for i := range a {
				a[i] = float32(math.Ldexp(float64(i*17%37-18)/17, i%51-25))
			}
			return a
		}
		x, w := values(rows*in), values(out*in)
		actual, serial := make([]float32, rows*out), make([]float32, rows*out)
		// Equal scalar output alone cannot detect loss of the packed path.
		packed := cpu.X86.HasAVX512F && rows >= 16
		if used := projectRows(actual, x, w, nil, rows, in, out, false, macF32); used != packed {
			t.Fatalf("float32 packed %d rows: %t", rows, used)
		}
		if !packed {
			Linear(actual, x, w, rows, in, out)
		}
		linearCols(serial, x, w, rows, in, out, 0, out)
		for i, v := range serial {
			if math.Float32bits(actual[i]) != math.Float32bits(v) {
				t.Fatalf("float32 row %d of %d column %d", i/out, rows, i%out)
			}
		}
		for _, bias := range [][]float32{nil, values(out)} {
			for _, first := range []bool{false, true} {
				got := make([]float32, rows*out)
				if used := projectRows(got, x, w, bias, rows, in, out, first, macF64); used != packed {
					t.Fatalf("float64 packed %d rows: %t", rows, used)
				}
				if !packed {
					linearF64(got, x, w, bias, rows, in, out, first)
				}
				want := make([]float32, out)
				for r := range rows {
					linearF64Cols(want, x[r*in:][:in], w, bias, 0, out, in, first)
					for o, v := range want {
						if math.Float32bits(got[r*out+o]) != math.Float32bits(v) {
							t.Fatalf("row %d of %d column %d bias first %t", r, rows, o, first)
						}
					}
				}
			}
		}
	}
}
