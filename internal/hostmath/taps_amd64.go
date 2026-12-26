package hostmath

import "golang.org/x/sys/cpu"

//go:noescape
func accumulateTaps8(dst, src *float32, offsets *int, weights *float32, groups int)

// accumulateTapBlocks adds the taps that fill blocks of tapBlock over the samples that fill blocks of sampleBlock, and
// says how many of each it did.
func accumulateTapBlocks(dst, src []float32, offsets []int, weights []float32) (samples, taps int) {
	groups := len(dst) / sampleBlock
	if groups == 0 || !cpu.X86.HasAVX512F {
		return 0, 0
	}
	samples = groups * sampleBlock
	for ; taps+tapBlock <= len(weights); taps += tapBlock {
		for _, offset := range offsets[taps : taps+tapBlock] {
			_ = src[offset : offset+samples]
		}
		accumulateTaps8(&dst[0], &src[0], &offsets[taps], &weights[taps], groups)
	}
	return samples, taps
}

//go:noescape
func causal16(dst, src, weights *float32, channels, length, taps, blocks int, bias float64)

func causalBlocks(dst, src, weights []float32, channels, length, taps int, bias float64) int {
	const lanes = 16
	blocks := len(dst) / lanes
	if blocks == 0 || channels <= 0 || taps <= 0 || !cpu.X86.HasAVX512F {
		return 0
	}
	if length < len(dst) || taps-1 > length-len(dst) || len(src)/channels < length || len(weights)/channels < taps {
		return 0
	}
	causal16(&dst[0], &src[0], &weights[0], channels, length, taps, blocks, bias)
	return blocks * lanes
}

//go:noescape
func project16(dst, packed, w *float32, width int, first, last float64)

//go:noescape
func project16F32(dst, packed, w *float32, width int)

// Interleave sixteen rows so one weight feeds sixteen independent sums.
// Keep groups of rows together when splitting wide projections across cores.
func projectRows(dst, x, w, bias []float32, rows, in, out int, biasFirst bool, rate macRate) bool {
	const lanes = 16
	if !cpu.X86.HasAVX512F || rows < lanes || in < 32 || out < 32 ||
		rows > len(x)/in || out > len(w)/in || rows > len(dst)/out || bias != nil && len(bias) < out {
		return false
	}
	// Bound temporary storage for long inputs to an 8 MiB slab.
	const floats = 8 << 18
	if in > floats/lanes {
		return false
	}
	if limit := floats / in / lanes * lanes; rows > limit {
		for begin := 0; begin < rows; begin += limit {
			end := min(rows, begin+limit)
			d, src := dst[begin*out:end*out], x[begin*in:end*in]
			if rate == macF32 {
				Linear(d, src, w, end-begin, in, out)
			} else {
				linearF64(d, src, w, bias, end-begin, in, out, biasFirst)
			}
		}
		return true
	}
	blocks := (rows + lanes - 1) / lanes
	packed := make([]float32, blocks*in*lanes)
	parallelRangeCost(blocks, in*lanes, rate, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			for row := b * lanes; row < min(rows, (b+1)*lanes); row++ {
				for k, v := range x[row*in:][:in] {
					packed[(b*in+k)*lanes+row%lanes] = v
				}
			}
		}
	})
	const tile = 32
	cols := (out + tile - 1) / tile
	parallelRangeCost(cols*blocks, tile*in*lanes, rate, func(lo, hi int) {
		var panel [tile * lanes]float32
		for task := lo; task < hi; task++ {
			b, base := task/cols, (task%cols)*tile
			width := min(tile, out-base)
			for j := range width {
				d, src, weight := &panel[j*lanes], &packed[b*in*lanes], &w[(base+j)*in]
				if rate == macF32 {
					project16F32(d, src, weight, in)
					continue
				}
				var first, last float64
				if bias != nil {
					if biasFirst {
						first = float64(bias[base+j])
					} else {
						last = float64(bias[base+j])
					}
				}
				project16(d, src, weight, in, first, last)
			}
			for r := range min(lanes, rows-b*lanes) {
				line := dst[(b*lanes+r)*out+base:][:width]
				for j := range line {
					line[j] = panel[j*lanes+r]
				}
			}
		}
	})
	return true
}
