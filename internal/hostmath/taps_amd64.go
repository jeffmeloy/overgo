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
