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
