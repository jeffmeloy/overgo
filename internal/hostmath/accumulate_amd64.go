package hostmath

//go:noescape
func accumulate16(dst, src *float32, groups int, weight float32)

func accumulateBlocks(dst, src []float32, weight float32) int {
	const samples = 16 // four SSE vectors
	groups := len(dst) / samples
	if groups > 0 {
		accumulate16(&dst[0], &src[0], groups, weight)
	}
	return groups * samples
}
