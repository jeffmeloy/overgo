//go:build !amd64

package hostmath

func accumulateTapBlocks([]float32, []float32, []int, []float32) (samples, taps int) { return 0, 0 }

func causalBlocks([]float32, []float32, []float32, int, int, int, float64) int { return 0 }

func projectRows([]float32, []float32, []float32, []float32, int, int, int, bool, macRate) bool {
	return false
}
