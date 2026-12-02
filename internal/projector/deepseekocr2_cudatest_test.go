//go:build cudatest

package projector

import (
	"testing"
)

func TestDeepSeekOCR2CUDAMatchesCPU(t *testing.T) {
	path := writeTinyDeepSeekOCR2(t, true)
	input := patternedRGBA(32, 32, fixtureColor)
	referenceParityCase[*deepSeekOCR2Runner](t, "DeepSeek-OCR-2", path, input, 4e-3)
}
