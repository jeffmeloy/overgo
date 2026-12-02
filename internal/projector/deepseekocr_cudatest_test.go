//go:build cudatest

package projector

import (
	"testing"
)

func TestDeepSeekOCRCUDAMatchesCPU(t *testing.T) {
	path := writeTinyDeepSeekOCR(t, true)
	input := patternedRGBA(32, 32, fixtureColor)
	referenceParityCase[*DeepSeekOCRRunner](t, "DeepSeek-OCR", path, input, 4e-3)
}
