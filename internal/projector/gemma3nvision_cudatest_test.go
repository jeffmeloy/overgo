//go:build cudatest

package projector

import (
	"testing"
)

func TestGemma3nVisionCUDAMatchesCPU(t *testing.T) {
	path := writeTinyGemma3nVision(t, true)
	input := patternedRGBA(32, 32, fixtureColor)
	referenceParityCase[*gemma3nVisionRunner](t, "Gemma 3n", path, input, 3e-3)
}
