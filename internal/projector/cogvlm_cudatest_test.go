//go:build cudatest

package projector

import (
	"image/color"
	"testing"
)

func TestCogVLMCUDAMatchesCPU(t *testing.T) {
	path := writeTinyCogVLM(t, true)
	input := patternedRGBA(4, 4, func(x, y int) color.RGBA {
		return color.RGBA{R: uint8(x * 45), G: uint8(y * 51), B: uint8((x + y) * 27), A: fixtureOpaqueAlpha}
	})
	referenceParityCase[*cogVLMVisionRunner](t, "CogVLM", path, input, 3e-3)
}
