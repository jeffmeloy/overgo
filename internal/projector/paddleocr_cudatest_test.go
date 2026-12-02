//go:build cudatest

package projector

import (
	"image"
	"image/color"
	"overgo/internal/testcheck"
	"testing"
)

func TestPaddleOCRCUDAMatchesCPU(t *testing.T) {
	path := writeTinyPaddleOCR(t, nonzeroTinyPaddleOCRTensors())
	cpu, cuda := parityRunners[*paddleOCRRunner](t, path, OpenOptions{})
	input := image.NewRGBA(image.Rect(0, 0, 8, 4))
	for y := range 4 {
		for x := range 8 {
			input.SetRGBA(x, y, color.RGBA{R: uint8(x * 25), G: uint8(y * 50), B: 80, A: fixtureOpaqueAlpha})
		}
	}
	options := rasterPatchOptions{MinPixels: fixtureMediumPixelBudget, MaxPixels: fixtureMediumPixelBudget}
	want := testcheck.Must(cpu.EncodeImage(t.Context(), input, options))(t)
	got := testcheck.Must(cuda.EncodeImage(t.Context(), input, options))(t)
	compareFloat32Tolerance(t, "PaddleOCR", got.Embeddings.Data, want.Embeddings.Data, 2e-3)
}
