//go:build cudatest

package projector

import (
	"image"
	"image/color"
	"overgo/internal/testcheck"
	"testing"
)

func TestLlama4VisionCUDAMatchesCPU(t *testing.T) {
	path := writeTinyLlama4Vision(t, nonzeroTinyLlama4VisionTensors())
	cpu, cuda := parityRunners[*llama4VisionRunner](t, path, OpenOptions{})
	input := image.NewRGBA(image.Rect(0, 0, 8, 4))
	for y := range 4 {
		for x := range 8 {
			input.SetRGBA(x, y, color.RGBA{R: uint8(x * 25), G: uint8(y * 50), B: 80, A: fixtureOpaqueAlpha})
		}
	}
	want := testcheck.Must(cpu.EncodeImage(t.Context(), input))(t)
	got := testcheck.Must(cuda.EncodeImage(t.Context(), input))(t)
	compareFloat32Tolerance(t, "Llama-4", got.Embeddings.Data, want.Embeddings.Data, 2e-3)
}
