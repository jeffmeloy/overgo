//go:build cudatest

package projector

import (
	"image"
	"image/color"
	"overgo/internal/testcheck"
	"testing"
)

func TestMiMoVLCUDAMatchesCPU(t *testing.T) {
	path := writeTinyMiMoVL(t, tinyMiMoVLTensors(true))
	cpu, cuda := parityRunners[*miMoVLRunner](t, path, OpenOptions{})
	input := image.NewRGBA(image.Rect(0, 0, 4, 4))
	for y := range 4 {
		for x := range 4 {
			input.SetRGBA(x, y, color.RGBA{R: uint8(x * 51), G: uint8(y * 47), B: uint8((x + y) * 29), A: fixtureOpaqueAlpha})
		}
	}
	want := testcheck.Must(cpu.EncodeImage(t.Context(), input))(t)
	got := testcheck.Must(cuda.EncodeImage(t.Context(), input))(t)
	compareFloat32Tolerance(t, "MiMo-VL", got.Embeddings.Data, want.Embeddings.Data, 3e-3)
}
