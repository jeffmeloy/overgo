//go:build cudatest

package projector

import (
	"image"
	"image/color"
	"overgo/internal/testcheck"
	"testing"
)

func TestGranite4VisionCUDAMatchesCPU(t *testing.T) {
	path := writeTinyGranite4Vision(t, nonzeroGranite4VisionTensors(true))
	rewriteGranite4VisionMetadata(t, path, granite4VisionMultiwindowMetadata(), nonzeroGranite4VisionTensors(true))
	cpu, cuda := parityRunners[*granite4VisionRunner](t, path, OpenOptions{})
	input := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := range 8 {
		for x := range 8 {
			input.SetRGBA(x, y, color.RGBA{R: uint8(x * 29), G: uint8(y * 31), B: uint8((x + y) * 13), A: fixtureOpaqueAlpha})
		}
	}
	want := testcheck.Must(cpu.EncodeImage(t.Context(), input))(t)
	got := testcheck.Must(cuda.EncodeImage(t.Context(), input))(t)
	compareFloat32Tolerance(t, "Granite 4 Vision", got.Embeddings.Data, want.Embeddings.Data, 3e-3)
	if len(got.DeepstackEmbeddings) != len(want.DeepstackEmbeddings) {
		t.Fatalf("deepstack streams = %d, want %d", len(got.DeepstackEmbeddings), len(want.DeepstackEmbeddings))
	}
	for index := range got.DeepstackEmbeddings {
		compareFloat32Tolerance(t, "Granite 4 Vision deepstack", got.DeepstackEmbeddings[index].Data, want.DeepstackEmbeddings[index].Data, 3e-3)
	}
}
