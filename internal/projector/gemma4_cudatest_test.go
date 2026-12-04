//go:build cudatest

package projector

import (
	"image"
	"image/color"
	"overgo/internal/gguftest"
	"overgo/internal/testcheck"
	"testing"
)

func TestGemma4RunnerTinyFixtureCUDAMatchesCPU(t *testing.T) {
	path := gguftest.TempGGUF(t, "mmproj.gguf", tinyGemma4Metadata(), tinyGemma4Tensors())
	cpu, cuda := parityRunners[*Gemma4Runner](t, path, OpenOptions{})
	input := image.NewRGBA(image.Rect(0, 0, 3, 3))
	for y := range 3 {
		for x := range 3 {
			input.SetRGBA(x, y, color.RGBA{R: uint8(x * 50), G: uint8(y * 50), B: 70, A: fixtureOpaqueAlpha})
		}
	}
	wantImage := testcheck.Must(cpu.EncodeImage(t.Context(), input))(t)
	gotImage := testcheck.Must(cuda.EncodeImage(t.Context(), input))(t)
	compareExactFloat32(t, "image", gotImage.Embeddings.Data, wantImage.Embeddings.Data)
	wantVideo := testcheck.Must(cpu.EncodeVideoFrames(t.Context(), []image.Image{input, input}))(t)
	gotVideo := testcheck.Must(cuda.EncodeVideoFrames(t.Context(), []image.Image{input, input}))(t)
	compareExactFloat32(t, "video", gotVideo.Embeddings.Data, wantVideo.Embeddings.Data)
	samples := []float32{1, 2, 3, 4}
	wantAudio := testcheck.Must(cpu.EncodeAudio(t.Context(), samples))(t)
	gotAudio := testcheck.Must(cuda.EncodeAudio(t.Context(), samples))(t)
	compareExactFloat32(t, "audio", gotAudio.Embeddings.Data, wantAudio.Embeddings.Data)
}
