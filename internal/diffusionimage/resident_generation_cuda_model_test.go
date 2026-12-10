//go:build modeltest

package diffusionimage

import (
	"bytes"
	"context"
	"image/color"
	"image/png"
	"os"
	"slices"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestRealResidentGenerationLeadership holds SimpleDiffusion's resident generation on the card to the host's pixels and
// the reviewed picture, and logs the warm and host walls: how much faster the resident path draws is the scorecard's to
// measure, not a level a test holds (TestNoTestAssertsACalibratedNumber).
func TestRealResidentGenerationLeadership(t *testing.T) {
	const seed, steps, size = int64(7), 2, 64
	model := loadArtifactModel(t)
	hostDurations := make([]time.Duration, 3)
	var hostPixels []float32
	for index := range hostDurations {
		started := time.Now()
		hostPixels = testcheck.Must(model.Sample(t.Context(), 1, size, size, steps, seed))(t)
		hostDurations[index] = time.Since(started)
	}
	forward := testcheck.Must(CompileResidentForward(t.Context(), model, 0, 1, size, size))(t)
	defer forward.Close(context.Background())
	if _, err := forward.Sample(t.Context(), steps, seed); err != nil {
		t.Fatal(err)
	}
	warmDurations := make([]time.Duration, 3)
	var devicePixels []float32
	for index := range warmDurations {
		started := time.Now()
		devicePixels = testcheck.Must(forward.Sample(t.Context(), steps, seed))(t)
		warmDurations[index] = time.Since(started)
	}
	slices.Sort(hostDurations)
	slices.Sort(warmDurations)
	hostMedian, warmMedian := hostDurations[1], warmDurations[1]
	pixelDiff := testcheck.MaxAbsDiff(devicePixels, hostPixels)
	encoded := testcheck.Must(model.decode(t.Context(), sampleFeatures{pixels: devicePixels, height: size, width: size}))(t)
	referencePath := testcheck.FixturePath(t, "fixtures/simplediffusion/uvit_direct_seed7_steps2_64.png")
	reference, err := os.ReadFile(referencePath)
	if err != nil {
		t.Fatalf("UNAVAILABLE: reference image %s: %v", referencePath, err)
	}
	exactPNG := bytes.Equal(encoded.Data, reference)
	pixelChanges, byteMaximum, byteMAE := comparePNGPixels(t, encoded.Data, reference)
	t.Logf("real SimpleDiffusion resident generation: warm_median=%s host_median=%s float_max=%.3e png_bytes=%d exact=%t changed_channels=%d byte_max=%d byte_mae=%.6f", warmMedian, hostMedian, pixelDiff, len(encoded.Data), exactPNG, pixelChanges, byteMaximum, byteMAE)
	if pixelDiff > 3e-5 || byteMaximum > 1 || byteMAE > 0.001 {
		t.Fatalf("resident generation quality differs: float_max=%.3e byte_max=%d byte_mae=%.6f", pixelDiff, byteMaximum, byteMAE)
	}
}

func comparePNGPixels(t *testing.T, candidate, reference []byte) (changed, maximum int, mae float64) {
	t.Helper()
	decode := func(data []byte) []uint8 {
		image := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
		bounds := image.Bounds()
		pixels := make([]uint8, 0, bounds.Dx()*bounds.Dy()*3)
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			for x := bounds.Min.X; x < bounds.Max.X; x++ {
				value := color.NRGBAModel.Convert(image.At(x, y)).(color.NRGBA)
				pixels = append(pixels, value.R, value.G, value.B)
			}
		}
		return pixels
	}
	left, right := decode(candidate), decode(reference)
	if len(left) != len(right) {
		t.Fatalf("PNG pixel counts differ: %d != %d", len(left), len(right))
	}
	var total int
	for index := range left {
		difference := int(left[index]) - int(right[index])
		if difference < 0 {
			difference = -difference
		}
		if difference != 0 {
			changed++
		}
		maximum = max(maximum, difference)
		total += difference
	}
	return changed, maximum, float64(total) / float64(len(left))
}
