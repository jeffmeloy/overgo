package latentimage

import (
	"bytes"
	"context"
	"image/color"
	"image/png"
	"testing"

	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

func TestFlowProjectedPreview(t *testing.T) {
	t.Parallel()
	// A unit denoised impulse at (1,0). The first Euler update only
	// reaches half of it, so projecting the updated latent would differ.
	for _, tc := range []struct {
		n, offset int
		want      color.RGBA
	}{
		{4 * 16, 1, color.RGBA{125, 129, 138, 255}},
		{128, 3*4 + 1, color.RGBA{128, 124, 129, 255}},
	} {
		draw := FlowDraw{previewWidth: 2, previewHeight: 2, Sigmas: []float32{1, .5, 0}, Latent: make([]float32, tc.n)}
		seen := 0
		cleared := false
		ctx := processmeasure.WithPreview(t.Context(), func(step int, data []byte) {
			if step == 0 {
				cleared = data == nil
				return
			}
			seen++
			img := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
			if step != seen || img.Bounds().Dx() != 2 || img.Bounds().Dy() != 2 || img.At(1, 0) != tc.want || img.At(0, 1) == tc.want {
				t.Fatalf("%d channels, step %d, projected %v, want %v", tc.n/4, step, img.At(1, 0), tc.want)
			}
		})
		testcheck.NoError(t, draw.Integrate(ctx, func(context.Context, []float32, []float32, float32) ([]float32, error) {
			v := make([]float32, tc.n)
			v[tc.offset] = -1
			return v, nil
		}))
		if seen != 2 || !cleared || draw.Latent[tc.offset] != 1 {
			t.Fatal("preview changed the draw or missed the end of sampling")
		}
	}
}
