package latentimage

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// TestZImageDecoderInput checks FLUX.1 denormalization at 532d2c15c4 on a rectangular grid.
func TestZImageDecoderInput(t *testing.T) {
	const area = 2 * 3
	latent := make([]float32, 16*area)
	for i := range latent {
		latent[i] = float32(i-32) / 32
	}
	original := slices.Clone(latent)
	got := zImageDecoderInput(latent)
	if !slices.Equal(latent, original) {
		t.Fatal("decoder changed the sampler latent")
	}
	for pos := range area {
		for ch := range 16 {
			want := original[ch*area+pos]/float32(0.3611) + float32(0.1159)
			if got[pos*16+ch] != want {
				t.Fatalf("pixel %d channel %d got %g, want %g", pos, ch, got[pos*16+ch], want)
			}
		}
	}
}

func TestZImageDecoderRejectsInvalidLatentsBeforeLoadingWeights(t *testing.T) {
	bad := make([]float32, 16)
	bad[1] = float32(math.NaN())
	for _, tc := range []struct {
		w, h   int
		latent []float32
	}{
		{0, 8, nil}, {9, 8, make([]float32, 16)}, {8, 16, make([]float32, 16)}, {8, 8, bad},
	} {
		if _, err := new(ZImageDenoiser).decode(t.Context(), "", tc.w, tc.h, tc.latent); err == nil || !strings.Contains(err.Error(), "invalid latent") {
			t.Fatalf("decoder accepted %dx%d length %d: %v", tc.w, tc.h, len(tc.latent), err)
		}
	}
}
