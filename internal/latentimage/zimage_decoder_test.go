package latentimage

import (
	"bytes"
	"image/png"
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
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

func TestZImagePNGQuantization(t *testing.T) {
	data := testcheck.Must(fluxPNG([]float32{0.5 / 255, 2.5 / 255, 1}, 1, 1))(t)
	pic := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
	if r, g, b, _ := pic.At(0, 0).RGBA(); r != 257 || g != 3*257 || b != 65535 {
		t.Fatalf("RGB = %d %d %d", r, g, b)
	}
}

func TestFluxPNGPreservesHalfSteps(t *testing.T) {
	// Compare the direct byte conversion with the former unit-float round
	// trip at every half step and the adjacent float32 values.
	pixels := []float32{-1, 0, 2}
	for i := range 255 {
		half := (float32(i) + 0.5) / 255
		pixels = append(pixels, math.Nextafter32(half, 0), half, math.Nextafter32(half, 1))
	}
	unit := make([]float32, len(pixels))
	for i, v := range pixels {
		unit[i] = float32(math.Floor(float64(v*255+0.5))) / 255
	}
	want, _, _, err := media.EncodeUnitRGBPNG(unit, 16, 16)
	testcheck.NoError(t, err)
	original := slices.Clone(pixels)
	got := testcheck.Must(fluxPNG(pixels, 16, 16))(t)
	if !bytes.Equal(got, want) {
		t.Fatal("FLUX PNG differs from the unit-float round trip")
	}
	if !slices.Equal(pixels, original) {
		t.Fatal("FLUX PNG quantization overwrote the decoder output")
	}
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(-1)), math.MaxFloat32} {
		if _, err := fluxPNG([]float32{0, v, 1}, 1, 1); err == nil {
			t.Fatalf("accepted a non-finite scaled sample from %v", v)
		}
	}
}

// TestZImageInitImage checks the two seeded passes of pipeline/image.cpp at
// 532d2c15c4 against its PhiloxRNG, Gaussian sample and DiscreteFlowDenoiser.
func TestZImageInitImage(t *testing.T) {
	s := turboSession{width: 32, height: 16, profile: Profile{
		Turbo: &turboPolicy{Shift: 3}, Sampling: samplingPolicy{TrainTimesteps: 1000, DefaultSteps: 8},
	}}
	fresh := FlowDraw{Noise: []float32{1, 2, 3}}
	s.initialize(&fresh)
	sigmas := []float32{1, 0.947426498, 0.882498145, 0.800279796, 0.692804456, 0.54632163, 0.334886909, 0.00299419439, 0}
	if !slices.Equal(fresh.Sigmas, sigmas) || !slices.Equal(fresh.Latent, fresh.Noise) {
		t.Fatal("text-only initialization changed")
	}
	// Eight pixels, each holding sixteen means then sixteen log variances.
	moments := make([]float32, 8*32)
	for i := range 8 {
		for c := range 16 {
			moments[32*i+c] = float32(16*i+c)/32 - .5
		}
		moments[32*i+16], moments[32*i+17] = -40, 30
	}
	s.strength = 0.7
	testcheck.NoError(t, s.setMoments(moments, s.width, s.height))
	if s.std[0] != float32(math.Exp(-15)) || s.std[8] != float32(math.Exp(10)) {
		t.Fatal("log variance was not clamped before taking the standard deviation")
	}
	// Feed the pinned Philox normals directly to isolate the float32 mixing
	// operations from differences in Box-Muller rounding.
	indices := []int{0, 7, 8, 16, 127}
	for _, tc := range []struct {
		seed        int64
		noise, want []float32
	}{
		{42, []float32{0.194018871, -0.817524731, 0.527964652, -0.714518964, -0.678426385},
			[]float32{0.145088702, -0.599091947, 493.866913, -0.684359372, -0.485234439}},
		{43, []float32{1.99826455, -2.18809223, -0.135730788, 1.65115035, 0.799780905},
			[]float32{1.73733222, -1.80861521, -126.996025, 1.50371456, 0.882000983}},
	} {
		draw := FlowDraw{Noise: make([]float32, 8*16)}
		for j, i := range indices {
			draw.Noise[i] = tc.noise[j]
		}
		s.initialize(&draw)
		if !slices.Equal(draw.Sigmas, sigmas[2:]) {
			t.Fatalf("seed %d: wrong schedule %v", tc.seed, draw.Sigmas)
		}
		for j, i := range indices {
			if got := draw.Latent[i]; got != tc.want[j] {
				t.Errorf("seed %d latent[%d] = %g, want %g", tc.seed, i, got, tc.want[j])
			}
		}
	}
}
