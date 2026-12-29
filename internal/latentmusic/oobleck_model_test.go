//go:build modeltest

package latentmusic

import (
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/graphruntime"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

func TestACEStepOobleckVAEParity(t *testing.T) {
	root, dir, capture := loadACECapture(t)
	s := testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, s.Close()) }()
	for _, r := range capture.Runs {
		t.Run(r.Name, func(t *testing.T) {
			lat := testcheck.Must(r.Tensors["final"].Load(dir, r.Name+"-final.f32"))(t)
			ref := testcheck.Must(r.Tensors["pcm"].Load(dir, r.Name+"-pcm.f32"))(t)
			frames := r.Tensors["final"].Shape[1]
			const samples = 30 * 48000
			for _, chunk := range []int{frames, frames / 2} {
				start := time.Now()
				got := testcheck.Must(decodeStereo(t.Context(), s, filepath.Join(root, "vae"), lat, chunk))(t)
				if len(got) != samples*2 {
					t.Fatal("wrong sample count", len(got))
				}
				t.Logf("chunk %d wall %s", chunk, time.Since(start))
				for ch := range 2 {
					want := ref[ch*samples:][:samples]
					values := got[ch*samples:][:samples]
					peak := math.Max(math.Abs(float64(slices.Min(want))), math.Abs(float64(slices.Max(want))))
					delta := testcheck.MaxAbsDiff(values, want)
					boundary := func(x []float32) []float32 { return x[samples/2-48000/25 : samples/2+48000/25] }
					seam := testcheck.MaxAbsDiff(boundary(values), boundary(want))
					var ss, power float64
					for i, x := range want {
						d := float64(x - values[i])
						ss += d * d
						power += float64(x) * float64(x)
					}
					t.Logf("channel %d, peak %g, max error %g, boundary %g, relative L2 %g", ch, peak, delta, seam, math.Sqrt(ss/power))
					// The widest seven-tap residual convolution sums 7*1024
					// products. Budget one F32 accumulation of that length at
					// peak amplitude for reordering those sums across the taps.
					const products = 7 * 1024
					testcheck.RequireRounded(t, "decoded stereo", values, want, products, 0, peak)
					// Check energy over the full signal too, using the same
					// rounding budget in quadrature for the RMS error.
					if !(ss <= power*products*roundoff.F32*roundoff.F32) {
						t.Fatal("waveform energy differs")
					}
				}
			}
		})
	}
}
