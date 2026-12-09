package speechsynth

import (
	"math"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// Codec-ladder tolerances: the reference port's committed gates
// (adaptive speech_flow_synthesis_test.go / research_test.go), each derived
// from its stage's compute depth:
//
//	1e-4  upsample — one depthwise k=32 transpose conv of BF16 weights.
//	5e-4  decoder transformer — two pre-norm layers of reordered f32 GEMMs.
//	1e-3  SEANet decode / decode-from-latent PCM — the deep conv stack.
//	2e-2  generated e2e PCM — closed-loop latent divergence (1e-2 per frame
//	      gate) pushed through the quantizer projection and codec.
//	1e-3  PCM rms — energy statistic of the same tensors.
//
// The reference-wav gate is a triangle bound: this port and the adaptive
// port each gate 2e-2 elementwise against the SAME torch reference PCM, and
// the committed wav quantizes adaptive's samples to PCM16 (+2^-15).
const (
	tolUpsample    = 1e-4
	tolCodecTr     = 5e-4
	tolSeanetPCM   = 1e-3
	tolE2EPCM      = 2e-2
	tolPCMRMS      = 1e-3
	tolRefWavPCM   = 2*tolE2EPCM + 1.0/(1<<15)
	e2eTempWavName = "overgo_pockettts_e2e.wav"
)

type g5Golden struct {
	LatentIn goldenTensor `json:"latent_in"`
	Stages   map[string]struct {
		In  *goldenTensor `json:"in"`
		Out goldenTensor  `json:"out"`
	} `json:"stages"`
	PCM goldenSummary `json:"pcm"`
}

func pcmRMS(pcm []float32) float64 {
	var rms float64
	for _, v := range pcm {
		rms += float64(v) * float64(v)
	}
	return math.Sqrt(rms / float64(len(pcm)))
}

// TestResamplePolyMatchesSciPy gates the input-side polyphase resampler
// against the scipy golden (ladder g9). Bound: each output is one FIR dot
// product over the fixture's taps in f32 against the f64 golden — four
// sigma of ulp32*sqrt(taps) accumulation rounding on a unit-scale signal
// (the reference port's accumParityF32Tol derivation).
func TestResamplePolyMatchesSciPy(t *testing.T) {
	g := loadFixture[struct {
		Up   int       `json:"up"`
		Down int       `json:"down"`
		Taps []float64 `json:"taps"`
		X    []float64 `json:"x"`
		Y    []float64 `json:"y"`
	}](t, "fixtures/pockettts/g9_resample.json")
	got := testcheck.Must(media.ResamplePoly(t.Context(), nil, f32of(g.X), g.Up, g.Down, g.Taps))(t)
	const ulp32 = 1.0 / (1 << 23)
	tol := 4 * ulp32 * math.Sqrt(float64(len(g.Taps)))
	requireWithin(t, "resample_poly", got, g.Y, tol)
}
