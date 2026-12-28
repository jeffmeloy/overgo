package audiodsp

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

type spectrumEditor interface {
	ReconstructEdited(context.Context, [][]float32, int, *Workspace, func(int, []complex128) error) ([]float32, error)
}

func editedFrontend(t testing.TB, config FrontendConfig) spectrumEditor {
	t.Helper()
	plan := testcheck.Must(NewFrontend(config, 1<<20))(t)
	editor, ok := any(plan).(spectrumEditor)
	if !ok {
		t.Fatal("frontend cannot reconstruct edits to complex STFT bins")
	}
	return editor
}

func TestInverseSpectrumAcceptsEditedBins(t *testing.T) {
	// Five-sample Hann centered in a seven-point FFT. The last window
	// contains only three real samples. The highest positive bin has a pair.
	for _, padding := range []string{"reflect", "zero"} {
		t.Run(padding, func(t *testing.T) {
			c := testFrontendConfig()
			c.FFTLength, c.FrameSpan, c.WindowOffset = 7, 7, 1
			c.Geometry.WindowSamples = 5
			c.PadLeft, c.PadRight, c.Padding = 3, 3, padding
			editor := editedFrontend(t, c)
			x := []float32{1, -.5, .25, .75, -.25, .5, 0, -.75, .125}
			original := slices.Clone(x)
			seen := 0
			edit := func(frame int, bins []complex128) error {
				if frame != seen || len(bins) != 4 || cap(bins) != len(bins) {
					t.Fatalf("frame %d want %d, bins %d/%d", frame, seen, len(bins), cap(bins))
				}
				seen++
				bins[0] += complex(float64(frame)/4, 1)
				bins[1] = 0
				bins[3] *= .25 + .5i
				return nil
			}
			got := testcheck.Must(editor.ReconstructEdited(t.Context(), [][]float32{x[:1], nil, x[1:7], x[7:]}, c.SampleRate, &Workspace{}, edit))(t)
			if seen != 5 || !slices.Equal(x, original) {
				t.Fatalf("frames=%d input=%v", seen, x)
			}
			// Direct double-precision sums are compared at float32 output precision.
			testcheck.RequireWithin(t, "edited inverse", got, directEditedSignal(x, padding), roundoff.F32Epsilon)
		})
	}

	t.Run("stereo masked band", func(t *testing.T) {
		c := testFrontendConfig()
		c.Geometry.WindowSamples, c.Geometry.HopSamples = 8, 4
		c.Window, c.WindowOffset, c.PadLeft, c.PadRight = "rectangular", 0, 0, 0
		editor := editedFrontend(t, c)
		// Keep the fundamental in quadrature across channels, rotate both
		// by a quarter cycle and remove DC, the second harmonic and Nyquist.
		var channels [2]Workspace
		for channel := range channels {
			x, want := make([]float32, 12), make([]float64, 12)
			for i := range x {
				angle := 2*math.Pi*float64(i)/8 + float64(channel)*math.Pi/2
				x[i] = float32(math.Cos(angle) + .25*math.Cos(2*angle) + .5 + .125*math.Cos(math.Pi*float64(i)))
				want[i] = -math.Sin(angle)
			}
			got := testcheck.Must(editor.ReconstructEdited(t.Context(), [][]float32{x}, c.SampleRate, &channels[channel], func(_ int, bins []complex128) error {
				bins[0], bins[1] = 0, 1i*bins[1]
				clear(bins[2:])
				return nil
			}))(t)
			// Two float32 stores, three butterfly stages per FFT (complex
			// multiply and add), then overlap and division. The conjugate
			// pair contributes at most twice the input amplitude bound.
			testcheck.RequireRounded(t, "quarter cycle", got, want, 2, 2*3*4+2, 2*(1+.25+.5+.125))
		}
	})

	t.Run("alignment and reuse", func(t *testing.T) {
		c := testFrontendConfig()
		editor := editedFrontend(t, c)
		var w Workspace
		x := make([]float32, 11)
		chunks := [][]float32{x}
		halve := func(_ int, bins []complex128) error {
			for k := range bins {
				bins[k] *= .5
			}
			return nil
		}
		run := func() []float32 {
			y := testcheck.Must(editor.ReconstructEdited(t.Context(), chunks, c.SampleRate, &w, halve))(t)
			return y
		}
		for _, at := range []int{0, 5, len(x) - 1} {
			x[at] = 1
			got := run()
			x[at] = .5
			testcheck.RequireWithin(t, "zero delay", got, x, roundoff.F32)
			x[at] = 0
		}
		testcheck.RequireWithin(t, "silence", run(), x, 0)
		if n := testing.AllocsPerRun(100, func() { run() }); n != 0 {
			t.Fatalf("steady-state allocations %g, want zero", n)
		}
	})

	t.Run("refuse partial results", func(t *testing.T) {
		c := testFrontendConfig()
		editor := editedFrontend(t, c)
		var w Workspace
		x := [][]float32{{1, 2, 3, 4, 5, 6}}
		stop := errors.New("stop editing")
		got, err := editor.ReconstructEdited(t.Context(), x, c.SampleRate, &w, func(frame int, _ []complex128) error {
			if frame == 1 {
				return stop
			}
			return nil
		})
		if got != nil || !errors.Is(err, stop) {
			t.Fatalf("aborted edit returned %v, %v", got, err)
		}
		got, err = editor.ReconstructEdited(t.Context(), x, c.SampleRate, &w, func(_ int, bins []complex128) error {
			bins[4] = complex(0, math.NaN())
			return nil
		})
		if got != nil || err == nil {
			t.Fatal("accepted non-finite Nyquist edit")
		}
	})
}

// directEditedSignal computes both full transforms by definition with explicit
// padding, positive and negative frequencies and an independent Hann formula.
func directEditedSignal(x []float32, padding string) []float64 {
	padded := make([]float32, len(x)+4)
	copy(padded[2:], x)
	if padding == "reflect" {
		padded[0], padded[1] = x[2], x[1]
		padded[len(x)+2], padded[len(x)+3] = x[len(x)-2], x[len(x)-3]
	}
	var window [5]float64
	for i := range window {
		s := math.Sin(math.Pi * float64(i) / 5)
		window[i] = s * s
	}
	y, weight := make([]float64, len(x)), make([]float64, len(x))
	for start := 0; start+5 <= len(padded); start += 2 {
		var spectrum [7]complex128
		for k := range spectrum {
			for i, w := range window {
				spectrum[k] += complex(float64(padded[start+i])*w, 0) * cmplx.Rect(1, -2*math.Pi*float64(k*(i+1))/7)
			}
		}
		spectrum[0] += complex(float64(start)/8, 0)
		spectrum[1], spectrum[6] = 0, 0
		spectrum[3] *= .25 + .5i
		spectrum[4] *= .25 - .5i
		for i, w := range window {
			j := start + i - 2
			if j < 0 || j >= len(x) {
				continue
			}
			for k, value := range spectrum {
				y[j] += w * real(value*cmplx.Rect(1, 2*math.Pi*float64(k*(i+1))/7)) / 7
			}
			weight[j] += w * w
		}
	}
	for i := range y {
		y[i] /= weight[i]
	}
	return y
}
