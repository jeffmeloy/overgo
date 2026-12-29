//go:build modeltest

package latentmusic

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/evaluation"
	"overgo/internal/graphruntime"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

func TestACEStepTurboEndToEndParity(t *testing.T) {
	root, dir, capture := loadACECapture(t)
	cases := loadACECases(t, dir)
	turboSteps := len(turboSchedule()) - 1
	if len(capture.Runs) != len(cases) {
		t.Fatal("missing reference cases")
	}
	for i, r := range capture.Runs {
		t.Run(r.Name, func(t *testing.T) {
			p := cases[i]
			grid := turboSchedule()
			if !slices.Equal(r.Steps, grid[:turboSteps]) {
				t.Fatal("distillation schedule changed", r.Steps)
			}
			s := testcheck.Must(graphruntime.NewResidentSession(0))(t)
			defer func() { testcheck.NoError(t, s.Close()) }()
			seen := map[string][]float32{}
			observe := func(name string, x []float32) {
				if _, ok := seen[name]; ok {
					t.Fatal("duplicate step", name)
				}
				seen[name] = slices.Clone(x)
			}
			render := func(label string, record observeStage) (turboInput, []float32) {
				start := time.Now()
				plan := testcheck.Must(planTurbo(t.Context(), s, root, p, r.Seed, r.Name == "instrumental", Greedy))(t)
				in := testcheck.Must(plan.encode(t.Context(), s, root))(t)
				latent := testcheck.Must(in.denoise(t.Context(), s, filepath.Join(root, "acestep-v15-turbo"), record))(t)
				pcm := testcheck.Must(turboStereo(t.Context(), s, root, latent))(t)
				elapsed := time.Since(start)
				stats := testcheck.Must(s.Stats())(t)
				t.Log(label, "wall", elapsed, "session peak device bytes", stats.Device.PeakBytes, "held", stats.HeldBytes)
				if len(pcm) != 2*48000*p.Duration || stats.HeldBytes != 0 {
					t.Fatal("wrong duration or unreleased weights")
				}
				if !slices.Equal(in.codes, r.Codes) {
					t.Fatal("semantic planner diverged")
				}
				return in, pcm
			}
			in, pcm := render("cold", observe)
			references := func(name string) []float32 {
				return testcheck.Must(r.Tensors[name].Load(dir, r.Name+"-"+name+".f32"))(t)
			}
			compare := func(name string, y, want []float32, terms int) {
				if len(y) != len(want) {
					t.Fatalf("%s length %d want %d", name, len(y), len(want))
				}
				var ss, ref float64
				for j, v := range y {
					d := float64(v - want[j])
					ss += d * d
					ref += float64(want[j]) * float64(want[j])
				}
				t.Logf("%s: relative L2 %.7g cosine %.9f", name, math.Sqrt(ss/ref), evaluation.Cosine(y, want))
				if !(ss <= ref*float64(terms)*roundoff.BF16*roundoff.BF16) {
					t.Errorf("%s outside BF16 budget", name)
				}
			}
			// Accumulate a BF16 rounding per residual branch (self,
			// cross, MLP) per block per step in quadrature. Check both
			// channels independently under the same normalized bound.
			terms := 24 * 3 * turboSteps
			if len(seen) != 3+turboSteps*2 {
				t.Fatal("incomplete trace", len(seen))
			}
			compare("condition", seen["condition"], references("condition"), 0)
			compare("hints", seen["hints"], references("hints"), 4)
			for j := range turboSteps {
				x, v := fmt.Sprintf("x%d", j), fmt.Sprintf("v%d", j)
				compare(x, seen[x], references(x), 24*3*j)
				compare(v, seen[v], references(v), terms)
			}
			compare("final", seen["final"], references("final"), terms)
			ref := references("pcm")
			for ch := range 2 {
				lo, hi := ch*len(pcm)/2, (ch+1)*len(pcm)/2
				compare(fmt.Sprintf("pcm%d", ch), pcm[lo:hi], ref[lo:hi], 24*3*turboSteps)
			}
			if i == 0 {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				_, err := in.denoise(ctx, s, filepath.Join(root, "acestep-v15-turbo"), func(name string, _ []float32) {
					if name == "v0" {
						cancel()
					}
				})
				if !errors.Is(err, context.Canceled) || testcheck.Must(s.Stats())(t).HeldBytes != 0 {
					t.Fatal("cancellation failed", err)
				}
			}
			_, warm := render("warm", nil)
			if !slices.Equal(pcm, warm) {
				t.Fatal("same-session stereo replay changed")
			}
		})
	}
}
