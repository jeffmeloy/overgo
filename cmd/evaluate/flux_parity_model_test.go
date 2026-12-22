//go:build modeltest

package main

import (
	"image"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestFluxDevParity replays the inspected BookStudio card and both cup
// seeds. The two edits take the same server portrait as their input.
func TestFluxDevParity(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "flux-dev")
	checkStillFiles(t, base, "cards/SHA256SUMS", "3f16436249735b2d6261d8b1b4890e61f754fc82f83e91f7e52386e858193a26")
	for _, c := range []struct {
		dir, server, subject string
		count                int
	}{
		{"krea-packed-3e9addec", "krea-stock", "red cup", 2},
		{"kontext-setup", "kontext-stock", "cup to blue", 2},
		{"cards/krea-native", "cards/krea-stock", "red field jacket", 1},
		{"cards/kontext-native", "cards/kontext-stock", "full-length standing photograph", 1},
	} {
		variant := "krea-dev"
		width := 1024
		if strings.Contains(c.server, "kontext") {
			variant = "kontext-dev"
			width = 768
		}
		checkFluxPair(t, filepath.Join(base, c.dir), filepath.Join(base, c.server), variant, c.subject, image.Rect(0, 0, width, 1024), c.count)
	}
}

func checkFluxPair(t *testing.T, dir, server, variant, subject string, bounds image.Rectangle, count int) {
	t.Helper()
	peak, limit := stillPeak(t, dir+".vram"), stillPeak(t, filepath.Join(server, "vram"))
	if peak > limit {
		t.Errorf("%s peak %d > %d MiB", dir, peak, limit)
	}
	for i := range count {
		seed := strconv.Itoa(42 + i)
		native := filepath.Join(dir, []string{"", "warm"}[i])
		record := filepath.Join(server, seed+".json")
		var job struct {
			Request struct {
				Prompt              string
				Width, Height, Seed int
				Refs                [][]byte `json:"ref_images"`
				Params              struct {
					Steps int `json:"sample_steps"`
				} `json:"sample_params"`
			}
		}
		testcheck.NoError(t, jsonfile.Decode(record, &job))
		r := job.Request
		if !strings.Contains(r.Prompt, subject) || r.Width != bounds.Dx() || r.Height != bounds.Dy() || r.Seed != 42+i || r.Params.Steps != flowRecipes[variant].steps {
			t.Fatal("unexpected server request", record)
		}
		var held flowReceipt
		testcheck.NoError(t, readFlow(native, r.Prompt, r.Width, r.Height, uint64(r.Seed), variant, true, &held))
		if len(held.References) != len(r.Refs) {
			t.Fatal("different reference count")
		}
		for j, ref := range r.Refs {
			if artifact.SHA256Hex(ref) != held.References[j].DigestHex() {
				t.Fatal("different reference or order", j)
			}
		}
		checkStillTiming(t, filepath.Join(native, "render.json"), record, i > 0, len(r.Refs) > 0)
		a := flowPixelsAt(t, filepath.Join(native, "output.png"), bounds)
		b := flowPixelsAt(t, filepath.Join(server, seed+".png"), bounds)
		delta := flowSquaredError(a, b)
		t.Logf("%s seed %s RGB RMSE %.5f", dir, seed, math.Sqrt(float64(delta)/float64(r.Width*r.Height*3))/255)
		if count == 1 {
			// The inspected red jacket fills the lower portrait. After zooming
			// out it ends above the dark trousers, with both boots in frame.
			var red [2]int
			for j, y := range []int{r.Height / 2, 7 * r.Height / 8} {
				for x := r.Width / 4; x < 3*r.Width/4; x++ {
					at := 4 * (y*r.Width + x)
					red[j] += int(a[at]) - int(a[at+2])
				}
			}
			if len(r.Refs) == 0 && red[1] <= 0 || len(r.Refs) > 0 && (red[0] <= 0 || red[1] >= red[0]) {
				t.Errorf("wrong jacket or framing %v", red)
			}
		}
		if count == 2 && delta >= flowSquaredError(a, flowPixelsAt(t, filepath.Join(server, strconv.Itoa(43-i)+".png"), bounds)) {
			t.Errorf("%s no closer to matching seed than swapped", native)
		}
	}
}

// TestKleinGenerationParity compares the same four-step requests with
// 532d2c15c4. Handles differ in the wide pair. Both square pairs retain
// the right-side handle. All four inspected scenes have a red cup on wood.
func TestKleinGenerationParity(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b")
	checkStillFiles(t, base, "half-ready/generation.sha256", "23d89f078f3aab221906019c6034398cc4a3cf32ee6d770cc83e881b7a443116")
	for _, c := range []struct {
		size, stock string
		w, h        int
	}{
		{"1344x768", "wide-four-stock", 1344, 768},
		{"1024x1024", "square-stock", 1024, 1024},
	} {
		dir := filepath.Join(base, "half-ready", c.size)
		bounds := image.Rect(0, 0, c.w, c.h)
		checkFluxPair(t, dir, filepath.Join(base, c.stock), "klein", "red cup", bounds, 2)
		for _, sub := range []string{"", "warm"} {
			got := flowPixelsAt(t, filepath.Join(dir, sub, "output.png"), bounds)
			at := 4 * ((c.h/2)*c.w + c.w/2)
			if got[at] <= max(got[at+1], got[at+2]) {
				t.Error("missing red cup", c.size, sub)
			}
		}
	}
}
