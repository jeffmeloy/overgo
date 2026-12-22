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
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "flux-dev")
	checkStillFiles(t, base, "cards/SHA256SUMS", "3f16436249735b2d6261d8b1b4890e61f754fc82f83e91f7e52386e858193a26")
	const cards = "51156b7ffd7f025af2f580f3aa8281fa034e6d00"
	for _, c := range []struct {
		dir, server, subject, commit string
		count                        int
	}{
		{"krea-packed-3e9addec", "krea-stock", "red cup", "3e9addec67800c28ceb06b91fa2da6ef37cb744e", 2},
		{"kontext-setup", "kontext-stock", "cup to blue", cards, 2},
		{"cards/krea-native", "cards/krea-stock", "red field jacket", cards, 1},
		{"cards/kontext-native", "cards/kontext-stock", "full-length standing photograph", cards, 1},
	} {
		variant := "krea-dev"
		width := 1024
		if strings.Contains(c.server, "kontext") {
			variant = "kontext-dev"
			width = 768
		}
		checkFluxPair(t, filepath.Join(base, c.dir), filepath.Join(base, c.server), variant, c.subject, c.commit, image.Rect(0, 0, width, 1024), c.count)
	}
}

func checkFluxPair(t *testing.T, dir, server, variant, subject, commit string, bounds image.Rectangle, count int) {
	t.Helper()
	peak, limit := stillPeak(t, dir+".vram"), stillPeak(t, filepath.Join(server, "vram"))
	if peak > limit {
		t.Errorf("%s peak %d > %d MiB", dir, peak, limit)
	}
	for i := range count {

		native := filepath.Join(dir, []string{"", "warm"}[i])
		a, b, refs := readFluxPair(t, native, server, variant, subject, commit, bounds, 42+i, i != 0)
		delta := flowSquaredError(a, b)
		if variant != "klein" && count == 1 {
			width, height := bounds.Dx(), bounds.Dy()
			// The inspected red jacket fills the lower portrait. After zooming
			// out it ends above the dark trousers, with both boots in frame.
			var red [2]int
			for j, y := range []int{height / 2, 7 * height / 8} {
				for x := width / 4; x < 3*width/4; x++ {
					at := 4 * (y*width + x)
					red[j] += int(a[at]) - int(a[at+2])
				}
			}
			if refs == 0 && red[1] <= 0 || refs > 0 && (red[0] <= 0 || red[1] >= red[0]) {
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
	roots := replayRoots(t)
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
		checkFluxPair(t, dir, filepath.Join(base, c.stock), "klein", "red cup", kleinHalfBase, bounds, 2)
		for _, sub := range []string{"", "warm"} {
			got := flowPixelsAt(t, filepath.Join(dir, sub, "output.png"), bounds)
			at := 4 * ((c.h/2)*c.w + c.w/2)
			if got[at] <= max(got[at+1], got[at+2]) {
				t.Error("missing red cup", c.size, sub)
			}
		}
	}
}

func readFluxPair(t *testing.T, native, server, variant, subject, commit string, bounds image.Rectangle, seedNumber int, warm bool) ([]byte, []byte, int) {
	t.Helper()
	seed := strconv.Itoa(seedNumber)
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
	if !strings.Contains(r.Prompt, subject) || r.Width != bounds.Dx() || r.Height != bounds.Dy() || r.Seed != seedNumber || r.Params.Steps != flowRecipes[variant].steps {
		t.Fatal("unexpected server request", record)
	}
	var held flowReceipt
	testcheck.NoError(t, readFlow(native, commit, r.Prompt, r.Width, r.Height, uint64(r.Seed), variant, true, &held))
	if len(held.References) != len(r.Refs) {
		t.Fatal("different reference count")
	}
	for j, ref := range r.Refs {
		if artifact.SHA256Hex(ref) != held.References[j].DigestHex() {
			t.Fatal("different reference or order", j)
		}
	}
	checkStillTiming(t, filepath.Join(native, "render.json"), record, warm, len(r.Refs) > 0)
	a := flowPixelsAt(t, filepath.Join(native, "output.png"), bounds)
	b := flowPixelsAt(t, filepath.Join(server, seed+".png"), bounds)
	delta := flowSquaredError(a, b)
	t.Logf("%s seed %s RGB RMSE %.5f", native, seed, math.Sqrt(float64(delta)/float64(r.Width*r.Height*3))/255)

	return a, b, len(r.Refs)
}

// TestKleinEditParity scores input preservation separately from agreement.
// With conflicting examples seed 43 can select picture two on both engines.
func TestKleinEditParity(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b")
	checkStillFiles(t, base, "half-ready/edits.sha256", "14e694decf542742e2db1adc23076ca50f55d3691a6aab6a0d466bbf6456f333")
	checkStillFiles(t, base, "order/SHA256SUMS", "3ad9d47ef044cf2eb102f8fc60fa4c204c9f158d795443caa81eb60712e331a9")
	first, second := flowPixels(t, filepath.Join(base, "stock/42.png")), flowPixels(t, filepath.Join(base, "stock/43.png"))
	bounds := image.Rect(0, 0, 1344, 768)
	for _, r := range []int{1, 2, 3, 4} {
		n := strconv.Itoa(r)
		check := func(native, server, subject string, seed int, warm bool) {
			a, b, refs := readFluxPair(t, native, server, "klein", subject, kleinHalfBase, bounds, seed, warm)
			if refs != r || flowSquaredError(a, b) >= min(flowSquaredError(a, first), flowSquaredError(b, first)) {
				t.Fatal("mismatched sources or edit", native)
			}
			followsFirst := func(p []byte) bool { return flowSquaredError(p, first) < flowSquaredError(p, second) }
			if followsFirst(a) != followsFirst(b) || (seed == 42 || r == 1) && !followsFirst(a) {
				t.Errorf("scene identity differs %s", native)
			}
			if !followsFirst(a) {
				t.Logf("%s both followed the second scene", native)
			}
			// A rectangle across the cup center in either composition.
			for _, p := range [][]byte{a, b} {
				red, blue := 0, 0
				for y := bounds.Dy() / 2; y < 3*bounds.Dy()/5; y++ {
					for x := bounds.Dx() / 2; x < 3*bounds.Dx()/5; x++ {
						at := 4 * (y*bounds.Dx() + x)
						red += int(p[at])
						blue += int(p[at+2])
					}
				}
				if blue <= red {
					t.Error("missing blue edit", native)
				}
			}
		}
		if r == 1 || r == 4 {
			dir, server := filepath.Join(base, "half-ready-"+n+"-native"), filepath.Join(base, "paired-"+n+"-stock")
			if stillPeak(t, dir+".vram") > stillPeak(t, filepath.Join(server, "vram")) {
				t.Error("peak exceeds server", dir)
			}
			for i, sub := range []string{"", "warm"} {
				check(filepath.Join(dir, sub), server, "first picture to blue", 42+i, i != 0)
			}
		} else {
			check(filepath.Join(base, "first-"+n+"-native"), filepath.Join(base, "first-"+n+"-stock"), "first picture to blue", 42, false)
		}
		if r > 1 {
			check(filepath.Join(base, "ordered-"+n+"-native"), filepath.Join(base, "ordered-"+n+"-stock"), "Edit only image 1", 43, false)
		}
	}
}
