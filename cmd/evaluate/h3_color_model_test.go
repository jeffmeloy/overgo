//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

// experiments/h3-video/long-controls/color/control.go recorded the two
// terminal shots again at d680661dc. Each cold replay matches the original
// encoded clip. Keep the native first pass (already corrected toward a1)
// and first-pass audio. On the refined latent, try the same drift operator
// with either a1's fixed first-pass statistics or a1's refinement statistics.
// A separate decode starts five latent frames before the seven held ones.
func TestH3ChainColorDrift(t *testing.T) {
	dir := chainDir(t)
	ids := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, "color", "control.go")))(t).DigestHex()
	read := func(name string, original string) []chainFrame {
		path := filepath.Join(dir, name+".mp4")
		lastID := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
		ids += lastID
		if original != "" {
			pinShotFixtures(t, map[string]string{filepath.Join(dir, original, "clip.mp4"): lastID})
		}
		return chainPicture(t, path, chainFrames)
	}
	first := readChainJoin(t, "reference", nil, read("a1/clip", ""))
	var steady, sunset [4]chainReading
	for i, hop := range []string{"a5", "b5"} {
		prev := read(hop[:1]+"4/clip", "")
		var baseVariation, basePeak float64
		for j, arm := range []string{"cold", "pass-one", "refine", "history"} {
			name := "color/" + hop + "-" + arm
			var original string
			if arm == "cold" {
				original = hop
			}
			frames := read(name, original)
			r := readChainJoin(t, name, prev, frames)
			var variation, worst float64
			for k := chainHeld + 1; k < len(frames); k++ {
				d := math.Abs(frames[k].backdrop[0] - frames[k-1].backdrop[0])
				variation += d
				worst = max(worst, d)
			}
			t.Logf("%s backdrop temporal variation %.4f peak step %.4f", name, variation, worst)
			// With 17 latent frames, excluding seven at each edge leaves
			// three. The ramp is zero at either end, so the whole adjustment
			// hits a single latent. A better average can hide a pulse.
			switch arm {
			case "cold":
				baseVariation, basePeak = variation, worst
			case "pass-one", "refine":
				if !(variation > baseVariation && worst > basePeak) {
					t.Fatalf("%s no longer increases flicker, reassess correction", name)
				}
			}
			if i == 0 {
				steady[j] = r
			} else {
				sunset[j] = r
			}
		}
	}
	for j, r := range steady {
		y := math.Abs(first.color[0] - r.color[0])
		uv := math.Hypot(first.color[1]-r.color[1], first.color[2]-r.color[2])
		warmth := sunset[j].color[2] - r.color[2]
		t.Logf("arm %d absolute ΔY %.4f chroma distance %.4f sunset ΔV %.4f", j, y, uv, warmth)
		if j == 1 || j == 2 {
			if !(y < math.Abs(first.color[0]-steady[0].color[0]) && warmth > sunset[0].color[2]-steady[0].color[2]) {
				t.Fatal("reassess steady and intentional colour changes")
			}
		}
	}
	if digest := artifact.SHA256Hex([]byte(ids)); digest != "56f9ade3aa0e6111f8f1977653a34a39b7eac33f32603fc930b55ba97b92b3a3" {
		t.Fatal(digest)
	}
}
