//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

const longFrames = 107

var chainHops = [...]string{"a1", "a2", "a3", "a4", "a5", "b3", "b4", "b5"}

func chainParent(name string) string {
	if name == "b3" {
		return "a2"
	}
	return name[:1] + string(name[1]-1)
}

type spanReading struct {
	y, u, v, variation, peak, detail, movement, seam float64
}

// Use exactly the retained span. Include the transition from the actual
// preceding shot in the flicker measurement, even on the sunset branch.
func measureSpan(frames []chainFrame, last chainFrame) spanReading {
	var r spanReading
	n := float64(len(frames) - chainHeld)
	if last.y == nil {
		last = frames[chainHeld-1]
	}
	for i, f := range frames[chainHeld:] {
		r.y += f.backdrop[0] / n
		r.u += f.backdrop[1] / n
		r.v += f.backdrop[2] / n
		change := math.Abs(f.backdrop[0] - last.backdrop[0])
		r.variation += change
		r.peak = max(r.peak, change)
		r.detail += f.detail / n
		d, _ := chainDifference(last, f)
		if i == 0 {
			r.seam = d
		} else {
			r.movement += d / (n - 1)
		}
		last = f
	}
	return r
}

// At 107 frames only the last seven refined latents carry to refinement
// of the next hop. Both arms leave those and the entire first pass alone.
// At 56 frames compare isolated first passes on matched original guides.
// Removing the central correction there can change a subsequent guide,
// so those paired replays do not predict a full uncorrected chain.
func TestH3ChainColorSpan(t *testing.T) {
	dir := chainDir(t)
	span := filepath.Join(dir, "span")
	var ids string
	pin := func(path string) {
		ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
	}
	pin(filepath.Join(span, "arms.go"))
	shots := map[string]chainShot{}
	for _, name := range chainHops {
		path := filepath.Join(span, name, "shot.json")
		pin(path)
		var s chainShot
		testcheck.NoError(t, jsonfile.Decode(path, &s))
		if s.Frames != longFrames || s.Seed != 41+int(name[1]-'0') || name != "a1" && (s.Inputs["tail.h3latent"] != shots[chainParent(name)].Files["tail.h3latent"] || s.Inputs["drift.json"] != shots["a1"].Files["drift.json"]) {
			t.Fatal("unmatched continuation", name)
		}
		for file, id := range s.Files {
			pinShotFixtures(t, map[string]string{filepath.Join(span, name, file): id.DigestHex()})
		}
		shots[name] = s
	}
	if shots["a3"].Prompt == shots["b3"].Prompt {
		t.Fatal("missing lighting change")
	}
	type reading struct{ drift, chroma, variation, peak, warmth, detail, movement, seam float64 }
	var baseline reading
	var firstPass map[string]chainFrame
	for _, arm := range []string{"stock", "pass-one", "refine", "first", "short"} {
		results := map[string]spanReading{}
		ends := map[string]chainFrame{}
		var score reading
		for _, name := range chainHops {
			n, path := longFrames, filepath.Join(span, name, "clip.mp4")
			if arm == "short" || arm == "first" {
				n, path = chainFrames, filepath.Join(dir, name, "first.mp4")
			}
			if name != "a1" && arm != "stock" && arm != "first" {
				path = filepath.Join(span, name+"-"+arm+".mp4")
				if arm == "short" {
					pin(filepath.Join(dir, name, "pass-one", "condition.safetensors"))
					pin(filepath.Join(span, name+"-uncorrected.safetensors"))
				}
			}
			pin(path)
			frames := chainPicture(t, path, n)
			prev := ends[chainParent(name)]
			if arm == "short" {
				prev = firstPass[chainParent(name)]
			}
			r := measureSpan(frames, prev)
			results[name] = r
			last := frames[n-1]
			last.y = slices.Clone(last.y)
			ends[name] = last
			if name == "a1" {
				continue
			}
			t.Logf("%s %s Y %.3f U %.3f V %.3f variation %.3f peak %.3f detail %.3f movement %.3f seam %.3f", arm, name, r.y, r.u, r.v, r.variation, r.peak, r.detail, r.movement, r.seam)
			score.detail += r.detail / 7
			score.movement += r.movement / 7
			score.seam += r.seam / 7
			if name[0] == 'a' {
				ref := results["a1"]
				score.drift += math.Abs(r.y-ref.y) / 4
				score.chroma += math.Hypot(r.u-ref.u, r.v-ref.v) / 4
				score.variation += r.variation
				score.peak = max(score.peak, r.peak)
			} else {
				score.warmth += (r.v - results["a"+name[1:]].v) / 3
			}
			if name == "b5" && n == longFrames {
				// The backdrop briefly returns to neutral even though sunset
				// was maintained on b4. An average alone misses that reversal.
				low := frames[chainHeld].backdrop[2]
				for _, f := range frames[chainHeld:] {
					low = min(low, f.backdrop[2])
				}
				t.Logf("%s b5 V minimum %.3f vs steady %.3f", arm, low, results["a5"].v)
				if low >= results["a5"].v {
					t.Fatal("reassess sunset reversal")
				}
			}
		}
		t.Logf("%s means %+v", arm, score)
		switch arm {
		case "stock", "first":
			baseline = score
			if arm == "first" {
				firstPass = ends
			}
		case "short":
			if !(score.variation < baseline.variation && score.peak < baseline.peak && score.drift > baseline.drift && score.chroma > baseline.chroma) {
				t.Fatal("reassess short first-pass correction")
			}
		case "refine", "pass-one":
			if !(score.drift < baseline.drift && score.chroma < baseline.chroma && score.variation > baseline.variation && score.detail < baseline.detail && score.warmth < baseline.warmth) {
				t.Fatal("reassess long correction", arm)
			}
		}
	}
	if got := artifact.SHA256Hex([]byte(ids)); got != "56fbefd86b1360e61063584258b723952468b87e2b3ace0622a5fa84ba4aa28e" {
		t.Fatal(got)
	}
}
