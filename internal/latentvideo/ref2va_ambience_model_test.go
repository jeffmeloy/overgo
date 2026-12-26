//go:build modeltest

package latentvideo

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// The prompted motor hum has no beat or speech. Detect an abrupt
// restart by comparing the level and spectral tilt change across a
// join to ordinary transitions in the same recording. Measure stereo
// channels separately, before the chapter mix can hide a discontinuity.
func TestH3NegativeTimelineAudioContext(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "long-controls")
	const cut = ref2vaContext * audioRate / refFPS
	const block = audioHop * 4
	var ids string
	for _, file := range []string{"negative.go", "capture.go"} {
		ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, "ambience", file)))(t).DigestHex()
	}
	for _, frames := range []int{56, 107} {
		var prev []float32
		var residual, levels, tilts, worst [2]float64
		var excursions [2]int
		ticks := audioTicks(frames, refFPS)
		phase := ref2vaSoundPhase(ref2vaOverhang([4]int{fl2vaLatentFrames(frames), 1, 1, ticks}), ticks-audioTicks(frames-ref2vaContext, refFPS))
		for _, name := range []string{"a1", "a2", "a3", "a4", "a5"} {
			path := filepath.Join(dir, name, "pass-one", "clip.safetensors")
			if frames == 107 {
				path = filepath.Join(dir, "span", name, "pass-one", "clip.safetensors")
			}
			var original, held []float32
			paths := []string{path}
			if prev != nil {
				paths = append(paths, filepath.Join(dir, "ambience", fmt.Sprintf("%d-%s.safetensors", frames, name)))
			}
			for arm, path := range paths {
				ids += testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
				_, tracks, err := openRef2VADecode(t.Context(), roots.References("bookstudio"), path, "")
				testcheck.NoError(t, err)
				wave := testcheck.Must(tracks.audio(t.Context()))(t).Samples
				if arm == 0 {
					original = wave
				}
				if prev != nil {
					common := ticks - audioTicks(frames-ref2vaContext, refFPS)
					var clean []float32
					for row := range audioStreams * audioChannels {
						clean = append(clean, tracks.clip.AudioLatent[row*ticks:row*ticks+common]...)
					}
					if arm == 0 {
						held = clean
					} else if !slices.Equal(held, clean) {
						t.Fatal("changed clean audio", name)
					}
				}
				if prev != nil {
					wave = testcheck.Must(alignRef2VASound(t.Context(), wave, audioStreams, phase))(t)
					for c := range audioStreams {
						// Use unpadded sound on both sides for the neighbourhood.
						realEnd := min(len(prev)/audioStreams, ticks*audioHop)
						from := len(prev)/audioStreams - cut
						r, high := heldSoundMatch(prev, wave, from, c)
						var peak, level, tilt float64
						before := ambientBlock(prev, realEnd-block, c, block)
						after := ambientBlock(wave, cut, c, block)
						for _, side := range []struct {
							pcm []float32
							at  int
						}{{prev, realEnd - 5*block}, {wave, cut}} {
							last := ambientBlock(side.pcm, side.at, c, block)
							peak = max(peak, last.peak)
							for j := 1; j < 5; j++ {
								b := ambientBlock(side.pcm, side.at+j*block, c, block)
								peak = max(peak, b.peak)
								level = max(level, math.Abs(last.db-b.db))
								tilt = max(tilt, math.Abs(last.tilt-b.tilt))
								last = b
							}
						}
						// The container ends at synthetic zero. Compare the final
						// real tick with the same tick of the aligned continuation.
						var errorPower, power float64
						for j := realEnd - audioHop; j < realEnd; j++ {
							x, y := float64(prev[j*audioStreams+c]), float64(wave[(j-from)*audioStreams+c])
							errorPower += (x - y) * (x - y)
							power += x*x + y*y
						}
						relative := errorPower / power
						residual[arm] += relative
						worst[arm] = max(worst[arm], relative)
						levels[arm] += math.Abs(before.db - after.db)
						tilts[arm] += math.Abs(before.tilt - after.tilt)
						if math.Abs(before.db-after.db) > level {
							excursions[arm]++
						}
						t.Logf("%d %s arm %d ch %d r %.5f high %.4f residual %.4f neighbourhood peak %.4f level %.2f/%.2f dB tilt %.2f/%.2f dB", frames, name, arm, c, r, high, relative, peak, math.Abs(before.db-after.db), level, math.Abs(before.tilt-after.tilt), tilt)
					}
				}
			}
			prev = original
		}
		t.Logf("%d stock vs pre-roll, eight channel cuts, sum of residuals %.5f worst %.5f level %.3f tilt %.3f excursions %v", frames, residual, worst, levels, tilts, excursions)
		if !(levels[1] < levels[0] && tilts[1] < tilts[0]) {
			t.Fatal("lost mean ambience benefit", frames)
		}
		if frames == 56 && !(residual[1] < residual[0] && excursions[1] > excursions[0]) || frames == 107 && !(residual[1] > residual[0] && worst[1] > worst[0]) {
			t.Fatal("reassess pre-roll tradeoff", frames)
		}
	}

	if got := artifact.SHA256Hex([]byte(ids)); got != "2a455badcf974c9a8340000f41d782ad038860066dc3a5f51997bbc833387db7" {
		t.Fatal(got)
	}
}

type ambientReading struct{ db, tilt, peak float64 }

func ambientBlock(pcm []float32, at, c, n int) ambientReading {
	var power, delta, peak float64
	for i := at; i < at+n; i++ {
		j := i*audioStreams + c
		x := float64(pcm[j])
		d := x - float64(pcm[j-audioStreams])
		power += x * x
		delta += d * d
		peak = max(peak, math.Abs(d))
	}
	return ambientReading{10 * math.Log10(power/float64(n)), 10 * math.Log10(delta/power), peak}
}
