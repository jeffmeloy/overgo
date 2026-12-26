//go:build modeltest

package latentvideo

import (
	"fmt"
	"math"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/testcheck"
)

// Test a shift in the generated sound only. The end of the preceding
// clip includes a tapered partial tick. The new decode has different
// future context there, even if it copies every shared audio latent.
func TestH3GeneratedOverlapPhase(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "long-controls")
	const cut = ref2vaContext * audioRate / refFPS
	var previous []float32
	var first []float32
	var worse, better int
	var worst [2]float64
	for i, digest := range []string{
		"b487c5170e594ad9df67b062c86cdf710b9b5170130614f7262f74af2eddee92",
		"b2b8ea120c24e6bb2977c369b8431ec3c28e8b8cbccbdcc2b42afa0c3e1ec637",
		"c8a3100000acbf7858877d0e0fb262075002dd160633d97ddaeb361911d5bd83",
		"ce2258323df6509f2d65e5bd5e0bb79ae7269ba44f1b23657f0e2bc44095b61d",
		"1b6ca1fc69ac0316347dc86a47756adf1327b60fde2ec6f354683dda333cfb3a",
	} {
		path := filepath.Join(dir, fmt.Sprintf("a%d", i+1), "pass-one", "clip.safetensors")
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatal(path)
		}
		o, tracks, err := openRef2VADecode(t.Context(), roots.References("bookstudio"), path, "")
		testcheck.NoError(t, err)
		start := time.Now()
		wave := testcheck.Must(tracks.audio(t.Context()))(t).Samples
		if len(wave) != 2*(56*audioRate/refFPS) {
			t.Fatal("wrong decoded endpoint")
		}
		t.Logf("decode %d %s", i+1, time.Since(start))
		if i == 0 {
			first = tracks.clip.AudioLatent
		}
		if i == 1 {
			checkMixedSoundClocks(t, o, first, tracks.clip.AudioLatent)
		}
		if i > 0 {
			from := len(previous)/2 - cut
			delta := audioTicks(56-ref2vaContext, refFPS)*audioHop - from
			for c := range 2 {
				var steps [2]float64
				for arm, shift := range []int{0, delta} {
					r, high := heldSoundMatch(previous, wave, from, shift, c)
					jump := math.Abs(float64(wave[(cut-shift)*2+c] - previous[len(previous)-2+c]))
					steps[arm] = jump
					worst[arm] = max(worst[arm], jump)
					t.Logf("hop %d ch %d shift %d r %.5f jump %.6f first-difference ratio %.5f", i+1, c, shift, r, jump, high)
					if arm == 1 && math.Round(r*1000) != 1000 {
						t.Fatal("phase adjustment failed inside overlap")
					}
				}
				if steps[1] > steps[0] {
					worse++
				} else if steps[1] < steps[0] {
					better++
				}
			}
		}
		previous = wave
	}
	// A fixed shift fails the boundary test on both stereo channels of
	// two joins. Do not spend another decode or replace the cached track.
	t.Logf("cut improvements %d regressions %d peak jumps %.6f", better, worse, worst)
	if worse != 4 || better != 4 || worst[1] <= worst[0] {
		t.Fatal("reassess the generated sound shift")
	}
}

// Exercise the other two phases on the same sound. Recut the first
// two native latent tracks, joining their common 36 ticks only once.
// These are decoder controls, not new model draws.
func checkMixedSoundClocks(t *testing.T, o FL2VAOutput, first, second []float32) {
	const rows = audioChannels * audioStreams
	for _, frames := range []int{39, 73} {
		next := 39 + 73 - frames
		n, m := audioTicks(frames, refFPS), audioTicks(next, refFPS)
		grid := [4]int{fl2vaLatentFrames(frames), 1, 1, n}
		tail := latentimage.H3AVTail{Frames: 12, Context: ref2vaContext, Overhang: ref2vaOverhang(grid), Video: make([]float32, 24*12)}
		var a, b []float32
		for c := range rows {
			track := append(first[c*93:(c+1)*93:(c+1)*93], second[c*93+36:(c+1)*93]...)
			a = append(a, track[:n]...)
			tail.Audio = append(tail.Audio, track[n-65:n]...)
			b = append(b, track[len(track)-m:]...)
		}
		_, opening, _, err := tail.Opening(latentimage.H3AVRequest{Height: 1, Width: 1, Frames: fl2vaLatentFrames(next)})
		testcheck.NoError(t, err)
		latentimage.H3AudioOpening(opening).Hold(b, 1)
		decode := func(z []float32, frames int) []float32 {
			wave := testcheck.Must(o.decodeAudio(t.Context(), z, frames, refFPS))(t)
			if len(wave.Samples) != 2*(frames*audioRate/refFPS) {
				t.Fatal("mixed endpoint")
			}
			return wave.Samples
		}
		prev, shot := decode(a, frames), decode(b, next)
		at := (n - len(opening)/rows) * audioHop
		for c := range 2 {
			var xx, yy, xy float64
			for j := audioRate / 4; j < audioRate/2; j++ {
				x, y := float64(prev[2*(at+j)+c]), float64(shot[2*j+c])
				xx += x * x
				yy += y * y
				xy += x * y
			}
			r := xy / math.Sqrt(xx*yy)
			t.Logf("%d to %d frames channel %d phase %d r %.6f", frames, next, c, at-(frames-ref2vaContext)*audioRate/refFPS, r)
			if math.Round(r*1000) != 1000 {
				t.Fatal("mixed phase mismatch")
			}
		}
	}
}

// Use the middle half of the hold to exclude the decoder edges. Compare
// waveform correlation and the energy in changes between adjacent samples.
func heldSoundMatch(prev, shot []float32, from, shift, c int) (float64, float64) {
	const cut = ref2vaContext * audioRate / refFPS
	var xx, xy, yy, dx, dy float64
	for j := cut / 4; j < 3*cut/4; j++ {
		a, b := (from+j)*2+c, (j-shift)*2+c
		x, y := float64(prev[a]), float64(shot[b])
		xx += x * x
		xy += x * y
		yy += y * y
		u, v := x-float64(prev[a-2]), y-float64(shot[b-2])
		dx += u * u
		dy += v * v
	}
	return xy / math.Sqrt(xx*yy), dy / dx
}
