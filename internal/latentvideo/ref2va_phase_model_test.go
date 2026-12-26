//go:build modeltest

package latentvideo

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/testcheck"
)

// Compare generated sound on the source clock, before endpoint padding.
func TestH3GeneratedOverlapPhase(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "long-controls")
	var previous []float32
	var first []float32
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
			checkGeneratedJoin(t, previous, wave, 56)
		}
		previous = wave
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
		checkGeneratedJoin(t, prev, shot, frames)
	}
}

// Use the middle half of the hold to exclude the decoder edges. Compare
// waveform correlation and the energy in changes between adjacent samples.
func heldSoundMatch(prev, shot []float32, from, c int) (float64, float64) {
	const cut = ref2vaContext * audioRate / refFPS
	var xx, xy, yy, dx, dy float64
	for j := cut / 4; j < 3*cut/4; j++ {
		a, b := (from+j)*2+c, j*2+c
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

func checkGeneratedJoin(t *testing.T, prev, wave []float32, frames int) {
	t.Helper()
	const cut = ref2vaContext * audioRate / refFPS
	total := len(prev) / 2
	realEnd := min(total, audioTicks(frames, refFPS)*audioHop)
	origin := audioTicks(frames-ref2vaContext, refFPS) * audioHop
	from := total - cut
	shift := origin - from
	actual := ref2vaSoundPhase(ref2vaOverhang([4]int{fl2vaLatentFrames(frames), 1, 1, audioTicks(frames, refFPS)}), audioTicks(frames, refFPS)-audioTicks(frames-ref2vaContext, refFPS))
	if actual != shift {
		t.Fatalf("phase %d want %d", actual, shift)
	}
	started := time.Now()
	aligned := testcheck.Must(alignRef2VASound(t.Context(), wave, audioStreams, actual))(t)
	t.Logf("phase correction %s", time.Since(started))
	if len(aligned) != len(wave) || !slices.Equal(aligned[len(aligned)-audioHop*2:], wave[len(wave)-audioHop*2:]) {
		t.Fatal("changed the duration or final tick")
	}
	if shift == 0 && !slices.Equal(aligned, wave) {
		t.Fatal("retimed an aligned continuation")
	}
	for c := range 2 {
		r, high := heldSoundMatch(prev, aligned, from, c)
		// Monitor the last full decoder tick before padding, separately
		// from the point where the container's artificial fade reaches zero.
		var diff, sum, rawDiff, before, after float64
		for j := realEnd - audioHop; j < realEnd; j++ {
			x, y := float64(prev[2*j+c]), float64(aligned[2*(j-from)+c])
			diff += (x - y) * (x - y)
			old := float64(wave[2*(j-from)+c])
			rawDiff += (x - old) * (x - old)
			fade := float64(j-realEnd+audioHop) / audioHop
			before += fade * (1 - fade) * (x - old) * (x - old)
			after += fade * (1 - fade) * (x - y) * (x - y)
			sum += x*x + y*y
		}
		t.Logf("real tick SSE %.6g -> %.6g crossfade cancellation %.6g -> %.6g", rawDiff, diff, before, after)
		if shift != 0 && !(diff < rawDiff && after < before) {
			t.Errorf("phase correction failed to reduce pre-taper error and cancellation")
		}
		t.Logf("frames %d ch %d phase %d correlation %.6f first differences %.5f last real tick residual %.4f", frames, c, shift, r, high, diff/sum)
		if math.Round(1000*r) != 1000 || aligned[2*cut+c] != wave[2*(total-origin)+c] || aligned[2*(realEnd-from-1)+c] != wave[2*(realEnd-origin-1)+c] {
			t.Errorf("frames %d channel %d skipped or repeated sound at the video trim", frames, c)
		}
	}
}
