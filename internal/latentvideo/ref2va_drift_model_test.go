//go:build modeltest

package latentvideo

import (
	"encoding/json"
	"maps"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// SGUN b4330fd's drift correction and saved tail on the CPU in float32, recorded by experiments/h3-video/ref2va-guide's
// golden.py: drift_reference of ref2va-v14's 90-frame first pass (long-routed), correct_video_drift of that pass toward
// the staged hop's numbers (drift-sh01.json) with BookStudio's context and overlap of 22 frames, and save_h3_latent of
// _copy_context_tail of the corrected clip. The edges, the tail and its metadata are copies, so they hold bit for bit.
// The statistics and the body are float32 arithmetic in an order torch chooses. Native statistics are the float32
// rounding of float64 sums, within half a unit in the last place of the exact ones, and torch's float32 reduction may
// add a unit more; a unit is at most 2^-23 of the channel's RMS, so each statistic holds to 2^-22 of it. A statistic
// off by 2^-22 moves the gain and the shift by about 2^-22 of the value and of the deviation, of which the weight lets
// in at most 0.35, and a lerp torch fuses where Go rounds each step differs by at most two such units per value, so
// the body's RMS difference stays near 2^-21 of its RMS and is held to 2^-20.
func TestRef2VADriftAndTailAgainstComfy(t *testing.T) {
	// The reach of each statistic in its channel's RMS, two units of float32, and of the body's RMS difference in its
	// RMS, eight, derived above.
	const statisticReach, bodyReach = 2 * roundoff.F32Epsilon, 8 * roundoff.F32Epsilon
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "ref2va-guide")
	for name, digest := range map[string]string{
		"long-routed.safetensors": "2324a6c97a410670bed9938e0bfe82ac28ea51785cc8dea5a7529a74d558292c",
		"drift-sh01.json":         "7d83f28acc9ccfb45915cd4d2d35ebce601dd171759cc27bdf875237adc9202b",
		"drift.safetensors":       "d063e93355eccdeb8108d76ce487bc1f4a9e99e7fd2d5df68064faa17e65b68a",
		"drift-tail.h3latent":     "e67a7a0cbbe83ed6cb34fff0470f125d0b85397d8643c83c85402e4d9385e1e1",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, name)))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", name)
		}
	}
	open := func(path string) (*safetensors.Source, func(string) []float32) {
		source := testcheck.Must(safetensors.OpenFile(path))(t)
		t.Cleanup(func() { testcheck.NoError(t, source.Close()) })
		return source, func(name string) []float32 { return testcheck.Must(safetensors.ReadF32(source.Tensors[name]))(t) }
	}
	same := func(what string, got, want []float32) {
		t.Helper()
		for i := range want {
			if len(got) != len(want) || math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("%s differs from SGUN's at value %d of %d", what, i, len(want))
			}
		}
	}
	video, audio, grid, _, err := readRef2VALatents(filepath.Join(dir, "long-routed.safetensors"))
	testcheck.NoError(t, err)
	frames, cells := grid[0], grid[1]*grid[2]
	var staged [2][fl2vaChannels]float32
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(dir, "drift-sh01.json")))(t), &staged))
	_, recorded := open(filepath.Join(dir, "drift.safetensors"))
	comfy := recorded("video")

	reference, means, deviations := ref2vaDriftReference(video, frames, cells), recorded("reference.mean"), recorded("reference.std")
	var worst, relative float64
	for c := range fl2vaChannels {
		scale := math.Hypot(float64(means[c]), float64(deviations[c]))
		for _, d := range []float64{float64(reference[0][c]) - float64(means[c]), float64(reference[1][c]) - float64(deviations[c])} {
			worst, relative = max(worst, math.Abs(d)), max(relative, math.Abs(d)/scale)
		}
	}
	t.Logf("reference: largest difference %.3g, %.3g of its channel's RMS", worst, relative)
	if !(relative <= statisticReach) {
		t.Fatal("the drift reference diverged from SGUN's")
	}

	corrected := append([]float32(nil), video...)
	ref2vaDrift(corrected, frames, cells, staged)
	var gap, size float64
	for c := range fl2vaChannels {
		for f := range frames {
			at := (c*frames + f) * cells
			if f < ref2vaEdge || f >= frames-ref2vaEdge {
				same("an edge latent", corrected[at:at+cells], comfy[at:at+cells])
				continue
			}
			for i := at; i < at+cells; i++ {
				d := float64(corrected[i]) - float64(comfy[i])
				gap, size = gap+d*d, size+float64(comfy[i])*float64(comfy[i])
			}
		}
	}
	t.Logf("body: RMS difference %.3g of the body's RMS", math.Sqrt(gap/size))
	if !(gap <= bodyReach*bodyReach*size) {
		t.Fatal("the corrected body diverged from SGUN's")
	}

	tail := filepath.Join(t.TempDir(), "tail.h3latent")
	testcheck.NoError(t, writeRef2VATail(tail, comfy, audio, grid, ref2vaContext, nil, [2]int{}))
	got, written := open(tail)
	want, saved := open(filepath.Join(dir, "drift-tail.h3latent"))
	for _, name := range []string{"video", "audio"} {
		same("the tail's "+name, written(name), saved(name))
	}
	if !maps.Equal(got.Metadata[filepath.Base(tail)], want.Metadata["drift-tail.h3latent"]) {
		t.Fatalf("tail metadata %v, SGUN's %v", got.Metadata[filepath.Base(tail)], want.Metadata["drift-tail.h3latent"])
	}
}
