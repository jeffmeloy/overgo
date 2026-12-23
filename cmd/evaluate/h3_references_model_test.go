//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7's encodes of the references a Ref2VA draw pins (golden.py beside the fixtures): two 1344x768
// pictures matched to a 960x544 canvas through the video VAE, a stereo second of a bell, and its left channel cut 500
// samples short of a tick, which the audio VAE crops about its centre and feeds to both streams. The node's own
// arithmetic, an F16 video VAE and TF32 convolutions, sits 0.2% to 1.3% from the same encodes with TF32 off and the
// video VAE in F32, so the fixtures are the latter. Measured when this was written: the pictures at 2.2e-4 and 2.4e-4
// of them and the waveforms at 2.0e-6 and 3.6e-6; a picture encoded in one tile at 0.33, the cut waveform cropped
// from its start at 0.50.
func TestRef2VAReferencesAgainstComfy(t *testing.T) {
	const pictureReach, audioReach = 1e-3, 1e-4
	roots := testcheck.Must(dataroot.Resolve())(t)
	experiments := roots.RoleRoot(dataroot.RoleExperiments)
	dir := filepath.Join(experiments, "h3-video", "ref2va-references")
	bell := filepath.Join(experiments, "h3-video", "ref2va-sample", "bell.wav")
	for path, digest := range map[string]string{
		filepath.Join(dir, "references.safetensors"): "6ba3fc628300fa8bbd960aca69d49e3c3cf0b53590b9638796167f44baddd7d2",
		filepath.Join(dir, "cut.wav"):                "14f2a97ef6a8fd4224cdf33415cd10a6b9da9294dc81adf03340b5a824d0941c",
		bell:                                         "2183f7dfd7ef3ab59a986fed7a77780b86265eb21932b696e7351d0728d20720",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", path)
		}
	}
	// The verb remembers what it identified in the store, so it runs against one of the test's own.
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	out := filepath.Join(t.TempDir(), "out")
	testcheck.NoError(t, runEvaluationCommand("-condition-ref2va", "The teapot in <Picture 1> slowly turns blue like the one in <Picture 2>. A bell rings as in <Audio 1> and fades as in <Audio 2>.",
		"-model-path", roots.References("bookstudio"), "-media-out", out,
		"-ref-image", filepath.Join(experiments, "h3-still", "red", "output.png"), "-ref-image", filepath.Join(experiments, "h3-still", "separate-seed", "output.png"),
		"-ref-audio", bell, "-ref-audio", filepath.Join(dir, "cut.wav")))
	got := testcheck.Must(safetensors.OpenFile(filepath.Join(out, "condition.safetensors")))(t)
	defer func() { testcheck.NoError(t, got.Close()) }()
	want := testcheck.Must(safetensors.OpenFile(filepath.Join(dir, "references.safetensors")))(t)
	defer func() { testcheck.NoError(t, want.Close()) }()
	// The sampler reads one modality tag for each row of the states beside the numbered latents, and nothing else.
	states, tags := got.Tensors["conditioning"], got.Tensors["tags"]
	if len(got.Tensors) != len(want.Tensors)+2 || len(states.Shape) != 3 || !slices.Equal(tags.Shape, states.Shape[1:2]) || tags.DType != "F32" {
		t.Fatalf("condition holds %d tensors, states %v and tags %s%v", len(got.Tensors), states.Shape, tags.DType, tags.Shape)
	}
	for name, reach := range map[string]float64{"picture.1": pictureReach, "picture.2": pictureReach, "audio.1": audioReach, "audio.2": audioReach} {
		native, comfy := got.Tensors[name], want.Tensors[name]
		if native.DType != "F32" || !slices.Equal(native.Shape, comfy.Shape) {
			t.Fatalf("%s: native %s%v, ComfyUI %v", name, native.DType, native.Shape, comfy.Shape)
		}
		x, y := testcheck.Must(safetensors.ReadF32(native))(t), testcheck.Must(safetensors.ReadF32(comfy))(t)
		var gap, size float64
		for i, v := range y {
			d := float64(x[i]) - float64(v)
			gap, size = gap+d*d, size+float64(v)*float64(v)
		}
		t.Logf("%s %v: %.2e of ComfyUI's encode", name, native.Shape, math.Sqrt(gap/size))
		if !(gap <= reach*reach*size) {
			t.Fatalf("%s diverged from ComfyUI's encode", name)
		}
	}
}
