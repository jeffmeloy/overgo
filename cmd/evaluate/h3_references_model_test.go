//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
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
const pictureReach, audioReach = 1e-3, 1e-4

func TestRef2VAReferencesAgainstComfy(t *testing.T) {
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
		checkReferenceEncode(t, got.Tensors[name], want.Tensors[name], reach)
	}
}

func checkReferenceEncode(t *testing.T, native, comfy safetensors.Tensor, reach float64) {
	t.Helper()
	name := native.Name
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

// The unmodified MiniMaxH3Mod 54f93eb Extract and Apply nodes in
// refmod-oracle/capture.py read a real selected take at retention 0.85.
// The two unnumbered blocks follow the prompt, with no extra text tokens.
func TestMiniMaxH3RefMod(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.References("bookstudio")
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "refmod-oracle")
	source, oracle := filepath.Join(dir, "source.mp4"), filepath.Join(dir, "oracle.safetensors")
	take := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, source))(t)
	if take.DigestHex() != "3f3c77fb21d298e485a58acae778acfe36ff004e5a73e1f6e430a4a4f5d0e311" || testcheck.Must(artifact.IdentifyFile(artifact.KindFile, oracle))(t).DigestHex() != "af270c7921c5f2d28e171eacb6cae17fa04538672982d9ebbe7ab4b8700988df" {
		t.Fatal("unexpected MiniMaxH3Mod source or recording")
	}
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	out := filepath.Join(t.TempDir(), "out")
	testcheck.NoError(t, runEvaluationCommand("-condition-ref2va", "The camera returns to the room.", "-text-encoder", "platos-key-4b", "-location-reference", source, "-model-path", root, "-media-out", out))
	var receipt struct {
		Location artifact.ID            `json:"location_reference"`
		Inputs   map[string]artifact.ID `json:"inputs"`
		Labels   int                    `json:"audio_labels"`
		Tokens   []int32                `json:"tokens"`
	}
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(out, "condition.json"), &receipt))
	if receipt.Location != take || receipt.Labels != 0 || !receipt.Inputs[filepath.Base(latentvideo.FL2VAVideoPath(root))].Valid() || !receipt.Inputs[filepath.Base(latentvideo.FL2VAAudioPath(root))].Valid() {
		t.Fatal("condition lost the location take or a VAE, or added a sound label")
	}
	got := testcheck.Must(safetensors.OpenFile(filepath.Join(out, "condition.safetensors")))(t)
	defer func() { testcheck.NoError(t, got.Close()) }()
	want := testcheck.Must(safetensors.OpenFile(oracle))(t)
	defer func() { testcheck.NoError(t, want.Close()) }()
	states, tags := got.Tensors["conditioning"], got.Tensors["tags"]
	if len(got.Tensors) != 4 || len(states.Shape) != 3 || len(receipt.Tokens) == 0 || int(states.Shape[1]) != len(receipt.Tokens) || !slices.Equal(tags.Shape, states.Shape[1:2]) || tags.DType != "F32" {
		t.Fatalf("condition holds %d tensors, states %v and tags %s%v", len(got.Tensors), states.Shape, tags.DType, tags.Shape)
	}
	for track, reach := range map[string]float64{"video": pictureReach, "audio": audioReach} {
		recorded := want.Tensors[track+"_post"]
		if len(recorded.Shape) == 0 || recorded.Shape[0] != 1 {
			t.Fatalf("unexpected %s batch %v", track, recorded.Shape)
		}
		recorded.Shape = recorded.Shape[1:]
		checkReferenceEncode(t, got.Tensors["location."+track], recorded, reach)
	}
}
