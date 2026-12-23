//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7's Ref2VA sampling of PRISM at 960x544 and 22 frames, one pass from noise and a refinement of it
// (golden.py beside the fixtures). The int8 projections quantize what they read, so a difference below one BF16
// rounding grows through the fifty blocks, and ComfyUI's own draw moves when torch attends with its memory-efficient
// kernel in place of its flash kernel. That sibling draw is the scale a native draw is held to. Measured when this
// was written: native arithmetic of equal standing landed at up to 1.9 times the sibling's distance, a reference
// picture on the video clock at 9.7 times and an audio stream at the video shift at 18 times, so the bar is 4.
func TestRef2VASampleAgainstComfy(t *testing.T) {
	const reach = 4
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "ref2va-sample")
	file := func(name string) string { return filepath.Join(dir, name+".safetensors") }
	for name, digest := range map[string]string{
		"condition":       "d3eacdc2cbd7faff095a8f13ea5afa93eb31b091f45eca89c8cc2f8ae848a36d",
		"golden":          "80b04af2c9d59d48b24ce99f20e8f58682b698bb885b2f5f2d2d7fb30d85a516",
		"refined":         "bea59f476e9d79a4a4ca32545a45f3caa28080e5336e78945695a04b891e411f",
		"sibling":         "54f626559f8cef859ff43e03b1ef6cfd85d2cc794e371940a1ca2355d8d649ed",
		"sibling-refined": "c36bc74a52329a09bce0578b0de9f4026f0fe9e35f5723376354354c9b93ab86",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, file(name)))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", name)
		}
	}
	read := func(path string) map[string][]float32 {
		source := testcheck.Must(safetensors.OpenFile(path))(t)
		defer func() { testcheck.NoError(t, source.Close()) }()
		clip := map[string][]float32{}
		for name, shape := range map[string][]uint64{"video": {1, 24, 7, 34, 60}, "audio": {1, 32, 2, 37}} {
			tensor := source.Tensors[name]
			if len(source.Tensors) != 2 || tensor.DType != "F32" || !slices.Equal(tensor.Shape, shape) {
				t.Fatalf("%s: %s changed shape or precision", path, name)
			}
			clip[name] = testcheck.Must(safetensors.ReadF32(tensor))(t)
		}
		return clip
	}
	model := roots.References("bookstudio", "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors")
	for _, pass := range []struct{ golden, sibling, settings, seed, start string }{
		{"golden", "sibling", "width=960,height=544,frames=22,steps=8", "42", ""},
		// BookStudio refines four steps at 0.45 denoise from the sampler's seed plus 777.
		{"refined", "sibling-refined", "width=960,height=544,frames=22,steps=4,denoise=0.45", "819", file("golden")},
	} {
		out := filepath.Join(t.TempDir(), pass.golden+".safetensors")
		arguments := []string{"-sample-ref2va", file("condition"), "-model-path", model, "-media-out", out, "-render-set", pass.settings, "-seed", pass.seed}
		if pass.start != "" {
			arguments = append(arguments, "-init-image", pass.start)
		}
		testcheck.NoError(t, runEvaluationCommand(arguments...))
		got, want, own := read(out), read(file(pass.golden)), read(file(pass.sibling))
		for _, name := range []string{"video", "audio"} {
			var native, comfy, size float64
			for i, v := range want[name] {
				d, s := float64(got[name][i])-float64(v), float64(own[name][i])-float64(v)
				native, comfy, size = native+d*d, comfy+s*s, size+float64(v)*float64(v)
			}
			t.Logf("%s %s: native %.4f of the reference, ComfyUI's other kernel %.4f", pass.golden, name, math.Sqrt(native/size), math.Sqrt(comfy/size))
			if !(native <= reach*reach*comfy) {
				t.Fatalf("%s %s diverged from ComfyUI's draw", pass.golden, name)
			}
		}
	}
}
