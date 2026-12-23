//go:build modeltest

package main

import (
	"math"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/quant"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// ComfyUI 892d255e7 MiniMaxH3LatentUpscaler on CPU with the FP16
// checkpoint expanded to F32. Time and both spatial ratios differ.
func TestRef2VAUpscaleAgainstComfy(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "ref2va-upscale")
	input, golden := filepath.Join(dir, "input.safetensors"), filepath.Join(dir, "golden.safetensors")
	for path, digest := range map[string]string{
		input:  "9480676d3678e4c02841fb963f3da30a6959d58c82adc9878022c874b31e8515",
		golden: "2b75c571e197c0dc00a01162d57cea47b5fcc1d9c67b85dc5bd4db33636bf457",
	} {
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatalf("unexpected fixture %s", path)
		}
	}
	out := filepath.Join(t.TempDir(), "refined.safetensors")
	model := roots.References("bookstudio", "latent_upscale_models", "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors")
	testcheck.NoError(t, runEvaluationCommand("-upscale-ref2va", input, "-model-path", model, "-media-out", out, "-render-set", "width=128,height=96"))
	want := testcheck.Must(safetensors.OpenFile(golden))(t)
	defer func() { testcheck.NoError(t, want.Close()) }()
	got := testcheck.Must(safetensors.OpenFile(out))(t)
	defer func() { testcheck.NoError(t, got.Close()) }()
	for name, ref := range want.Tensors {
		tensor := got.Tensors[name]
		if tensor.DType != ref.DType || !slices.Equal(tensor.Shape, ref.Shape) {
			t.Fatalf("%s changed shape or precision", name)
		}
		values := testcheck.Must(safetensors.ReadF32(tensor))(t)
		expected := testcheck.Must(safetensors.ReadF32(ref))(t)
		if name == "audio" {
			if !slices.Equal(values, expected) {
				t.Fatal("audio changed")
			}
			continue
		}
		// Require less total error than storing the reference in the checkpoint format once.
		var sum, rounded, peak float64
		for i, v := range expected {
			d := float64(values[i]) - float64(v)
			r := float64(quant.Float16ToFloat32(quant.Float32ToFloat16(v))) - float64(v)
			sum += d * d
			rounded += r * r
			peak = max(peak, math.Abs(d))
		}
		t.Logf("video RMS %.7g max %.7g, FP16 storage RMS %.7g", math.Sqrt(sum/float64(len(values))), peak, math.Sqrt(rounded/float64(len(values))))
		if !(sum <= rounded) {
			t.Fatal("latent diverged from the CPU draw")
		}
	}
}
