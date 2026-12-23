package main

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestRef2VAUpscaleInputs(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "clip.safetensors")
	out := filepath.Join(dir, "up")
	model := filepath.Join(dir, "missing.safetensors")
	tensors := map[string][]float32{"video": make([]float32, 24*3*34*60), "audio": make([]float32, 32*2*9), "noise_mask": {1}}
	shapes := map[string][]int{"video": {1, 24, 3, 34, 60}, "audio": {1, 32, 2, 9}, "noise_mask": {1}}
	runUpscale := func() error {
		testcheck.NoError(t, safetensors.Save(file, tensors, shapes, nil))
		return runEvaluationCommand("-upscale-ref2va", file, "-model-path", model, "-media-out", out, "-render-set", "width=1344,height=768")
	}
	if err := runUpscale(); err == nil || !strings.Contains(err.Error(), "noise_mask") {
		t.Fatalf("motion mask must be rejected before loading weights: %v", err)
	}
	delete(tensors, "noise_mask")
	shapes["audio"] = []int{1, 32, 1, 18}
	if err := runUpscale(); err == nil || !strings.Contains(err.Error(), "stereo") {
		t.Fatalf("invalid audio passed: %v", err)
	}
	shapes["audio"] = []int{1, 32, 2, 9}
	if err := runUpscale(); !errors.Is(err, os.ErrNotExist) || !strings.Contains(err.Error(), model) {
		t.Fatalf("valid clip did not reach the model: %v", err)
	}
	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("failed upscale left an output")
	}
	// ComfyUI bypasses the model on a matching grid.
	tensors["video"][3] = -0.75
	tensors["audio"][5] = 0.25
	testcheck.NoError(t, safetensors.Save(file, tensors, shapes, nil))
	testcheck.NoError(t, runEvaluationCommand("-upscale-ref2va", file, "-model-path", model, "-media-out", out, "-render-set", "width=960,height=544"))
	got := testcheck.Must(safetensors.OpenFile(out))(t)
	defer func() { testcheck.NoError(t, got.Close()) }()
	for key, data := range tensors {
		if !slices.Equal(testcheck.Must(safetensors.ReadF32(got.Tensors[key]))(t), data) {
			t.Fatalf("%s changed on identity resize", key)
		}
	}
	if err := runUpscale(); !errors.Is(err, os.ErrExist) {
		t.Fatalf("existing result was not protected: %v", err)
	}
}
