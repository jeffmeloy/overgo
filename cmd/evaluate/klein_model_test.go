//go:build modeltest

package main

import (
	"bytes"
	"image/png"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// Replay the real first draw, with the same inputs the candidate CLI used.
func TestFlux2Klein4BFirstRender(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	directory := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b", "native", "1024x1024")
	replay := func(prompt string) error {
		return runEvaluationCommand("-render-klein", prompt, "-seed", "42", "-reference-render", directory)
	}
	testcheck.NoError(t, replay("A red cup on the table."))
	if err := replay("A blue cup on the table."); err == nil {
		t.Fatal("an unrelated prompt received the saved picture")
	}
	for _, name := range []string{"ids.i32", "sigmas.f32"} {
		reference := roots.References("flux2-klein-4b", "532d2c15c4", "1024x1024", name)
		want := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, reference))(t)
		got := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(directory, name)))(t)
		if got != want {
			t.Fatalf("%s differs from stable-diffusion.cpp", name)
		}
	}
	data := testcheck.Must(artifact.ReadContentFile(filepath.Join(directory, "output.png")))(t)
	image := testcheck.Must(png.Decode(bytes.NewReader(data)))(t)
	// Check a property of the requested subject independently of the receipt.
	red := 0
	for y := range image.Bounds().Dy() {
		for x := range image.Bounds().Dx() {
			r, g, b, _ := image.At(x, y).RGBA()
			if r > 2*g && r > 2*b {
				red++
			}
		}
	}
	t.Logf("%d predominantly red pixels", red)
	if red == 0 || red == image.Bounds().Dx()*image.Bounds().Dy() {
		t.Fatal("expected red subject on a contrasting background")
	}
}
