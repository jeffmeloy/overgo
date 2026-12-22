//go:build modeltest

package main

import (
	"image"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestH3StillNative checks the inspected prop and its recoloring. The lid,
// spout, body and handle stay in the same places in both BookStudio frames.
func TestH3StillNative(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	license := roots.References("bookstudio", "MiniMax-H3-Image-LICENSE")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, license))(t).DigestHex() != "0ec3bb5e6d9e885fa2aaf15e84689e50fd51f42b53fa24d3a64ed9d8c76d423b" {
		t.Fatal("H3 license differs from the admitted version")
	}
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-still")
	checkStillFiles(t, base, "SHA256SUMS", "cae41b101baae045c316b3403e771e12c6dc69de3ba702ba1866bf95b22834bb")
	red := filepath.Join(base, "red", "output.png")
	for _, tc := range []struct {
		dir, prompt, seed string
		channel           int
	}{
		{"red", "Studio product photograph of a single bright red ceramic teapot with a round body, curved spout on the left, red lid and large handle on the right. Centered on a plain light gray tabletop against a neutral gray studio background, soft shadows, no other objects.", "42", 0},
		// Reusing the generation seed recolors the pot but bands the wall.
		// Keep that result alongside the clean independent-seed edit.
		{"blue", "Change the red ceramic teapot in <Picture 1> to bright cobalt blue, including the lid, handle and spout. Keep its exact shape, position, lighting, shadows and gray background unchanged.", "42", 2},
		{"separate-seed", "Change the red ceramic teapot in <Picture 1> to bright cobalt blue, including the lid, handle and spout. Keep its exact shape, position, lighting, shadows and gray background unchanged.", "43", 2},
	} {
		dir := filepath.Join(base, tc.dir)
		args := []string{"-render-h3", tc.prompt, "-reference-render", dir, "-seed", tc.seed}
		if tc.channel == 2 {
			args = append(args, "-ref-image", red)
		}
		testcheck.NoError(t, runEvaluationCommand(args...))
		pixels := flowPixels(t, filepath.Join(dir, "output.png"))
		for _, region := range []image.Rectangle{
			image.Rect(604, 246, 738, 278), image.Rect(371, 305, 405, 354),
			image.Rect(553, 406, 785, 518), image.Rect(980, 316, 1009, 383),
		} {
			var rgb [3]int
			for y := region.Min.Y; y < region.Max.Y; y++ {
				for x := region.Min.X; x < region.Max.X; x++ {
					for c := range rgb {
						rgb[c] += int(pixels[4*(y*1344+x)+c])
					}
				}
			}
			if rgb[tc.channel] <= max(rgb[1], rgb[2-tc.channel]) {
				t.Errorf("%s prop at %v has RGB totals %v", tc.dir, region, rgb)
			}
		}
	}
}
