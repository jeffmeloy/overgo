//go:build modeltest

package main

import (
	"image"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestH3StillNative checks the inspected prop and its recoloring. The lid,
// spout, body and handle stay in the same places in both BookStudio frames.
func TestH3StillNative(t *testing.T) { checkH3Teapot(t, replayRoots(t), false) }

// TestH3LiveDraw feeds the fresh generation into the independent-seed
// edit. The same-seed failure remains a historical negative control.
func TestH3LiveDraw(t *testing.T) { checkH3Teapot(t, testcheck.Must(dataroot.Resolve())(t), true) }

func checkH3Teapot(t *testing.T, roots dataroot.Roots, live bool) {
	t.Helper()
	license := roots.References("bookstudio", "MiniMax-H3-Image-LICENSE")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, license))(t).DigestHex() != "0ec3bb5e6d9e885fa2aaf15e84689e50fd51f42b53fa24d3a64ed9d8c76d423b" {
		t.Fatal("H3 license differs from the admitted version")
	}
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-still")
	checkStillFiles(t, base, "SHA256SUMS", "cae41b101baae045c316b3403e771e12c6dc69de3ba702ba1866bf95b22834bb")
	outputs := base
	if live {
		private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
		t.Setenv(dataroot.Env, filepath.Dir(private.Store))
		outputs = t.TempDir()
	}
	red := filepath.Join(outputs, "red", "output.png")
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
		if live && tc.dir == "blue" {
			continue
		}
		dir := filepath.Join(outputs, tc.dir)
		args := []string{"-render-h3", tc.prompt, "-seed", tc.seed}
		if tc.channel == 2 {
			args = append(args, "-ref-image", red)
		}
		commit := ""
		if live {
			testcheck.NoError(t, runEvaluationCommand(append(args, "-model-path", roots.References("bookstudio"), "-media-out", dir)...))
		} else {
			commit = "ca1c858603ed4d2c09a658c74fa507682617032f"
			if tc.dir == "separate-seed" {
				commit = "723a03b04d03d8cf59f72213d81d14cc88e22689"
			}
		}
		testcheck.NoError(t, runEvaluationAt(commit, append(args, "-reference-render", dir)...))
		pixels := flowPixels(t, filepath.Join(dir, "output.png"))
		if live {
			want := flowPixels(t, filepath.Join(base, tc.dir, "output.png"))
			banded := flowPixels(t, filepath.Join(base, "blue", "output.png"))
			if flowSquaredError(pixels, want) >= flowSquaredError(pixels, banded) {
				t.Errorf("%s closer to the banded edit than the inspected result", tc.dir)
			}
		}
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
