//go:build modeltest

package main

import (
	"image"
	"math"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestKreaTurboParity pins the inspected pictures. Both engines show a
// single red cup on a table at each seed. Krea's training RNG and the
// server's default RNG do not reproduce the same scenes.
func TestKreaTurboParity(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-server")
	checkStillFiles(t, base, "krea-shared/SHA256SUMS", "445025fc5990406a4cfa013fefa6d912a7309e56afecfd699b41578d138ebc30")
	native, server := filepath.Join(base, "krea-shared"), filepath.Join(base, "krea-repeat-stock")
	checkCupRenders(t, native, server, "1b91dc1020177f2bf14de19d011f9e603e895e67", 2048, 8)
}

func checkCupRenders(t *testing.T, native, server, base string, side, steps int) {
	t.Helper()
	peak, limit := stillPeak(t, filepath.Join(native, "vram")), stillPeak(t, filepath.Join(server, "vram"))
	if peak > limit {
		t.Errorf("native peak %d exceeds server %d MiB", peak, limit)
	}
	bounds := image.Rect(0, 0, side, side)
	for _, seed := range []int{42, 43} {
		name := strconv.Itoa(seed)
		a, b := filepath.Join(native, name), filepath.Join(server, name)
		checkStillTiming(t, a+".json", b+".json", seed == 43, false)
		var pair [2][]byte
		for i, stem := range []string{a, b} {
			var receipt struct {
				Request struct {
					Width, Height, Steps, Seed int
					Prompt                     string
					Params                     struct {
						Steps int `json:"sample_steps"`
					} `json:"sample_params"`
				}
				Base   string
				Output artifact.ID
			}
			testcheck.NoError(t, jsonfile.Decode(stem+".json", &receipt))
			r := receipt.Request
			if r.Prompt != "A red cup on the table." || r.Width != side || r.Height != side || r.Seed != seed || [2]int{r.Steps, r.Params.Steps}[i] != steps {
				t.Fatal("unmatched cup request", stem)
			}
			if i == 0 && (receipt.Base != base || testcheck.Must(artifact.IdentifyFile(artifact.KindFile, stem+".png"))(t) != receipt.Output) {
				t.Fatal("different native producer or output", stem)
			}
			pixels := flowPixelsAt(t, stem+".png", bounds)
			pair[i] = pixels
			// The cup occupies the center of the four inspected frames.
			var rgb [3]int
			for y := side * 3 / 8; y < side*5/8; y++ {
				for x := side * 3 / 8; x < side*5/8; x++ {
					for c := range rgb {
						rgb[c] += int(pixels[4*(y*side+x)+c])
					}
				}
			}
			if rgb[0] <= max(rgb[1], rgb[2]) {
				t.Errorf("%s center is not red: %v", stem, rgb)
			}
		}
		rmse := math.Sqrt(float64(flowSquaredError(pair[0], pair[1]))/float64(side*side*3)) / 255
		t.Logf("%s RGB RMSE %.5f", name, rmse)
	}
}

// TestMOSSImageParity checks the 50-step native outputs against the
// inspected server renders and the original unpacked computation.
func TestMOSSImageParity(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-server")
	checkStillFiles(t, base, "moss-bf16/SHA256SUMS", "529dda5e2e6aade7f60b76a284987ec951de7992216e6dc0679207ffd2377f61")
	native := filepath.Join(base, "moss-bf16")
	checkCupRenders(t, native, filepath.Join(base, "moss-repeat-stock"), "4669ce6e702827e5598f8e7bc3d3ec6384bdaa5f", 1024, 50)
	for _, name := range []string{"42.png", "43.png"} {
		original := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(base, "moss-fast", name)))(t)
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(native, name)))(t) != original {
			t.Error("packed intermediates changed", name)
		}
	}
}
