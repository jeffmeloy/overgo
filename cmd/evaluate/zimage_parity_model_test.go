//go:build modeltest

package main

import (
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestZImageTurboParity compares the fixed Fantasi requests, including one
// repeated near tie. This is a task check on these images only.
func TestZImageTurboParity(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "z-image-turbo")
	checkStillFiles(t, base, "z-check/SHA256SUMS", "52aa726538626e51fe42d71b5fe9b2e5cb5cf9383f30f8b184f7906b5fda169f")
	var contract struct {
		Red, Blue string
		Cup       image.Rectangle
		MaxRMSE   float64 `json:"max_rgb_rmse"`
	}
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(base, "z-check/contract.json"), &contract))
	red, blue := contract.Red, contract.Blue
	cup := contract.Cup
	gray := filepath.Join(base, "gray.png")
	scene := flowPixels(t, gray)
	swapped := flowPixels(t, roots.References("z-image-turbo", "532d2c15c4", "43.png"))
	for _, pair := range []struct{ native, server, prompt string }{
		{"packed-rotary/text", "stock", red},
		{"z-check/text", "text-repeat-stock", red},
		{"z-check/init", "color-stock", blue},
	} {
		dir, reference := filepath.Join(base, pair.native), filepath.Join(base, pair.server)
		edit := pair.prompt == blue
		commit := "bf9aee2e0e4189f913e9f79bae4beeec8f585177"
		if pair.native == "packed-rotary/text" {
			commit = "0f2b6f4e95369f45b05b04b97f2d5d7da51ac721"
		}
		args := []string{"-render-z-image", pair.prompt, "-flow-sage", "-reference-render", dir, "-cases", "2", "-seed", "42", "-render-set", "width=1344,height=768"}
		if edit {
			args = append(args, "-init-image", gray)
		}
		testcheck.NoError(t, runEvaluationAt(commit, args...))
		if edit {
			// Relabeling the entire cold load as request preparation would
			// make any model look ready instantly. Replay must reject it.
			bad := t.TempDir()
			var receipt map[string]any
			testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, "render.json"), &receipt))
			receipt["input_ns"] = receipt["setup_ns"]
			testcheck.NoError(t, jsonfile.Write(filepath.Join(bad, "render.json"), receipt, 0600))
			for name := range receipt["files"].(map[string]any) {
				testcheck.NoError(t, os.Symlink(filepath.Join(dir, name), filepath.Join(bad, name)))
			}
			if err := readFlow(bad, commit, blue, 1344, 768, 42, "turbo", true, &flowReceipt{}); err == nil {
				t.Fatal("replay accepted zero model setup")
			}
		}
		got, want := stillPeak(t, dir+".vram"), stillPeak(t, filepath.Join(reference, "vram"))
		t.Logf("%s peak %d vs %d MiB", pair.native, got, want)
		if got > want {
			t.Errorf("%s exceeds server peak", pair.native)
		}
		for index, sub := range []string{"", "warm"} {
			seed := strconv.Itoa(42 + index)
			native := filepath.Join(dir, sub)
			var job struct {
				Request struct {
					Prompt              string
					Width, Height, Seed int
					Strength            float64
					Init                []byte `json:"init_image"`
					Params              struct {
						Steps int `json:"sample_steps"`
					} `json:"sample_params"`
				}
			}
			record := filepath.Join(reference, seed+".json")
			testcheck.NoError(t, jsonfile.Decode(record, &job))
			r := job.Request
			if r.Prompt != pair.prompt || r.Seed != 42+index || r.Width != 1344 || r.Height != 768 || r.Params.Steps != 8 ||
				edit && (r.Strength != 0.7 || artifact.SHA256Hex(r.Init) != testcheck.Must(artifact.IdentifyFile(artifact.KindFile, gray))(t).DigestHex()) ||
				!edit && (len(r.Init) != 0 || r.Strength != 0) {
				t.Fatal("different server request")
			}
			checkStillTiming(t, filepath.Join(native, "render.json"), record, index == 1, edit)
			a, b := flowPixels(t, filepath.Join(native, "output.png")), flowPixels(t, filepath.Join(reference, seed+".png"))
			// flowPixels returns opaque RGBA. Only the three color channels
			// contribute to the full-scale error.
			rmse := math.Sqrt(float64(flowSquaredError(a, b))/float64(1344*768*3)) / 255
			verdict := stillPass
			if rmse > contract.MaxRMSE {
				verdict = stillFail
			}
			for _, pixels := range [][]byte{a, b} {
				// The central patch lies inside the mug on both source scenes.
				var rgb [3]int
				for y := cup.Min.Y; y < cup.Max.Y; y++ {
					for x := cup.Min.X; x < cup.Max.X; x++ {
						for c := range rgb {
							rgb[c] += int(pixels[4*(1344*y+x)+c])
						}
					}
				}
				if edit && (rgb[2] <= max(rgb[0], rgb[1]) || flowSquaredError(pixels, scene) >= flowSquaredError(pixels, swapped)) ||
					!edit && rgb[0] <= max(rgb[1], rgb[2]) {
					verdict = stillFail
					t.Errorf("%s seed %s failed cup color or scene preservation, RGB totals %v", pair.native, seed, rgb)
				}
			}
			reportStillCheck(t, pair.native+" seed "+seed, verdict, fmt.Sprintf("RGB RMSE %.5f", rmse))
		}
	}
}

func stillPeak(t *testing.T, path string) int {
	t.Helper()
	var peak int
	for line := range strings.Lines(string(testcheck.Must(artifact.ReadContentFile(path))(t))) {
		_, rest, _ := strings.Cut(line, ",")
		field, _, _ := strings.Cut(rest, ",")
		peak = max(peak, testcheck.Must(strconv.Atoi(strings.TrimSpace(field)))(t))
	}
	if peak <= 0 {
		t.Fatalf("empty GPU trace %s", path)
	}
	return peak
}

func checkStillTiming(t *testing.T, native, stock string, warm, edit bool) {
	t.Helper()
	type timing struct {
		Setup  time.Duration `json:"setup_ns"`
		Input  time.Duration `json:"input_ns"`
		Render time.Duration `json:"render_ns"`
		Warm   bool
	}
	var a, b timing
	testcheck.NoError(t, jsonfile.Decode(native, &a))
	testcheck.NoError(t, jsonfile.Decode(stock, &b))
	if a.Warm != warm || b.Warm != warm || min(a.Setup, b.Setup, a.Render, b.Render) <= 0 || edit != (a.Input > 0) || a.Input >= a.Setup {
		t.Fatalf("invalid request or timing pair %+v vs %+v", a, b)
	}
	if warm {
		t.Logf("warm %v vs %v", a.Render, b.Render)
		if a.Render > b.Render {
			t.Errorf("warm %v exceeds %v", a.Render, b.Render)
		}
		return
	}
	// Server readiness precedes receiving the image. Leave input decode
	// and VAE encoding in the total elapsed time to the first output.
	t.Logf("model setup %v vs %v, first output %v vs %v", a.Setup-a.Input, b.Setup, a.Setup+a.Render, b.Setup+b.Render)
	if a.Setup-a.Input > b.Setup || a.Setup+a.Render > b.Setup+b.Render {
		t.Errorf("slower cold path %+v vs %+v", a, b)
	}
}
