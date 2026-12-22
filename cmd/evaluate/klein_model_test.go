//go:build modeltest

package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/png"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/mediatest"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
)

// TestBookStudioTurboNative replays the two BookStudio asset requests.
// The pinned receipts bind the inspected PNGs showing one silver-haired
// astronomer with round glasses and a brass telescope under an empty dome.
func TestBookStudioTurboNative(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "z-image-turbo", "bookstudio-client")
	for _, card := range []struct {
		name, receipt, subject string
		width, height, channel int
	}{
		{"portrait", "00bc3171e3253114c840d87bd7003b1d84be84f58ccdc0efd674614f7aec74c4", "bright red field jacket", 1024, 1024, 0},
		{"plate", "b2b92c44f2ae1f56ecb9935c2d3bbd98b3a3303e3d6c8d3a589dac6e2172d8d2", "blue moonlight across the floor", 1344, 768, 2},
	} {
		dir := filepath.Join(base, card.name)
		raw := testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, "render.json")))(t)
		if artifact.SHA256Hex(raw) != card.receipt {
			t.Fatalf("changed %s capture", card.name)
		}
		var request flowReceipt
		testcheck.NoError(t, json.Unmarshal(raw, &request))
		if !strings.Contains(request.Request.Prompt, card.subject) || request.Warm || len(request.References) != 0 {
			t.Fatalf("unexpected %s request", card.name)
		}
		testcheck.NoError(t, readFlow(dir, "1768903768fcd23837b7ca5099a55912a22d110d", request.Request.Prompt, card.width, card.height, 42, "bookstudio-z", true, &request))
		checkSimpleSchedule(t, dir)
		// A red jacket and a blue-lit floor both occupy the lower center.
		pixels := flowPixelsAt(t, filepath.Join(dir, "output.png"), image.Rect(0, 0, card.width, card.height))
		var rgb [3]int
		for y := 3 * card.height / 4; y < card.height; y++ {
			for x := card.width / 4; x < 3*card.width/4; x++ {
				for c := range rgb {
					rgb[c] += int(pixels[4*(y*card.width+x)+c])
				}
			}
		}
		if rgb[card.channel] <= max(rgb[1], rgb[2-card.channel]) {
			t.Fatalf("%s lower center has RGB totals %v", card.name, rgb)
		}
	}
}

// TestBookStudioZImage runs the original mixed checkpoint. The comparison
// server required the twelve NVFP4 matrices decoded into BF16 before load.
// This checks the schedule and seed correspondence only.
func TestBookStudioZImage(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	dir := filepath.Join(t.TempDir(), "draw")
	args := []string{"-render-z-image", "A red cup on the table.", "-seed", "42", "-render-set", "width=1344,height=768", "-bookstudio-z"}
	testcheck.NoError(t, runEvaluationCommand(append(args, "-model-path", roots.References("bookstudio"), "-media-out", dir)...))
	testcheck.NoError(t, runEvaluationCommand(append(args, "-reference-render", dir)...))
	if runEvaluationCommand(append(args[:len(args)-1], "-reference-render", dir)...) == nil {
		t.Fatal("BookStudio receipt reused for Fantasi")
	}
	checkSimpleSchedule(t, dir)
	stock := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "z-image-turbo", "bookstudio-decoded")
	pixels := flowPixels(t, filepath.Join(dir, "output.png"))
	first := filepath.Join(stock, "42.png")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, first))(t).DigestHex() != "18cde50f66e00093352511643525adb2e9bf499e631600b4fc8cbdced0eb264a" {
		t.Fatal("changed server reference")
	}
	if flowSquaredError(pixels, flowPixels(t, first)) >= flowSquaredError(pixels, flowPixels(t, filepath.Join(stock, "43.png"))) {
		t.Fatal("BookStudio draw closer to a different seed")
	}
}

// Replay the real first draw, with the same inputs the candidate CLI used.
func TestFlux2Klein4BFirstRender(t *testing.T) {
	roots := replayRoots(t)
	directory := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b", "native", "1024x1024")
	replay := func(prompt string) error {
		return runEvaluationAt(kleinFirstBase, "-render-klein", prompt, "-seed", "42", "-reference-render", directory)
	}
	testcheck.NoError(t, replay("A red cup on the table."))
	if err := replay("A blue cup on the table."); err == nil {
		t.Fatal("an unrelated prompt received the saved picture")
	}
	checkKleinInputs(t, roots, directory, "1024x1024")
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

// TestKleinResidentDraws compares two different seeds with the original per-request loads.
func TestKleinResidentDraws(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b")
	dir := filepath.Join(base, "resident", "1344x768")
	testcheck.NoError(t, runEvaluationAt("45669c4cb09bcb6ef314ef224d88591da0c57716", "-render-klein", "A red cup on the table.", "-seed", "42", "-render-set", "width=1344,height=768", "-cases", "2", "-reference-render", dir))
	checkKleinInputs(t, roots, dir, "1344x768")
	for _, part := range []string{"", "warm"} {
		type record struct {
			Files  map[string]artifact.ID
			Stages []processmeasure.Part
		}
		var old, now record
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(base, "native", "1344x768", part, "render.json"), &old))
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, part, "render.json"), &now))
		if !maps.Equal(old.Files, now.Files) {
			t.Fatal("resident execution changed tensors or pixels")
		}
		counts := map[string]int{}
		for _, stage := range now.Stages {
			counts[stage.Name] += stage.Times
		}
		loads := 1
		if part == "warm" {
			loads = 0
		}
		if counts["encode prompt"] != loads || counts["spatial decoder compiled"] != loads || counts["velocity"] != 4 || counts["VAE"] != 1 {
			t.Fatalf("unexpected %q request stages %v", part, counts)
		}
	}
}

func checkKleinInputs(t *testing.T, roots dataroot.Roots, directory, size string, extra ...string) {
	t.Helper()
	for _, name := range append([]string{"ids.i32", "sigmas.f32"}, extra...) {
		reference := roots.References("flux2-klein-4b", "532d2c15c4", size, name)
		if name == "hidden.f32" {
			mediatest.KleinHidden(t, reference, testcheck.Must(artifact.ReadContentFile(filepath.Join(directory, name)))(t))
			continue
		}
		want := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, reference))(t)
		got := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(directory, name)))(t)
		if got != want {
			t.Fatalf("%s differs from stable-diffusion.cpp", name)
		}
	}
}

// TestLiveFlowDraws exercises both installed pipelines on the current build.
// An old receipt cannot satisfy this check. A matched seed is a smoke test,
// independent of the larger held-out quality comparison.
func TestLiveFlowDraws(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	for _, tc := range []struct{ flag, model, fileset, stock, first string }{
		{"-render-klein", "flux2-klein-4b", "004c5cd45fc1b6f0", filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b", "stock"), "bd4e5c60e7f7b866bb9cfd012c5ba8ca82507db668292e47c33403b08580bc04"},
		{"-render-z-image", "z-image-turbo", "f3474f68ad26d594", roots.References("z-image-turbo", "532d2c15c4"), "4cb4e9c723896bb4b11014689b298b49ea7bcc42cdbc1ccb60efe3766f93db0b"},
	} {
		t.Run(tc.model, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "draw")
			request := []string{tc.flag, "A red cup on the table.", "-seed", "42", "-render-set", "width=1344,height=768"}
			testcheck.NoError(t, runEvaluationCommand(append(request, "-flow-sage", "-model-path", roots.References(tc.model, tc.fileset), "-media-out", dir)...))
			testcheck.NoError(t, runEvaluationCommand(append(request, "-flow-sage", "-reference-render", dir)...))
			if runEvaluationCommand(append(request, "-reference-render", dir)...) == nil {
				t.Fatal("8-bit receipt accepted for the original recipe")
			}
			if tc.flag == "-render-klein" {
				checkKleinStages(t, roots, dir, "1344x768")
				square := filepath.Join(t.TempDir(), "square")
				testcheck.NoError(t, runEvaluationCommand(tc.flag, "A red cup on the table.", "-seed", "42", "-render-set", "width=1024,height=1024", "-flow-sage", "-model-path", roots.References(tc.model, tc.fileset), "-media-out", square))
				checkKleinStages(t, roots, square, "1024x1024")
			}
			first := filepath.Join(tc.stock, "42.png")
			if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, first))(t).DigestHex() != tc.first {
				t.Fatal("pinned server PNG changed")
			}
			got := flowPixels(t, filepath.Join(dir, "output.png"))
			if flowSquaredError(got, flowPixels(t, first)) >= flowSquaredError(got, flowPixels(t, filepath.Join(tc.stock, "43.png"))) {
				t.Fatal("draw closer to a different seed")
			}
		})
	}
}

// TestZImageInitialPicture compares Fantasi's strength-0.7 fallback with
// sd-server on the same initial PNG. The prompt alone is a different request.
func TestZImageInitialPicture(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	stock := roots.References("z-image-turbo", "532d2c15c4")
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	dir := filepath.Join(t.TempDir(), "draw")
	init := filepath.Join(stock, "42.png")
	request := []string{"-render-z-image", "A blue cup on the table.", "-seed", "42", "-init-image", init}
	testcheck.NoError(t, runEvaluationCommand(append(request, "-model-path", roots.References("z-image-turbo", "f3474f68ad26d594"), "-media-out", dir)...))
	testcheck.NoError(t, runEvaluationCommand(append(request, "-reference-render", dir)...))
	request[len(request)-1] = filepath.Join(stock, "43.png")
	if runEvaluationCommand(append(request, "-reference-render", dir)...) == nil {
		t.Fatal("reused draw with a different initial picture")
	}
	got := flowPixels(t, filepath.Join(dir, "output.png"))
	want := filepath.Join(stock, "init", "42.png")
	if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, want))(t).DigestHex() != "e1720bdec203e23e789157b32f7b181fdb8e5006fafa7804d25b5863569691c9" {
		t.Fatal("changed stock image-to-image reference")
	}
	diff := flowSquaredError(got, flowPixels(t, want))
	if diff >= flowSquaredError(got, flowPixels(t, init)) || diff >= flowSquaredError(got, flowPixels(t, filepath.Join(stock, "init", "43.png"))) {
		t.Fatalf("expected a closer match to the reference than to the input or the other seed, error %d", diff)
	}
}

// TestBookStudioFluxDraws checks the generated cup and the requested edit
// through the command. The two seeds provide a local correspondence check.
func TestBookStudioFluxDraws(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	private, _ := overgodbtest.ScratchDataRoot(t, filepath.Dir(roots.Store))
	t.Setenv(dataroot.Env, filepath.Dir(private.Store))
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "flux-dev")
	for _, tc := range []struct {
		name, prompt string
		width        int
		digest       [2]string
	}{
		{"krea", "A red cup on the table.", 1024, [2]string{"2a1998bb9c93de5789ace89e907d5ad80ad4c86df527bd2861d2f958523e23ae", "8898374c5a800cd291ab5a8a16ae3c53a9ff156d25c439b6ee6b06188e8a0888"}},
		{"kontext", "Change the cup to blue. Keep the rest unchanged.", 768, [2]string{"15cb5cd2ab4e9f93869a479bb993e3f0c4956c6a4c81e09a69118a09fdca5868", "89223ea8f55590bc138b75066f0e042fa06faea53567c920bc7effb67e8e765e"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bounds := image.Rect(0, 0, tc.width, 1024)
			var stock [2][]byte
			for i, name := range []string{"42.png", "43.png"} {
				path := filepath.Join(base, tc.name+"-stock", name)
				if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != tc.digest[i] {
					t.Fatal("changed server reference")
				}
				stock[i] = flowPixelsAt(t, path, bounds)
			}
			dir := filepath.Join(t.TempDir(), "draw")
			args := []string{"-render-flux-dev", tc.prompt, "-seed", "42", "-flow-sage"}
			edit := tc.name == "kontext"
			if edit {
				args = append(args, "-ref-image", filepath.Join(base, "krea-stock", "42.png"))
			}
			testcheck.NoError(t, runEvaluationCommand(append(args, "-model-path", roots.References("bookstudio", "flux1-"+tc.name), "-media-out", dir)...))
			testcheck.NoError(t, runEvaluationCommand(append(args, "-reference-render", dir)...))
			if edit {
				args[len(args)-1] = filepath.Join(base, "krea-stock", "43.png")
				if runEvaluationCommand(append(args, "-reference-render", dir)...) == nil {
					t.Fatal("accepted a different source image")
				}
			}
			got := flowPixelsAt(t, filepath.Join(dir, "output.png"), bounds)
			if flowSquaredError(got, stock[0]) >= flowSquaredError(got, stock[1]) {
				t.Error("result closer to another seed")
			}
			// The central fifth is inside the cup in both pinned seed-42 pictures.
			var red, blue int
			for y := 2 * bounds.Dy() / 5; y < 3*bounds.Dy()/5; y++ {
				for x := 2 * tc.width / 5; x < 3*tc.width/5; x++ {
					at := 4 * (y*tc.width + x)
					red += int(got[at])
					blue += int(got[at+2])
				}
			}
			if edit && blue <= red || !edit && red <= blue {
				t.Errorf("wrong cup color, red %d blue %d", red, blue)
			}
		})
	}
}

func checkSimpleSchedule(t *testing.T, dir string) {
	t.Helper()
	// Euler/simple takes training times 1000, 875, ..., 125, then zero.
	want := []float32{1, 21.0 / 22, 9.0 / 10, 5.0 / 6, 3.0 / 4, 9.0 / 14, 1.0 / 2, 3.0 / 10, 0}
	data := testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, "sigmas.f32")))(t)
	got := make([]float32, len(want))
	n := testcheck.Must(binary.Decode(data, binary.LittleEndian, got))(t)
	if n != len(data) || !slices.Equal(got, want) {
		t.Fatalf("BookStudio sigmas %v", got)
	}
}
