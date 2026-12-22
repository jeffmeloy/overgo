//go:build modeltest

package main

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/draw"
	"image/png"
	"math"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/hostmath"
	"overgo/internal/jsonfile"
	"overgo/internal/latentimage"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

const (
	kleinFirstBase = "54fd8e95a4f4b453aca5c0720e8b7c307469ae90"
	kleinWideBase  = "8b4ee55c7250e658b9671f1b434acdbbf7d1aa32"
	kleinHalfBase  = "acad52cfefb42ec0ccaf6d6540711bc3ab28557e"
)

// TestFlux2Klein4BMatchedVerdict reproduces a fixed comparison, including losses.
// A replay gives no evidence about a newer generator or an unseen prompt.
func TestFlux2Klein4BMatchedVerdict(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b")
	upstream := roots.References("flux2-klein-4b", "532d2c15c4")
	read := func(path string) []byte { return testcheck.Must(artifact.ReadContentFile(path))(t) }

	// Pin both producers' receipts, the raw jobs, device traces and independent
	// C API captures. The CLI checks the native files against their receipts.
	sums := read(filepath.Join(base, "SHA256SUMS"))
	if artifact.SHA256Hex(sums) != "588de281d3cdc9a8a3e5159aa41d083daa93c41225fe2f1990bb253d1242910f" {
		t.Fatal("Klein comparison inputs changed")
	}
	for line := range strings.Lines(string(sums)) {
		digest, name, _ := strings.Cut(strings.TrimSpace(line), "  ")
		path := filepath.Join(base, name)
		if suffix, ok := strings.CutPrefix(name, "diagnostic/"); ok {
			path = filepath.Join(upstream, suffix)
		}
		if artifact.SHA256Hex(read(path)) != digest {
			t.Fatalf("changed comparison input %s", name)
		}
	}

	const prompt = "A red cup on the table."
	for _, size := range []string{"1024x1024", "1344x768"} {
		width, height, _ := strings.Cut(size, "x")
		commit := kleinWideBase
		if size == "1024x1024" {
			commit = kleinFirstBase
		}
		native, reference := filepath.Join(base, "native", size), filepath.Join(upstream, size)
		testcheck.NoError(t, runEvaluationAt(commit, "-render-klein", prompt, "-seed", "42", "-render-set", "width="+width+",height="+height, "-reference-render", native))
		for _, name := range []string{"ids.i32", "sigmas.f32"} {
			if !bytes.Equal(read(filepath.Join(native, name)), read(filepath.Join(reference, name))) {
				t.Fatalf("%s %s differs from upstream", size, name)
			}
		}
		for _, name := range []string{"noise.f32", "hidden.f32", "velocity.f32", "latent.f32"} {
			got, want := kleinVectors(t, native, reference, name)
			kleinDistance(t, size+" "+name, got, want)
		}
	}

	wide := filepath.Join(base, "native", "1344x768")
	testcheck.NoError(t, runEvaluationAt(kleinWideBase, "-render-klein", prompt, "-seed", "43", "-render-set", "width=1344,height=768", "-reference-render", filepath.Join(wide, "warm")))
	stock := filepath.Join(base, "stock")
	if !bytes.Equal(flowPixels(t, filepath.Join(stock, "42.png")), flowPixels(t, filepath.Join(upstream, "1344x768", "output.png"))) {
		t.Fatal("instrumented output differs from the timed server")
	}
	for i, seed := range []string{"42", "43"} {
		directory := []string{wide, filepath.Join(wide, "warm")}[i]
		var job struct {
			Started, Completed int64
			Status             string
		}
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(stock, seed+".job.json"), &job))
		if job.Status != "completed" || job.Completed <= job.Started {
			t.Fatal("missing server result")
		}
		for _, path := range []string{filepath.Join(directory, "render.json"), filepath.Join(stock, seed+".json")} {
			var r struct {
				Setup  time.Duration `json:"setup_ns"`
				Render time.Duration `json:"render_ns"`
				Warm   bool
			}
			testcheck.NoError(t, jsonfile.Decode(path, &r))
			if r.Warm != (i == 1) || r.Render <= 0 || r.Setup <= 0 {
				t.Fatalf("invalid timing in %s", path)
			}
			t.Logf("%s setup %v request %v", path, r.Setup, r.Render)
		}
		t.Logf("seed %s server job %d ms", seed, job.Completed-job.Started)
	}
}

func flowPixels(t *testing.T, path string) []byte {
	t.Helper()
	return flowPixelsAt(t, path, image.Rect(0, 0, 1344, 768))
}
func flowPixelsAt(t *testing.T, path string, bounds image.Rectangle) []byte {
	t.Helper()

	src := testcheck.Must(png.Decode(bytes.NewReader(testcheck.Must(artifact.ReadContentFile(path))(t))))(t)
	if src.Bounds() != bounds {
		t.Fatalf("%s has unexpected dimensions", path)
	}
	rgba := image.NewRGBA(src.Bounds())
	draw.Draw(rgba, rgba.Bounds(), src, image.Point{}, draw.Src)
	return rgba.Pix
}

// TestZImageTurboNative checks seed correspondence against two independent
// sd-server PNGs. This smoke does not estimate population quality.
func TestZImageTurboNative(t *testing.T) {
	roots := replayRoots(t)
	native := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "z-image-turbo", "native", "1344x768")
	replay := func(flag string) error {
		return runEvaluationAt("0250f34bd7d73f74934d3458d55c300f8ce21553", flag, "A red cup on the table.", "-seed", "42", "-render-set", "width=1344,height=768", "-cases", "2", "-reference-render", native)
	}
	testcheck.NoError(t, replay("-render-z-image"))
	if replay("-render-klein") == nil {
		t.Fatal("Z-Image accepted as Klein")
	}
	var stock [2][]byte
	for i, digest := range []string{"4cb4e9c723896bb4b11014689b298b49ea7bcc42cdbc1ccb60efe3766f93db0b", "71b605901a9598c412acdd44e174486a309de1849101f87b1b9450844920820c"} {
		path := roots.References("z-image-turbo", "532d2c15c4", []string{"42.png", "43.png"}[i])
		if id := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t); id.DigestHex() != digest {
			t.Fatal("changed stock PNG")
		}
		stock[i] = flowPixels(t, path)
	}
	for i, part := range []string{"", "warm"} {
		got := flowPixels(t, filepath.Join(native, part, "output.png"))
		var errorSum [2]int64
		for j, ref := range stock {
			errorSum[j] = flowSquaredError(got, ref)
		}
		t.Logf("seed %d matching and swapped RGB squared errors %v", 42+i, []int64{errorSum[i], errorSum[1-i]})
		verdict := stillPass
		if errorSum[i] >= errorSum[1-i] {
			verdict = stillFail
		}
		reportStillCheck(t, "Z-Image Turbo "+[]string{"42", "43"}[i], verdict, "closer to matching server seed than swapped seed")
	}
}

func flowSquaredError(a, b []byte) int64 {
	var sum int64
	for k, x := range a {
		d := int64(x) - int64(b[k])
		sum += d * d
	}
	return sum
}

// TestKleinReferenceRender compares the requested color change with the
// pinned server edit and rejects reuse with the references out of order.
func TestKleinReferenceRender(t *testing.T) {
	roots := replayRoots(t)
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b")
	z := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "z-image-turbo", "stock")
	images := []string{filepath.Join(base, "stock", "42.png"), filepath.Join(base, "stock", "43.png"), filepath.Join(z, "42.png"), filepath.Join(z, "43.png")}
	original := flowPixels(t, images[0])
	for i, digest := range []string{"52714b55e7eb0a5183001ef1f1aeea4b8dab3f071a253040995a1959ec2728cd", "c76fa41356f454025e3f5c56f13eb3061ee53e077da4492d7e3a8e8640924201"} {
		seed := []string{"42", "43"}[i]
		dir := filepath.Join(base, "edit-native", seed)
		args := []string{"-render-klein", "Change the cup in the first picture to blue. Keep the rest unchanged.", "-reference-render", dir, "-seed", seed}
		for _, file := range images[:1+3*i] {
			args = append(args, "-ref-image", file)
		}
		testcheck.NoError(t, runEvaluationAt("40f0d8d0227fea80e1f61c4a8997ce0ae5792fb9", args...))
		if i == 1 {
			last := len(args) - 1
			args[last], args[last-2] = args[last-2], args[last]
			if runEvaluationAt("40f0d8d0227fea80e1f61c4a8997ce0ae5792fb9", args...) == nil {
				t.Fatal("swapped references accepted")
			}
		}
		path := roots.References("flux2-klein-4b", "532d2c15c4", "edits", seed+".png")
		if testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex() != digest {
			t.Fatal("stock edit changed")
		}
		stock, got := flowPixels(t, path), flowPixels(t, filepath.Join(dir, "output.png"))
		delta := flowSquaredError(got, stock)
		if delta >= flowSquaredError(original, stock) || delta >= flowSquaredError(original, got) {
			t.Fatalf("seed %s: edit does not distinguish the server output from the input", seed)
		}
	}
}

func kleinFloats(t *testing.T, dir, name string) []float32 {
	t.Helper()
	data := testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, name)))(t)
	values := make([]float32, len(data)/4)
	if testcheck.Must(binary.Decode(data, binary.LittleEndian, values))(t) != len(data) {
		t.Fatalf("partial value in %s", name)
	}
	return values
}

func kleinVectors(t *testing.T, native, reference, name string) ([]float32, []float32) {
	t.Helper()
	got, want := kleinFloats(t, native, name), kleinFloats(t, reference, name)
	if name == "velocity.f32" || name == "latent.f32" {
		if len(got)%128 != 0 {
			t.Fatal("partial packed latent")
		}
		got = hostmath.Transpose2D(got, len(got)/128, 128)
	}
	return got, want
}

func kleinDistance(t *testing.T, label string, got, want []float32) float64 {
	t.Helper()
	cosine := evaluation.Cosine(got, want)
	if math.IsNaN(cosine) {
		t.Fatalf("%s incompatible tensors", label)
	}
	var squared, norm float64
	for i, v := range want {
		d := float64(got[i]) - float64(v)
		squared += d * d
		norm += float64(v) * float64(v)
	}
	relative := math.Sqrt(squared / norm)
	t.Logf("%s relative L2 %.8g cosine %.8g", label, relative, cosine)
	return relative
}

func checkKleinStages(t *testing.T, roots dataroot.Roots, dir, size string) {
	t.Helper()
	reference := roots.References("flux2-klein-4b", "532d2c15c4", size)
	pin := "8973da6e918c5118f7b61e0c563d378969f4ad3c2c9aaaf62c5de4e3d79f8c21"
	if size == "1024x1024" {
		pin = "bf07781f28928c64695e1f3f5dac7a3127e89825df19be58930f6dc0c8fcfe43"
	}
	checkStillFiles(t, reference, "SHA256SUMS", pin)
	checkKleinInputs(t, roots, dir, size, "noise.f32", "hidden.f32")
	// Use the matching accepted draw for the error budget. Only the
	// fresh draw can establish current execution.
	base := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "klein-4b")
	checkStillFiles(t, base, "half-ready/generation.sha256", "23d89f078f3aab221906019c6034398cc4a3cf32ee6d770cc83e881b7a443116")
	baseline := filepath.Join(base, "half-ready", size)
	width, height := 1344, 768
	if size == "1024x1024" {
		width, height = 1024, 1024
	}
	var previous flowReceipt
	testcheck.NoError(t, readFlow(baseline, kleinHalfBase, "A red cup on the table.", width, height, 42, "klein", true, &previous))
	var want []float32
	for _, stage := range []string{"velocity.f32", "latent.f32"} {
		old, ref := kleinVectors(t, baseline, reference, stage)
		got, _ := kleinVectors(t, dir, reference, stage)
		if kleinDistance(t, size+" "+stage, got, ref) > kleinDistance(t, "prior "+size+" "+stage, old, ref) {
			t.Errorf("%s %s drift exceeds previous Sage draw", size, stage)
		}
		want = ref
	}
	// Isolate VAE normalization from sampler drift. Reproduce the server's
	// four-decimal statistics on its exact latent, for all 128 channels.
	files, profile, err := latentimage.ResolvePackedFiles(roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"))
	testcheck.NoError(t, err)
	epsilon := float64(profile.Packed.Decoder.BatchEpsilon)
	vae := testcheck.Must(safetensors.OpenFile(files.VAE))(t)
	defer func() { testcheck.NoError(t, vae.Close()) }()
	means := testcheck.Must(safetensors.ReadF32(vae.Tensors["bn.running_mean"]))(t)
	variances := testcheck.Must(safetensors.ReadF32(vae.Tensors["bn.running_var"]))(t)
	decoder := kleinFloats(t, reference, "decoder.f32")
	if len(means) != 128 || len(variances) != 128 || len(decoder) != len(want) {
		t.Fatal("invalid decoder input shape")
	}
	rounded := func(value float64) float32 {
		v := float32(math.Round(value*10000) / 10000)
		if !(math.Abs(float64(v)-value) < epsilon/2) {
			t.Fatalf("normalization constant %g changed to %g", value, v)
		}
		return v
	}
	cells := len(want) / 128
	for ch, mean := range means {
		m, std := rounded(float64(mean)), rounded(math.Sqrt(float64(variances[ch])+epsilon))
		for i := ch * cells; i < (ch+1)*cells; i++ {
			if float32(want[i]*std)+m != decoder[i] {
				t.Fatalf("%s decoder input differs at channel %d cell %d", size, ch, i%cells)
			}
		}
	}
}
