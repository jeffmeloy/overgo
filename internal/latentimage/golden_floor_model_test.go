//go:build modeltest

package latentimage

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/cuda/driver"
	"overgo/internal/media"
	"overgo/internal/processmeasure"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// goldenFloorMargin is how far below its first measured run a section's floor is set (moss-ultra-compare/golden-floor),
// the margin the section checks set theirs by.
const goldenFloorMargin = 3

// pictureSquare is the side, in pixels, of the squares a picture's agreement is read over, as the Krea golden reads
// its (fixtures/krea/own_picture.json).
const pictureSquare = 8

// goldenFloors are each case's floors, its final latent's and its finished picture's agreement with ComfyUI's in dB
// over squares, each its first measured run's less goldenFloorMargin (2026-11-17; text to image and prompt mode 3
// 2026-11-22). ComfyUI runs the Base's projections in int8 with its activations quantized per row, overgo the weights
// decoded to bfloat16, and ComfyUI repeats itself exactly (pass-1 against pass-2, 354 dB, and the real-1 and builder-1
// runs against real-2 and builder-2, file for file), so the agreement is how far the two arithmetics part over 50
// steps. Text to image is held on a real prompt (realPrompt, the real-1 run) and mode 3 on the builder filled, its
// fields, palette, regions and characters (the builder-1 run), whose layout prompt overgo renders to ComfyUI's byte for
// byte (moss-real-prompt): on the workflow's saved empty prompt and an empty builder they had kept 1.61 and 0.93 dB of
// their latents, near a reseeded draw's, where the real prompt keeps 16.62 dB. Mode 3's layout prompt parts its draw
// the most of the sections (3.78 dB), well over its reseeded draw (-2.46 dB); a picture or depth map holds its section.
var goldenFloors = map[string]goldenFloor{
	"text to image":                 {latent: 16.62 - goldenFloorMargin, picture: 38.47 - goldenFloorMargin},
	"prompt mode 2":                 {latent: 15.57 - goldenFloorMargin, picture: 32.73 - goldenFloorMargin},
	"prompt mode 3":                 {latent: 3.78 - goldenFloorMargin, picture: 17.98 - goldenFloorMargin},
	"image to image at denoise 0.6": {latent: 17.91 - goldenFloorMargin, picture: 32.94 - goldenFloorMargin},
	"depth control":                 {latent: 14.13 - goldenFloorMargin, picture: 28.08 - goldenFloorMargin},
}

// realPrompt is the prompt text to image and its Turbo section were recorded on (the real-1 and real-2 runs).
const realPrompt = "A red fox sitting in fresh snow at the edge of a birch forest at dawn, soft golden light on its fur, its breath visible in the cold air"

// goldenFloor is a case's floors: its final latent's and its finished picture's least agreement with ComfyUI's, in dB.
type goldenFloor struct{ latent, picture float64 }

// goldenCase is one section or prompt mode of the MOSS Ultra workflow as a recording of it holds it: the run and
// section it was recorded in, its sampler (whose final latent the recorder saved), the node that saved its finished
// picture, the request that asks it, and that request with its input changed.
type goldenCase struct {
	name, run, slug   string
	sampler, finished string
	compareMerge      bool
	request           func(t testing.TB, recording comfySection) Request
	control           func(t *testing.T, request Request) Request
}

// reseeded is a request drawn from other noise, the control of a section drawn from noise alone.
func reseeded(_ *testing.T, request Request) Request {
	request.Seed++
	return request
}

// textSection is a text to image section's request as its recording asks it at 1024 x 576: the prompts its preview
// nodes show, its sampler's guidance, steps and seed on ER-SDE and bong_tangent, and its finishing's sharpening.
func textSection(t testing.TB, recording comfySection, sampler, positive, negative, sharpen string) Request {
	t.Helper()
	inputs := recording.inputs(sampler)
	if inputs["sampler_name"] != "er_sde" || inputs["scheduler"] != sampling.ScheduleBongTangent || len(recording.Texts[positive]) != 1 || len(recording.Texts[negative]) != 1 {
		t.Fatalf("the recording's sampler is %v with prompts %v; want ER-SDE on bong_tangent and one prompt of each", inputs, recording.Texts)
	}
	guidance := float32(inputs["cfg"].(float64))
	finishing := recording.inputs(sharpen)
	return Request{Prompt: recording.Texts[positive][0], NegativePrompt: recording.Texts[negative][0], GuidanceScale: &guidance, Width: 1024, Height: 576,
		Steps: int(inputs["steps"].(float64)), Seed: int64(inputs["seed"].(float64)),
		Schedule: &sampling.Schedule{Sampler: sampling.SamplerERSDE, Name: sampling.ScheduleBongTangent},
		Sharpen:  &media.Sharpening{Radius: int(finishing["sharpen_radius"].(float64)), Sigma: finishing["sigma"].(float64), Alpha: finishing["alpha"].(float64)}}
}

// goldenCases are the workflow's sections that run MOSS's 50 steps and its prompt modes, each recorded at 1024 x 576;
// image to image at denoise 1 starts from the noise alone, the same run as text to image, so it is not a case of its own
// (moss-real-prompt).
var goldenCases = []goldenCase{
	{name: "text to image", run: "real-1", slug: "text-to-image", sampler: "598", finished: "482", control: reseeded,
		request: func(t testing.TB, recording comfySection) Request {
			t.Helper()
			if recording.Set["670.megapixels"] != 0.5625 || recording.Set["459.value"] != realPrompt || len(recording.Texts["436"]) != 1 || recording.Texts["436"][0] != realPrompt {
				t.Fatalf("the recording set %v and used the prompt %v; want the canvas at 1024 x 576 and the real prompt", recording.Set, recording.Texts["436"])
			}
			return textSection(t, recording, "598", "436", "592", "599")
		}},
	{name: "prompt mode 2", run: "mode-2", slug: "text-to-image", sampler: "598", finished: "482", control: reseeded,
		request: func(t testing.TB, recording comfySection) Request {
			t.Helper()
			if recording.Set["483.value"] != float64(2) {
				t.Fatalf("the recording set %v; want prompt mode 2", recording.Set)
			}
			// Mode 2's text is sampled, so the section is held as drawn from the text ComfyUI's enhancer wrote.
			return textSection(t, recording, "598", "436", "592", "599")
		}},
	{name: "prompt mode 3", run: "builder-1", slug: "text-to-image", sampler: "598", finished: "482", control: reseeded,
		request: func(t testing.TB, recording comfySection) Request {
			t.Helper()
			builder := recording.inputs("450")
			field := func(name string) string { value, _ := builder[name].(string); return value }
			var palette []string
			var regions []LayoutRegion
			testcheck.NoError(t, json.Unmarshal([]byte(field("style_palette_data")), &palette))
			testcheck.NoError(t, json.Unmarshal([]byte(field("elements_data")), &regions))
			characters, _ := recording.inputs("707:702:435")["character_boxes"].(string)
			if recording.Set["483.value"] != float64(3) || field("high_level_description") == "" || len(palette) == 0 || len(regions) == 0 || characters == "" {
				t.Fatalf("the recording set %v; want mode 3 with the builder's fields, palette, regions and characters filled", recording.Set)
			}
			request := textSection(t, recording, "598", "436", "592", "599")
			request.Prompt = ""
			request.Layout = &LayoutDraft{Description: field("high_level_description"), Background: field("background"), Style: field("style"),
				Photo: field("style.photo"), ArtStyle: field("style.art_style"), Aesthetics: field("aesthetics"), Lighting: field("lighting"), Medium: field("medium"),
				Palette: palette, Regions: regions, Characters: characters}
			return request
		}},
	{name: "image to image at denoise 0.6", run: "denoise", slug: "image-to-image", sampler: imageToImageSampler, finished: "604", control: mirroredPicture,
		request: func(t testing.TB, recording comfySection) Request {
			t.Helper()
			request := denoiseSection(t, recording)
			request.Sharpen = textSection(t, recording, imageToImageSampler, "585", "586", "603").Sharpen
			return request
		}},
	{name: "depth control", compareMerge: true, run: "pass-1", slug: "depth-control", sampler: depthControlSampler, finished: "610",
		request: func(t testing.TB, recording comfySection) Request {
			t.Helper()
			request, _ := depthControlSection(t, recording)
			return request
		},
		control: func(t *testing.T, request Request) Request {
			t.Helper()
			control := *request.Control
			depthMap := testcheck.Must(base64.StdEncoding.DecodeString(control.Map))(t)
			control.Map = base64.StdEncoding.EncodeToString(mirrored(t, depthMap))
			request.Control = &control
			return request
		}},
}

// TestUltraSectionsHoldTheirGoldenFloors holds overgo's MOSS on the MOSS Ultra workflow's own files (ultraModelRoot) to
// the workflow's recordings (moss-ultra-compare/golden-floor): each section that runs MOSS's 50 steps, and each prompt
// mode, asked as its recording asks it, keeps its final latent and its finished picture above their floors of agreement
// with ComfyUI's, in dB over squares; and the same request with its input changed, other noise for a section drawn
// from noise and the picture or map mirrored for one drawn from them, keeps its final latent below, so each floor
// holds the input's part. Depth control's schedule is ComfyUI's sigmas exactly (moss-ultra-sections/depth-control),
// held before any case is drawn.
func TestUltraSectionsHoldTheirGoldenFloors(t *testing.T) {
	// What needs no draw is held first, on any machine (SQA-410): a reference of no signal is no reading, and a case
	// that declares no floor is refused before any case is drawn.
	t.Run("refusals", func(t *testing.T) {
		if _, err := decibels([]float32{0.5, -0.25}, []float32{0, 0}); err == nil {
			t.Error("a reference of no signal was read as an agreement")
		}
		if agreement, err := decibels([]float32{0.5, -0.25}, []float32{0.5, -0.25}); err != nil || !math.IsInf(agreement, 1) {
			t.Errorf("agreement with a reference that has signal read %v (%v); want +Inf where nothing differs", agreement, err)
		}
		if missing := undeclaredFloors(append(slices.Clone(goldenCases), goldenCase{name: "a case with no floor"}), goldenFloors); !slices.Equal(missing, []string{"a case with no floor"}) {
			t.Errorf("the cases with no floor read %v; want the one added", missing)
		}
	})
	root := ultraModelRoot(t)
	profile := testcheck.Must(ResolveProfile(root))(t)
	// The schedule reads none of the control, so the request is built without its depth map.
	t.Run("depth control sigmas", func(t *testing.T) {
		recording := readComfySection(t, "pass-1", "depth-control")
		schedule := testcheck.Must(profile.rotarySchedule(t.Context(), depthControlRequest(t, recording)))(t)
		recorded := recording.Sigmas[depthControlSampler]
		if len(schedule.Sigmas) != len(recorded) {
			t.Fatalf("the schedule has %d sigmas; want ComfyUI's %d", len(schedule.Sigmas), len(recorded))
		}
		for index, sigma := range recorded {
			if float32(schedule.Sigmas[index]) != float32(sigma) {
				t.Errorf("the schedule's sigma %d is %v; want ComfyUI's %v", index, schedule.Sigmas[index], sigma)
			}
		}
	})
	holdGoldenFloors(t, root, profile, goldenCases, goldenFloors)
}

// undeclaredFloors names each case that declares no floor.
func undeclaredFloors(cases []goldenCase, floors map[string]goldenFloor) []string {
	var missing []string
	for _, golden := range cases {
		if _, declared := floors[golden.name]; !declared {
			missing = append(missing, golden.name)
		}
	}
	return missing
}

// holdGoldenFloors draws each case as its recording asks it, and with its input changed, on the root, and holds its
// final latent and finished picture to its floors through internal/testutil (media-common/floors).
func holdGoldenFloors(t *testing.T, root string, profile Profile, cases []goldenCase, floors map[string]goldenFloor) {
	t.Helper()
	names := make([]string, len(cases))
	shared := make(map[string]testutil.MediaFloor, len(floors))
	for i, golden := range cases {
		names[i] = golden.name
	}
	for name, floor := range floors {
		shared[name] = testutil.MediaFloor{Latent: floor.latent, Picture: floor.picture}
	}
	testcheck.NoError(t, testutil.CheckFloors(names, shared))
	for _, golden := range cases {
		reading := readGoldenCase(t, root, profile, golden)
		if err := testutil.HoldFloor(golden.name, testutil.MediaReading{Latent: reading.latent, Picture: reading.picture, ControlLatent: reading.control}, shared[golden.name]); err != nil {
			t.Error(err)
		}
	}
}

// goldenReading is a case's agreement with its recording, in dB: its final latent's, its finished picture's, and its
// final latent's with its input changed.
type goldenReading struct{ latent, picture, control float64 }

// The served latent is also the INT8 arm of the adapter comparison. A
// separate load draws the BF16 control. Only the served image is decoded.
func readGoldenCase(t *testing.T, root string, profile Profile, golden goldenCase) goldenReading {
	t.Helper()
	recording := readComfySection(t, golden.run, golden.slug)
	request := golden.request(t, recording)
	wantLatent, wantPicture := recording.latent(t, golden.sampler), recording.picture(t, golden.finished)
	ctx, stages := processmeasure.WithDeviceStages(t.Context(), driver.StagePeakBytes, driver.ResetStagePeakBytes)
	held, watch := driver.ProcessCurrentBytes(), processmeasure.NewStopwatch()
	draw := func(merged bool) goldenReading {
		t.Helper()
		served := samplingInt8
		samplingInt8 = merged
		defer func() { samplingInt8 = served }()
		loaded := processmeasure.Stage(ctx, "section generator loaded")
		generator, err := LoadGenerator(ctx, root, profile, request)
		loaded()
		testcheck.NoError(t, err)
		defer closeReporting(t, generator)
		latent := func(r Request) []float32 {
			t.Helper()
			session := testcheck.Must(generator.prepare(ctx, r))(t)
			testcheck.Must(generator.integrate(ctx, session))(t)
			return testcheck.Must(generator.rotary.latent.outputs.CopyToHost(ctx, generator.rotary.latent.node))(t).Data
		}
		final := latent(request)
		t.Logf("%s, int8 %t: the final latent hashes %s", golden.name, merged, sha256Hex(driver.Bytes(final)))
		reading := goldenReading{latent: decibelsOverSquares(t, final, wantLatent)}
		if merged {
			picture := testcheck.Must(generator.decode(ctx, generator))(t)
			reading.picture = pictureDecibels(t, picture.Data, wantPicture)
			changed := golden.control(t, request)
			testcheck.NoError(t, generator.Reset(ctx, changed))
			reading.control = decibelsOverSquares(t, latent(changed), wantLatent)
		}
		return reading
	}
	if !samplingInt8 {
		t.Fatal("the served sections require INT8 projections")
	}
	adapter := golden.compareMerge
	if adapter && len(request.applied()) == 0 {
		t.Fatalf("%s is missing its recorded adapters", golden.name)
	}
	var before float64
	if adapter {
		before = draw(false).latent
	}
	reading := draw(true)
	if adapter {
		t.Logf("%s: the final latent keeps %.2f dB with its adapters merged into int8 projections, %.2f dB in BF16", golden.name, reading.latent, before)
		if !(reading.latent >= before) {
			t.Errorf("%s keeps %.2f dB of its recording's latent with its adapters merged into int8 projections, %.2f dB in BF16; want the merge's at least BF16's", golden.name, reading.latent, before)
		}
	}
	wall := testcheck.Must(watch.Elapsed())(t)
	var ledger strings.Builder
	testcheck.Must(stages.Report(&ledger, time.Duration(wall)))(t)
	t.Logf("%s:\n%s", golden.name, ledger.String())
	times := map[string]int{}
	for _, part := range testcheck.Must(stages.Parts())(t) {
		times[part.Name] = part.Times
	}
	loads := 1
	if adapter {
		loads++
	}
	if times["section generator loaded"] != loads || times["picture denoised"] != loads+1 || times["picture decoded"] != 1 {
		t.Errorf("%s: want one draw per precision, one changed input and only the served picture decoded, got %v", golden.name, times)
	}
	if left := driver.ProcessCurrentBytes(); left > held {
		t.Errorf("%s left %d bytes on the device after closing, over the %d held before it loaded", golden.name, left, held)
	}
	t.Logf("%s: the final latent keeps %.2f dB, the finished picture %.2f dB over %d-pixel squares; with its input changed the latent keeps %.2f dB",
		golden.name, reading.latent, reading.picture, pictureSquare, reading.control)
	return reading
}

// picture is the PNG the recorder saved of node, by the SHA-256 the recording names.
func (s comfySection) picture(t *testing.T, node string) []byte {
	t.Helper()
	for _, file := range s.Files {
		if file.Node != node {
			continue
		}
		path := filepath.Join(s.folder, file.Name)
		data := testcheck.Must(os.ReadFile(path))(t)
		if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != file.SHA256 {
			t.Fatalf("%s hashes %x; want the recorded %s", path, sum, file.SHA256)
		}
		return data
	}
	t.Fatalf("the recording keeps no picture of %s", node)
	return nil
}

// pictureDecibels delegates to internal/testutil.PictureDecibels (media-common/floors).
func pictureDecibels(t *testing.T, got, want []byte) float64 {
	t.Helper()
	return testcheck.Must(testutil.PictureDecibels(got, want, pictureSquare))(t)
}
