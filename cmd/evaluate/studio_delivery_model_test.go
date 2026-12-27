//go:build modeltest

package main

import (
	"bytes"
	"flag"
	"fmt"
	"image"
	"image/draw"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// Run the complete study explicitly with go test -count=1 -v -tags=modeltest
// ./cmd/evaluate -run '^TestStudioRestorationAtMatchedSize$' -studio-delivery-study.
var deliveryStudy = flag.Bool("studio-delivery-study", false, "run all matched delivery measurements, including repeated GPU renders")

// First eight distinct videos by SHA-256("studio-delivery-v1/"+filename)
// outside the RTX calibration, at 24 fps with at least 25 frames and
// both sides at least 512. Use the first 25 frames and a centered crop.
// Never replace a case on a failed decode, slow render or bad score.
var deliverySources = []struct{ name, digest string }{
	{"goc-Gmr9aC8-Scene-0028", "7b4174a24a676bd93407af5c512875d86074269b80ae206ff253758036506bcd"},
	{"O9mOME40neY-Scene-0031", "884a603863902c84578f81b8f77476134bfd9c88d98d546bd37f769999c26752"},
	{"YSVCODivjL8-Scene-0003", "c5e7915db18711c2d8b6b54f64dba4d3365f7a28c2ba593b17f31df580ad6921"},
	{"ZiTwi9k1yuc-Scene-0015", "354178a5386169daa12cc414d5fb46538bb3d04bd2759f9dd6d0face208985c0"},
	{"hp65_UvYF-A-Scene-0173", "782ef88474c863c54ca132fbf8a16cd84dcac1b7de677cd853d52039eb5c3259"},
	{"YTUShCu5YYQ-Scene-0013", "9c8d70b05e3feac1bb7d85d7c07f46c9085247d3fece4bf48b682fec08a8d622"},
	{"KkOj_7mg5O4-Scene-0010", "428cf12c83c038db8d20ddb2cadf27d9591d60bfba2115f71efd98f186bf73f3"},
	{"AswyolwoIww-Scene-0055", "d921898d7a745011d0d42b24ee1888fb08bc5a76491fd597e2bc4f84f21a139a"},
}

var deliveryGrid = media.MP4Shape{Width: 512, Height: 512, Frames: 25, FPS: 24}

func deliveryFrames(t *testing.T, data []byte, grid media.MP4Shape) []image.Image {
	t.Helper()
	if got := testcheck.Must(media.MP4FrameGrid(data))(t); got != grid {
		t.Fatalf("unmatched delivery %+v, want %+v", got, grid)
	}
	frames := testcheck.Must(media.DecodeEncodedVideo(t.Context(), data, "", float64(grid.FPS), grid.Frames+1))(t)
	if len(frames) != grid.Frames {
		t.Fatalf("decoded %d frames, want %d", len(frames), grid.Frames)
	}
	return frames
}

func deliveryInputs(t *testing.T, path string) ([][]float32, []byte) {
	t.Helper()
	grid := deliveryGrid
	frames := testcheck.Must(media.DecodeVideoFile(t.Context(), path, "", float64(grid.FPS), grid.Frames))(t)
	if len(frames) != grid.Frames {
		t.Fatalf("source has %d frames", len(frames))
	}
	truth := make([][]float32, len(frames))
	crop := image.NewRGBA(image.Rect(0, 0, grid.Width, grid.Height))
	for i, pic := range frames {
		origin := pic.Bounds().Min.Add(pic.Bounds().Size().Sub(image.Pt(grid.Width, grid.Height)).Div(2))
		if !crop.Bounds().Add(origin).In(pic.Bounds()) {
			t.Fatalf("short source frame %d: %v", i, pic.Bounds())
		}
		draw.Draw(crop, crop.Bounds(), pic, origin, draw.Src)
		truth[i] = testcheck.Must(media.OpaqueStill(t.Context(), crop, 1))(t)
	}
	filter := fmt.Sprintf("crop=%d:%d,scale=%d:%d:flags=area,setsar=1", grid.Width, grid.Height, grid.Width/2, grid.Height/2)
	low := chainDecode(t, path, "-an", "-frames:v", fmt.Sprint(grid.Frames), "-vf", filter, "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4")
	return truth, low
}

func deliveryLanczos(t *testing.T, data []byte, small media.MP4Shape) latentvideo.EncodedVideo {
	t.Helper()
	small.Width /= 2
	small.Height /= 2
	encoder := testcheck.Must(latentvideo.NewMP4Encoder(t.Context(), testcheck.Must(media.FFmpeg())(t), small.FPS, latentvideo.UnitPixels))(t)
	defer func() { testcheck.NoError(t, encoder.Close()) }()
	for i, frame := range deliveryFrames(t, data, small) {
		pic := testcheck.Must(media.EnlargeLanczos(t.Context(), frame, 2))(t)
		planes := testcheck.Must(media.OpaqueStill(t.Context(), pic, 1))(t)
		testcheck.NoError(t, encoder.Add(i, planes, pic.Bounds().Dy(), pic.Bounds().Dx()))
	}
	return testcheck.Must(encoder.Finish())(t)
}

func deliveryScores(t *testing.T, truth [][]float32, data []byte) (float64, float64, float64) {
	t.Helper()
	frames := deliveryFrames(t, data, deliveryGrid)
	pixels := make([][]float32, len(frames))
	for i, pic := range frames {
		pixels[i] = testcheck.Must(media.OpaqueStill(t.Context(), pic, 1))(t)
	}
	read := upscaleScorer{ctx: t.Context(), ffmpeg: testcheck.Must(media.FFmpeg())(t), scratch: t.TempDir()}
	vmaf, psnr, err := read.score(deliveryGrid, truth, pixels)
	testcheck.NoError(t, err)
	// Subtract the reference motion before counting frame-to-frame variation.
	var variation float64
	for i := 1; i < len(pixels); i++ {
		for j, v := range pixels[i] {
			variation += math.Abs(float64(v-pixels[i-1][j]) - float64(truth[i][j]-truth[i-1][j]))
		}
	}
	return vmaf, psnr, variation / float64((len(pixels)-1)*len(pixels[0]))
}

func deliveryCases(t *testing.T, count int, run func(*testing.T, string)) {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	cal, found, err := latentvideo.ReadUpscaleReading(roots)
	testcheck.NoError(t, err)
	if !found || len(cal.Clips) != upscaleClips {
		t.Fatal("missing the 24-clip RTX calibration")
	}
	best := testcheck.Must(cal.Default())(t)
	t.Logf("RTX calibration %s best %s. Prior Wan preference 6/16 over Lanczos was inconclusive.", cal.Read, best)
	seen := map[string]bool{}
	for _, name := range cal.Clips {
		id, _, _ := strings.Cut(name, "-Scene-")
		seen[id] = true
	}
	if len(deliverySources) != 8 || count < 1 || count > len(deliverySources) {
		t.Fatalf("expected eight pinned clips, requested %d of %d", count, len(deliverySources))
	}
	for i, tc := range deliverySources {
		id, _, _ := strings.Cut(tc.name, "-Scene-")
		if seen[id] {
			t.Fatalf("duplicate or calibration source %s", id)
		}
		seen[id] = true
		path := roots.Dataset("VidGen", tc.name+clipFileExtension)
		pinShotFixtures(t, map[string]string{path: tc.digest})
		if i < count {
			t.Run(tc.name, func(t *testing.T) { run(t, path) })
		}
	}
}

// CPU control. Only the later paired trial can justify changing a default.
func TestStudioLanczosDelivery(t *testing.T) {
	deliveryCases(t, len(deliverySources), func(t *testing.T, path string) {
		truth, low := deliveryInputs(t, path)
		out := deliveryLanczos(t, low, deliveryGrid)
		v, p, d := deliveryScores(t, truth, out.Data)
		if !(v > 0 && p > 0 && d >= 0) || math.IsInf(p, 0) {
			t.Fatalf("invalid scores %g %g %g", v, p, d)
		}
		t.Logf("Lanczos 2× VMAF %.3f PSNR %.3f temporal error %.6f", v, p, d)
	})
}

// Restoration only. A quality or latency loss in any of the eight pairs
// rules out automatic substitution. Even a clean sweep still needs blind
// review and matched generation timings. All three previews use x264.
func TestStudioRestorationAtMatchedSize(t *testing.T) {
	type result struct {
		vmaf, psnr, temporal float64
		cost                 [2]time.Duration
	}
	names := []string{"Lanczos", "RTX", "VSR"}
	var eligible [3]int
	var cases int
	// The first pinned clip exercises six full previews, including all
	// the overlapping windows, repeat bytes, scoring and release checks.
	count := 1
	if *deliveryStudy {
		count = len(deliverySources)
	}
	deliveryCases(t, count, func(t *testing.T, path string) {
		truth, low := deliveryInputs(t, path)
		source := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, low))(t)
		var results [3]result
		var codec []string
		start := cases % len(names)
		cases++
		for k := range names {
			index := (start + k) % len(names)
			name := names[index]
			r := &results[index]
			var first []byte
			for pass := range r.cost {
				before := driver.ProcessCurrentBytes()
				driver.ResetStagePeakBytes()
				began := time.Now()
				var data []byte
				var encoding media.Encoding
				if index == 0 {
					out := deliveryLanczos(t, low, deliveryGrid)
					data, encoding = out.Data, out.Encoding
				} else {
					e := media.ClipEnhancement{Source: source, To: deliveryGrid.Frames}
					if index == 1 {
						e.Upscale, e.UpscaleLevel = 2, "clean-high"
					} else {
						e.VideoSR = 2
					}
					identity, render, err := mediacapability.FinishClip(t.Context(), e, deliveryGrid.FPS)
					testcheck.NoError(t, err)
					data, encoding, err = render(low)
					testcheck.NoError(t, err)
					if identity.Tool != encoding.Tool || identity.Finish == nil || !reflect.DeepEqual(identity.Finish, encoding.Finish) || encoding.Finish.Scale != 2 {
						t.Fatalf("%s preview changed encoder or finish: %+v", name, encoding)
					}
				}
				r.cost[pass] = time.Since(began)
				peak := driver.StagePeakBytes()
				if driver.ProcessCurrentBytes() != before {
					t.Fatalf("%s retained device allocations after pass %d", name, pass)
				}
				at := slices.Index(encoding.Args, "-c:v")
				end := slices.Index(encoding.Args, "-pix_fmt")
				if at < 0 || at+1 >= len(encoding.Args) || encoding.Args[at+1] != "libx264" || end < 0 {
					t.Fatalf("%s used unexpected encoder %v", name, encoding.Args)
				}
				// The input format, RGB conversion and MP4 container can
				// differ. Compare every codec option through the CRF value.
				crf := slices.Index(encoding.Args, "-crf")
				if crf <= at || crf+1 >= len(encoding.Args) {
					t.Fatalf("missing quality in %v", encoding.Args)
				}
				args := encoding.Args[at : crf+2]
				if codec == nil {
					codec = args
				}
				if !slices.Equal(codec, args) {
					t.Fatalf("unmatched codecs %v and %v", codec, args)
				}
				t.Logf("%s pass %d wall=%s tracked_peak_bytes=%d bytes=%d", name, pass+1, r.cost[pass], peak, len(data))
				if pass == 0 {
					first = data
				} else if !bytes.Equal(first, data) {
					t.Fatalf("%s changed on identical replay", name)
				}
			}
			r.vmaf, r.psnr, r.temporal = deliveryScores(t, truth, first)
			if !(r.vmaf > 0 && r.psnr > 0 && r.temporal >= 0) || math.IsInf(r.psnr, 0) {
				t.Fatalf("%s invalid result %+v", name, r)
			}
			t.Logf("%s VMAF=%.4f PSNR=%.4f temporal=%.7f", name, r.vmaf, r.psnr, r.temporal)
		}
		ref := results[0]
		for i, r := range results[1:] {
			if r.vmaf >= ref.vmaf && r.psnr >= ref.psnr && r.temporal <= ref.temporal && r.cost[0] <= ref.cost[0] && r.cost[1] <= ref.cost[1] {
				eligible[i+1]++
			}
		}
	})
	if cases != count {
		t.Fatalf("measured %d of %d requested clips", cases, count)
	}
	if *deliveryStudy {
		t.Logf("No loss on quality and time versus Lanczos: RTX %d/%d, VSR %d/%d. Timing covers preview from saved input, excluding creation of the low-resolution clip. Device peaks count driver-tracked allocations only.", eligible[1], cases, eligible[2], cases)
	}
}

// Use the served 24 fps takes, then deliver every arm through the same
// AVC encode. Low-resolution paths pay for generating the saved source,
// previewing the full interval, and muxing back its original AAC. Direct
// paths pay for their own generation and the same final encode. Timing
// excludes verification. No reference video exists for a new performance.
func TestStudioDeliveryAtMatchedSize(t *testing.T) {
	// Serial: each draw meters all device allocations in this process.
	live := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(live.RoleRoot(dataroot.RoleExperiments), "h3-video", "avatar-ines")
	line := filepath.Join(dir, "early.wav")
	if !*deliveryStudy {
		// Routine retests use a saved H3 take. Exercise both direct
		// and enlarged delivery without asking the card for six draws.
		first := filepath.Join(dir, "first", "clip.mp4")
		pinShotFixtures(t, map[string]string{first: "a635b63a0a076ed75463130e2c32522ad3bbca2de6e690a0bf37ac57c7a01a37", line: "d25a0fa29dfbc7c17a7780b4f2b360d27b7b333e9b4b9008f7dbd46162cc7e85"})
		source := testcheck.Must(os.ReadFile(first))(t)
		grid := testcheck.Must(media.MP4FrameGrid(source))(t)
		_, audio := readEdit(t, source, grid)
		for _, enlarge := range []bool{false, true} {
			picture := source
			if enlarge {
				grid.Width *= 2
				grid.Height *= 2
				picture = deliveryLanczos(t, source, grid).Data
			}
			checkDelivery(t, deliverStudioTake(t, picture, source), grid, audio, line)
		}
		t.Log("saved delivery control only. Use -studio-delivery-study -artifacts for the generation comparison")
		return
	}
	grid := media.MP4Shape{Width: 512, Height: 640, Frames: 56, FPS: inesFPS}
	arms := []studioArm{
		{"native", grid.Width, grid.Height, grid.Width, grid.Height},
		{"low", grid.Width / 2, grid.Height / 2, grid.Width / 2, grid.Height / 2},
		{"refined", grid.Width / 2, grid.Height / 2, grid.Width, grid.Height},
	}
	seeds := []int{31415, 27182}
	panel := make([][]deliveryReading, len(seeds))
	studioShots(t, arms, false, func(t *testing.T, arm string, ask studioDraw, soundtrack []byte) {
		var prior studioClip
		for i, seed := range seeds {
			preset := "draft"
			if arm == "refined" {
				preset = "final"
			}
			source := ask([]string{"cold", "warm"}[i], preset, seed, false)
			if source.run == prior.run || source.pixels == prior.pixels {
				t.Fatal("new seed replayed the previous shot")
			}
			prior = source
			methods := []string{arm}
			if arm == "low" {
				methods = []string{"Lanczos", "RTX"}
				if i%2 != 0 {
					slices.Reverse(methods)
				}
			}
			for _, method := range methods {
				driver.ResetStagePeakBytes()
				start := time.Now()
				picture := source.data
				switch method {
				case "Lanczos":
					picture = deliveryLanczos(t, source.data, grid).Data
				case "RTX":
					e := media.ClipEnhancement{Source: source.id, To: grid.Frames, Upscale: 2, UpscaleLevel: "clean-high"}
					_, render, err := mediacapability.FinishClip(t.Context(), e, grid.FPS)
					testcheck.NoError(t, err)
					picture, _, err = render(source.data)
					testcheck.NoError(t, err)
				}
				take := deliverStudioTake(t, picture, source.data)
				total := source.wall + time.Since(start)
				peak := max(source.peak, driver.StagePeakBytes())
				r := checkDelivery(t, take, grid, soundtrack, line)
				r.Method, r.Seed, r.Run = method, seed, source.run.String()
				r.Total, r.Generation, r.PeakBytes = total, source.wall, peak
				for _, other := range panel[i] {
					if other.Pixels == r.Pixels {
						t.Fatal("indistinguishable picture", method, other.Method, seed)
					}
				}
				panel[i] = append(panel[i], r)
				t.Logf("%s seed %d total %s generation %s tracked peak %d delivered bytes %d pixels %s", method, seed, total, source.wall, peak, len(take.data), r.Pixels)
			}
		}
	})
	if t.Failed() {
		return
	}
	// With go test -artifacts, give reviewers just the lettered files.
	// Keep the key outside that directory. Rank each seed separately, allowing
	// ties for identity, texture, colour, flicker and speech alignment.
	blind := filepath.Join(t.ArtifactDir(), "blind")
	testcheck.NoError(t, os.Mkdir(blind, 0700))
	key := make(map[string]deliveryReading)
	for i, set := range panel {
		if len(set) != 4 {
			t.Fatalf("seed %d has %d deliveries", seeds[i], len(set))
		}
		for j, k := range rand.Perm(len(set)) {
			name := fmt.Sprintf("take-%d-%c.mp4", i+1, 'A'+j)
			testcheck.NoError(t, os.WriteFile(filepath.Join(blind, name), set[k].data, 0600))
			key[name] = set[k]
		}
	}
	testcheck.NoError(t, jsonfile.Write(filepath.Join(t.ArtifactDir(), "key.json"), key, 0600))
}

type deliveryReading struct {
	Method, Run, File, Pixels       string
	Seed                            int
	Total, Generation               time.Duration
	PeakBytes                       uint64
	Detail, MeanChange, WorstChange float64
	CornerYUV                       [3]float64
	data                            []byte
}

type studioTake struct {
	source, path string
	data         []byte
}

func checkDelivery(t *testing.T, take studioTake, grid media.MP4Shape, soundtrack []byte, line string) deliveryReading {
	t.Helper()
	pixels, audio := readEdit(t, take.data, grid)
	if !bytes.Equal(audio, soundtrack) {
		t.Fatal("delivery changed the encoded recording")
	}
	// A remux can change the effective start even with identical packets.
	wave := func(file string) []float32 {
		return testcheck.Must(media.DecodeFloat32LE(chainDecode(t, file, "-vn", "-af", "aresample=async=1:first_pts=0", "-f", "f32le")))(t)
	}
	if !slices.Equal(wave(take.source), wave(take.path)) {
		t.Fatal("delivery shifted or trimmed decoded samples")
	}
	requireSourceAudio(t, wave, take.path, line)
	// Reuse the long-take measurement at delivery resolution. Upper
	// corners give a background diagnostic, not a measure of identity.
	frames := chainPlanes(t, take.path, pixels, grid.Width, grid.Height, grid.Frames)
	var detail, variation, peak float64
	var color [3]float64
	for i, frame := range frames {
		detail += frame.detail / float64(len(frames))
		for c, v := range frame.backdrop {
			color[c] += v / float64(len(frames))
		}
		if i > 0 {
			step := math.Abs(frame.backdrop[0] - frames[i-1].backdrop[0])
			variation += step / float64(len(frames)-1)
			peak = max(peak, step)
		}
	}
	if !(detail > 0) {
		t.Fatal("delivery lost all detail")
	}
	t.Logf("luma gradient RMS %.3f upper corner YUV %.3f mean and worst adjacent corner luma change %.3f %.3f", detail, color, variation, peak)
	return deliveryReading{File: artifact.SHA256Hex(take.data), Pixels: artifact.SHA256Hex(pixels), Detail: detail, CornerYUV: color, MeanChange: variation, WorstChange: peak, data: take.data}
}

func deliverStudioTake(t *testing.T, picture, original []byte) studioTake {
	t.Helper()
	dir := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "picture.mp4"), picture, 0600))
	source, path := filepath.Join(dir, "source.mp4"), filepath.Join(dir, "output.mp4")
	testcheck.NoError(t, os.WriteFile(source, original, 0600))
	// A seekable output preserves both MP4 edit lists, including AAC priming.
	_, err := processcontrol.Run(t.Context(), processcontrol.Command{
		Dir: dir, Path: testcheck.Must(media.FFmpeg())(t),
		Args: []string{"-v", "error", "-i", "picture.mp4", "-i", "source.mp4", "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
			"-c:v", "libx264", "-threads", "1", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "copy", "output.mp4"},
	})
	testcheck.NoError(t, err)
	return studioTake{source, path, testcheck.Must(os.ReadFile(path))(t)}
}

// TestStudioDeliveryReview replays the two matched sets. The review was
// recorded against lettered files before consulting the timing key. Ranks
// are per set, one best with ties, zero when the reviewer could not tell.
// Every reviewer has to observe every axis of a claimed replacement.
func TestStudioDeliveryReview(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "studio-delivery-4f3591ce0")
	key, review := filepath.Join(dir, "key.json"), filepath.Join(dir, "review.json")
	pinShotFixtures(t, map[string]string{key: "16600a51b3ad308a1d5f4fee31f4d6fafb54fd10967a3d6df9c5fdb435b8547a", review: "97a9318d1d2f216e749969f9418b4cdeab79a3e5ec1d57f4ddf69302c66fc866"})
	var readings map[string]deliveryReading
	testcheck.NoError(t, jsonfile.DecodeStrict(key, &readings))
	// In order: resemblance, texture, color, flicker, speech timing.
	var judges []map[string][5]int
	testcheck.NoError(t, jsonfile.DecodeStrict(review, &judges))
	if len(readings) != 8 || len(judges) != 2 {
		t.Fatal("need two full reviews of eight deliveries")
	}
	type pair [2]string
	byMethod := make(map[string]pair)
	methods := []string{"native", "refined", "Lanczos", "RTX"}
	for i, seed := range []int{31415, 27182} {
		for j := range methods {
			name := fmt.Sprintf("take-%d-%c.mp4", i+1, 'A'+j)
			r := readings[name]
			names := byMethod[r.Method]
			if !slices.Contains(methods, r.Method) || names[i] != "" || r.Seed != seed || r.Generation <= 0 || r.Total <= r.Generation || r.PeakBytes == 0 || r.Detail <= 0 {
				t.Fatal("invalid or duplicate delivery", name, r.Method)
			}
			testcheck.Must(artifact.ParseID(r.Run))(t)
			pinShotFixtures(t, map[string]string{filepath.Join(dir, "blind", name): r.File})
			for _, judge := range judges {
				ranks, ok := judge[name]
				if !ok || len(judge) != len(readings) || slices.Min(ranks[:]) < 0 || slices.Max(ranks[:]) > len(methods) {
					t.Fatal("invalid review", name)
				}
			}
			names[i] = name
			byMethod[r.Method] = names
		}
		a, b := readings[byMethod["Lanczos"][i]], readings[byMethod["RTX"][i]]
		if a.Run != b.Run || a.Generation != b.Generation || a.Pixels == b.Pixels {
			t.Fatal("finishers did not share a source or replayed one finish")
		}
	}
	improves := func(base, alternative string) bool {
		for i, name := range byMethod[base] {
			other := byMethod[alternative][i]
			a, b := readings[name], readings[other]
			if b.Total >= a.Total || b.PeakBytes > a.PeakBytes {
				return false
			}
			for _, judge := range judges {
				for axis, rank := range judge[name] {
					otherRank := judge[other][axis]
					if rank == 0 || otherRank == 0 || otherRank > rank {
						return false
					}
				}
			}
		}
		return true
	}
	for _, base := range methods {
		for _, other := range methods {
			if other != base && improves(base, other) {
				t.Fatalf("reassess %s over %s", other, base)
			}
		}
	}
	// Positive control: if visual ranks tied, the smaller, faster
	// Lanczos draws would win both pairs. One unknown vetoes that win.
	for _, judge := range judges {
		for i, name := range byMethod["Lanczos"] {
			judge[name] = judge[byMethod["native"][i]]
		}
	}
	if !improves("native", "Lanczos") || improves("Lanczos", "native") {
		t.Fatal("missed the speed and memory difference at equal quality")
	}
	last := byMethod["Lanczos"][1]
	ranks := judges[1][last]
	ranks[4] = 0
	judges[1][last] = ranks
	if improves("native", "Lanczos") {
		t.Fatal("a missing speech judgment allowed substitution")
	}
}
