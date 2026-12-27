//go:build modeltest

package main

import (
	"bytes"
	"flag"
	"fmt"
	"image"
	"image/draw"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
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

func deliveryLanczos(t *testing.T, data []byte) latentvideo.EncodedVideo {
	t.Helper()
	small := deliveryGrid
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
		out := deliveryLanczos(t, low)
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
					out := deliveryLanczos(t, low)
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
