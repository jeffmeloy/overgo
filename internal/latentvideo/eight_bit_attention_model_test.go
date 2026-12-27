//go:build modeltest

package latentvideo

import (
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"overgo/internal/cuda/driver"
	"overgo/internal/testcheck"
	"overgo/internal/workflowclock"
	"overgo/internal/workflowclock/record"
)

var wanFrameDir = flag.String("wan-frames", "", "save pre-encode frames from separate launch profiles only")

// wanProfileSink saves signed-unit RGB before the served encoder. The unprofiled clock never copies frames.
func wanProfileSink(sink VideoFrameSink, workflow, recorded, preset string, seed int64) VideoFrameSink {
	if *wanFrameDir == "" {
		return sink
	}
	dir := filepath.Join(*wanFrameDir, workflow, record.WanPreset(preset), fmt.Sprintf("%s-%d", recorded, seed))
	return func(index int, frame []float32, height, width int) error {
		if os.Getenv(workflowclock.LaunchProfileEnv) != "1" || os.Getenv(workflowclock.RecordEnv) == "" || len(frame) != 3*width*height {
			return errors.New("Wan frame capture requires a recorded launch profile and an RGB frame")
		}
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		out, err := os.OpenFile(filepath.Join(dir, fmt.Sprintf("%03d-%dx%d.rgb", index, width, height)), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
		if err != nil {
			return err
		}
		_, err = out.Write(eightBitPixels(frame))
		if err := errors.Join(err, out.Close()); err != nil {
			return err
		}
		return sink(index, frame, height, width)
	}
}

// The 8-bit attention's frame bound (eight-bit-attention/wan-speed), declared before its first run: a clip drawn with
// 8-bit attention reads, over its frames as 8-bit pixels, a mean peak signal-to-noise ratio of at least 22 dB against
// the clip its request draws at full precision, a difference of detail and not of what is drawn, where an attention
// that computed wrongly draws noise far below it. A clip that equals the full-precision one is refused too: its
// attention was not the 8-bit kernel's.
const wanEightBitFramePSNR = 22.0

// eightBitPreset is the speed preset that asks 8-bit attention (profiles.json).
const eightBitPreset = "eight-bit-attention"

// TestWanEightBitAttentionKeepsItsClipsWithinTheirBound holds 8-bit attention, the eight-bit-attention speed preset, on
// Wan's 50-step path at the size a person draws (832 x 480, 81 frames): Wan2.1-T2V-1.3B loaded at full precision and
// again by the preset, which compiles every block's attention to the 8-bit kernel, draws the same request, and the
// 8-bit clip meets the frame bound against its full-precision one. One request holds it: a second prompt and seed run
// the same blocks, kernels and shapes on other values. The clip's wall, its denoising and decoding, is logged beside
// the full-precision one's.
func TestWanEightBitAttentionKeepsItsClipsWithinTheirBound(t *testing.T) {
	// The frozen 81-frame input has tensor conditioning and noise seed 31.
	// Keep this prompt and seed 1, and hold the text files through both loads
	// so naming the same UMT5 checkpoint again does not rehash its bytes.
	fixture := stageFrozenWan(t, true).fixture(t, false)
	release := testcheck.Must(ownModelDirectories(nil, fixture.directory))(t)
	defer func() { testcheck.NoError(t, release()) }()
	const prompt = "a red fox trotting through fresh snow at dawn, its breath steaming in the cold air"
	var baseline WanRequest
	var full [][]uint8
	var fullWall time.Duration
	draw := func(preset string) {
		t.Helper()
		loaded := time.Now()
		runtime := testcheck.Must(LoadWanRuntime(t.Context(), fixture.store, fixture.directory, fixture.program,
			WanRequest{Prompt: prompt, Preset: preset}))(t)
		defer func() { testcheck.NoError(t, runtime.Close()) }()
		loadWall := time.Since(loaded)
		if runtime.generator.eightBitAttention != (preset == eightBitPreset) {
			t.Fatalf("Wan loaded for preset %q computes its attention in 8 bits: %t", preset, runtime.generator.eightBitAttention)
		}
		request := testcheck.Must(runtime.resolve(t.Context(), WanRequest{Prompt: prompt, Seed: 1, Preset: preset}))(t)
		testcheck.NoError(t, runtime.admitsAttention(request))
		if preset == "" {
			baseline = request
			baseline.EightBitAttention = true
		} else if !reflect.DeepEqual(request, baseline) {
			t.Fatal("the attention preset changed the resolved inputs")
		}
		if request.Width != 832 || request.Height != 480 || request.Frames != 81 || request.Steps != 50 {
			t.Fatalf("the attention comparison needs 81 frames at 832x480 and 50 steps, got %d at %dx%d and %d steps", request.Frames, request.Width, request.Height, request.Steps)
		}
		var checkWall time.Duration
		var ratios []float64
		changed := false
		frames := 0
		started := time.Now()
		testcheck.NoError(t, runtime.draw(t.Context(), request, func(frame int, pixels []float32, height, width int) error {
			checking := time.Now()
			if frame != frames || frame >= request.Frames || width != request.Width || height != request.Height || len(pixels) != 3*width*height {
				return fmt.Errorf("preset %q frame %d at %dx%d with %d values, expected frame %d of %d at %dx%d", preset, frame, width, height, len(pixels), frames, request.Frames, request.Width, request.Height)
			}
			frames++
			shown := eightBitPixels(pixels)
			if preset == "" {
				full = append(full, shown)
			} else {
				ratio, differs := pixelPSNR(full[frame], shown)
				ratios, changed = append(ratios, ratio), changed || differs
			}
			checkWall += time.Since(checking)
			return nil
		}))
		wall := time.Since(started)
		// The process high water mark spans both runs. Keep the two
		// sessions' own peaks so each precision is measured separately.
		denoiser := testcheck.Must(runtime.generator.denoiser.MemoryStats())(t)
		decoder := testcheck.Must(runtime.generator.decoder.MemoryStats())(t)
		if denoiser.PeakBytes == 0 || decoder.PeakBytes == 0 {
			t.Fatalf("preset %q has no device allocation for denoising or decoding: %d, %d", preset, denoiser.PeakBytes, decoder.PeakBytes)
		}
		t.Logf("preset=%q load=%s draw=%s frame_checks_in_draw=%s denoiser_peak_bytes=%d decoder_peak_bytes=%d process_peak_bytes=%d", preset, loadWall, wall, checkWall, denoiser.PeakBytes, decoder.PeakBytes, driver.ProcessPeakBytes())
		if frames != request.Frames {
			t.Fatalf("preset %q returned %d frames, want %d", preset, frames, request.Frames)
		}
		if preset == "" {
			fullWall = wall
			return
		}
		mean, least := 0.0, math.Inf(1)
		for _, ratio := range ratios {
			mean += ratio / float64(len(ratios))
			least = min(least, ratio)
		}
		t.Logf("%q: %d frames, mean PSNR %.2f dB, least %.2f dB; drawn in %.1f s at full precision, %.1f s with 8-bit attention, %.2fx",
			prompt, len(ratios), mean, least, fullWall.Seconds(), wall.Seconds(), fullWall.Seconds()/wall.Seconds())
		switch {
		case !changed:
			t.Errorf("%q: the 8-bit clip equals its full-precision clip, so its attention was not the 8-bit kernel's", prompt)
		case math.IsNaN(mean) || math.IsInf(mean, 0):
			t.Errorf("%q: non-finite mean PSNR %v", prompt, mean)
		case mean < wanEightBitFramePSNR:
			t.Errorf("%q: the 8-bit clip reads a mean PSNR of %.2f dB against its full-precision clip, below the bound of %.0f dB",
				prompt, mean, wanEightBitFramePSNR)
		}
	}
	draw("")
	draw(eightBitPreset)
}

// eightBitPixels is a frame of signed unit values as the 8-bit pixels a clip shows.
func eightBitPixels(frame []float32) []uint8 {
	shown := make([]uint8, len(frame))
	for index, value := range frame {
		shown[index] = uint8(math.Round((max(-1, min(1, float64(value))) + 1) * 127.5))
	}
	return shown
}

// pixelPSNR is the peak signal-to-noise ratio of a frame's 8-bit pixels against a reference's, and whether any differ;
// identical frames read 99 dB.
func pixelPSNR(reference, frame []uint8) (float64, bool) {
	squared := 0.0
	for index := range reference {
		difference := float64(reference[index]) - float64(frame[index])
		squared += difference * difference
	}
	if squared == 0 {
		return 99, false
	}
	return 10 * math.Log10(255*255/(squared/float64(len(reference)))), true
}
