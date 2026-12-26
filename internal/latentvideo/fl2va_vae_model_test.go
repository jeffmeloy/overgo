//go:build modeltest

package latentvideo

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/graphruntime"
	"overgo/internal/media"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func fl2vaTestDecoder(t *testing.T) FL2VAOutput {
	roots := testcheck.Must(dataroot.Resolve())(t)
	o := FL2VAOutput{profile: FL2VA(false, false, false),
		videoCheck: new(safetensors.FileCheck),
		videoPath:  FL2VAVideoPath(roots.References("minimax-h3", "74f340a66930dc5c")),
		videoID:    testcheck.Must(artifact.ParseID("file:sha256:7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"))(t)}
	return o
}

func TestSharedVAETilingAndFlashAttention(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	o := fl2vaTestDecoder(t)
	plain := o
	plain.profile.FlashAttention, plain.profile.TiledVAE = false, false
	if !t.Run("inputs", func(t *testing.T) {
		// 864x480 at either 56 or 124 frames has 11,345 tokens per untiled
		// window. Each 1,089,120-byte rotation table costs a full 2 MiB page.
		// Check the full charge before touching a device.
		source := testcheck.Must(safetensors.OpenFile(o.videoPath))(t)
		defer func() { testcheck.NoError(t, source.Close()) }()
		if !testcheck.Must(o.videoCheck.Matches(source, o.videoID.Digest()))(t) {
			t.Fatal("unexpected video decoder")
		}
		const inputs = 4862187008 + 3*(2<<20) // aligned weights, two tables and latent upload
		p := testcheck.Must(plain.profile.decoderGraph(54, 30))(t)
		if got := testcheck.Must(p.pendingBytes(source))(t); got != inputs {
			t.Fatalf("untiled admission %d, want %d input bytes", got, inputs)
		}
	}) {
		return
	}

	// MiniMaxH3VideoVAERunner at 532d2c15, CPU, converted to signed TCHW.
	clip := FL2VAClip{Video: SourceVideo{Channels: 3, Width: 64, Height: 64, Frames: 5}, VideoLatent: make([]float32, 24*2*4*4), Format: webmClip}
	for i := range clip.VideoLatent {
		clip.VideoLatent[i] = float32(2*((405*i+17)%1024)-1023) / 1024
	}
	data := testcheck.Must(os.ReadFile(filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "h3-video", "vae-golden", "reference", "expected.f32")))(t)
	if artifact.SHA256Hex(data) != "b653fe0c30af503999274d70b7095fb2061cbab3b00f449e6ac2a1ba85b61401" {
		t.Fatal("unexpected CPU reference")
	}
	want := testcheck.Must(media.DecodeFloat32LE(data))(t)
	t.Run("decode", func(t *testing.T) {
		// Keep the CPU oracle's one RGB code per frame RMS for each pair.
		// The untiled control uses F32 attention with the same FP16 weights.
		const budget = 5 << 30 // smallest whole GiB covering these decoder weights
		base, basePeak := decodeFL2VAControl(t, plain, clip, budget)
		flash, flashPeak := decodeFL2VAControl(t, o, clip, budget)
		if flashPeak >= basePeak {
			t.Fatal("flash did not eliminate the F32 attention score buffer")
		}
		low, high := media.SignedUnitBounds32()
		level := float64(high-low) / math.MaxUint8
		check := func(i int, pair string, a, b []float32) {
			var sum float64
			for j, v := range a {
				delta := float64(v - b[j])
				sum += delta * delta
			}
			rms := math.Sqrt(sum / float64(len(a)))
			t.Logf("%s frame %d RMS %.6g", pair, i, rms)
			if !(rms <= level) {
				t.Errorf("%s frame %d RMS %g exceeds one 8-bit level", pair, i, rms)
			}
		}
		video := testcheck.Must(fl2vaTracks{clip: clip}.muxClip(t.Context(), o.profile.FPS, func(sink VideoFrameSink) error {
			for i, frame := range flash {
				cpu := want[i*len(frame) : (i+1)*len(frame)]
				check(i, "F32/CPU", base[i], cpu)
				check(i, "flash/CPU", frame, cpu)
				check(i, "flash/F32", frame, base[i])
				if err := sink(i, frame, 64, 64); err != nil {
					return err
				}
			}
			return nil
		}))(t)
		if video.Frames != 5 || video.Height != 64 || video.Width != 64 {
			t.Fatal("wrong decoded geometry")
		}
		checkMux(t, video, webmClip, nil)
		checkFL2VASeams(t, o, flashPeak)
	})
}

func decodeFL2VAControl(t *testing.T, o FL2VAOutput, clip FL2VAClip, budget uint64) ([][]float32, uint64) {
	t.Helper()
	testcheck.NoError(t, clip.Validate())
	var frames [][]float32
	v := clip.Video
	start := driver.ProcessCurrentBytes()
	driver.ResetStagePeakBytes()
	testcheck.NoError(t, o.decodeVideo(t.Context(), clip, budget, func(i int, frame []float32, h, w int) error {
		if i != len(frames) || h != v.Height || w != v.Width || len(frame) != 3*h*w {
			t.Fatalf("invalid frame %d, %dx%d", i, w, h)
		}
		frames = append(frames, append([]float32(nil), frame...))
		return nil
	}))
	peak := driver.StagePeakBytes() - start
	if driver.ProcessCurrentBytes() != start {
		t.Fatal("decoder retained device allocations after close")
	}
	t.Logf("%dx%dx%d tiled=%t flash=%t peak=%d budget=%d", v.Width, v.Height, len(frames), o.profile.TiledVAE, o.profile.FlashAttention, peak, budget)
	if len(frames) != v.Frames || peak == 0 || peak > budget {
		t.Fatalf("got %d of %d frames, peak %d, budget %d", len(frames), v.Frames, peak, budget)
	}
	return frames, peak
}

func checkFL2VASeams(t *testing.T, o FL2VAOutput, budget uint64) {
	// Two-cell spatial and five-token temporal periods make every crop
	// identical to one untiled 64x64 window. Its decoded edges differ:
	// each tile has its own centered RoPE and each window its own time.
	clip := func(side, chunks int) FL2VAClip {
		tokens := 5*chunks + 2
		z := make([]float32, 24*tokens*side*side)
		for i := range z {
			plane := i / (side * side)
			channel, token := plane/tokens, plane%tokens
			y, x := i/side%side, i%side
			j := ((channel*5+token%5)*2+y%2)*2 + x%2
			z[i] = float32(2*((405*j+17)%1024)-1023) / 1024
		}
		return FL2VAClip{Video: SourceVideo{Channels: 3, Width: side * 16, Height: side * 16, Frames: chunks*17 + 5}, VideoLatent: z}
	}
	o.profile.TiledVAE = false
	window, _ := decodeFL2VAControl(t, o, clip(4, 1), budget)
	o.profile.TiledVAE = true
	frames, _ := decodeFL2VAControl(t, o, clip(6, 3), budget)
	// Independent double-precision reconstruction of the four 64x64
	// views and both five-frame crossfades (minimax_h3_vae.hpp, 532d2c15).
	fade := func(i int) float64 {
		u := float64(min(max(i-32, 0), 32)) / 32
		return 10*u*u*u - 15*u*u*u*u + 6*u*u*u*u*u
	}
	var worst float64
	for f, frame := range frames {
		chunk := min(f/17, 2)
		k := f - 17*chunk
		for j, v := range frame {
			c, y, x := j/(96*96), j/96%96, j%96
			sample := func(x, y int) float64 {
				at := (c*64+y)*64 + x
				cur := float64(window[k][at])
				if chunk > 0 && k < 5 {
					return (float64(5-k)*float64(window[k+17][at]) + float64(k)*cur) / 5
				}
				return cur
			}
			row := func(y int) float64 {
				return (1-fade(x))*sample(min(x, 63), y) + fade(x)*sample(max(0, x-32), y)
			}
			want := (1-fade(y))*row(min(y, 63)) + fade(y)*row(max(0, y-32))
			worst = max(worst, math.Abs(float64(v)-want))
		}
	}
	// Each overlap uses two quintics, four weighted adds, a temporal
	// mix and a signed-unit conversion. Allow 64 F32 epsilons throughout.
	t.Logf("max absolute seam error %g", worst)
	if !(worst <= 64*roundoff.F32Epsilon) {
		t.Fatal("FL2VA seam exceeds the F32 blending bound")
	}
}

func TestFL2VAWarmDecoder(t *testing.T) {
	ctx := t.Context()
	o := fl2vaTestDecoder(t)
	clip := FL2VAClip{Video: SourceVideo{Channels: 3, Width: 64, Height: 64, Frames: 5}, VideoLatent: make([]float32, 24*2*4*4), Format: webmClip}
	cold, _ := decodeFL2VAControl(t, o, clip, 5<<30)
	o.weights = new(FL2VAWeights)
	o.weights.transformer.session = testcheck.Must(graphruntime.NewResidentSession(0))(t)
	defer func() { testcheck.NoError(t, o.weights.Close()) }()
	base := driver.ProcessCurrentBytes()
	for i, latent := range []float32{1, 0} {
		clip.VideoLatent[0] = latent
		var frames int

		testcheck.NoError(t, o.decodeVideo(ctx, clip, 0, func(index int, data []float32, h, w int) error {
			if i == 0 && index == 0 && slices.Equal(data, cold[0]) || i == 1 && !slices.Equal(data, cold[index]) {
				t.Fatal("decoder did not use current latent", i, index)
			}
			frames++
			return nil
		}))
		if frames != len(cold) || driver.ProcessCurrentBytes() <= base {
			t.Fatal("missing frames or released the verified decoder between draws")
		}
	}
	stop := errors.New("stop after first frame")
	if err := o.decodeVideo(ctx, clip, 0, func(int, []float32, int, int) error { return stop }); !errors.Is(err, stop) || driver.ProcessCurrentBytes() != base {
		t.Fatal("failed draw left decoder allocations", err)
	}
}
