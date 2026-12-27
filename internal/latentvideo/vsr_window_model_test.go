//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/roundoff"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestKandinskyVideoSRReference(t *testing.T) {
	t.Run("pixels", compareVSRPixels)
	t.Run("saved", compareVSRExport)
}

func compareVSRPixels(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	root := roots.ResolveModelPath("Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF")
	ctx := t.Context()
	var codec VSRCodec
	var up VSRUpscaler
	type renderer interface {
		window(context.Context, string, media.MP4Shape, float64, []byte, *VSRUpscaler, *VSRDenoiser, VideoFrameSink) error
	}
	run, ok := any(&codec).(renderer)
	if !ok {
		t.Fatal("missing video SR window renderer")
	}
	var dit *VSRDenoiser
	for _, tc := range []struct {
		scale        float64
		side, output int
		digest       string
	}{
		{2, 256, 512, "03500366a08b7e7da405d2d448fa2447e48dfaf09599ae2aef7204249854ed1e"},
		{2.25, 256, 576, "20cdd03649caf7717dcd32a124552ed9b5a4d63a690afcc9a6456bdb23a5f81a"},
		{4, 128, 512, "9bc0b735d414ce5a1c511f154c6efbee82be5a31f25c40b637e9af5ee92cb4dc"},
	} {
		file := filepath.Join(roots.References("kandinsky-vsr", "7bbb6024f9a06b34d40103fc11df562a96e2c03f"), fmt.Sprintf("x%g.safetensors", tc.scale))
		src := testcheck.Must(safetensors.OpenFile(dataroot.ReadPath(file)))(t)
		sums := testcheck.Must(src.ShardDigests())(t)
		if len(sums) != 1 || hex.EncodeToString(sums[0].Digest[:]) != tc.digest {
			t.Fatal("changed upstream video SR fixture")
		}
		rgb := make([]byte, src.Tensors["source"].Size())
		testcheck.NoError(t, src.Tensors["source"].ReadPayload(rgb, 0))
		want := testcheck.Must(safetensors.ReadF32(src.Tensors["result_0"]))(t)
		testcheck.NoError(t, src.Close())
		shape := media.MP4Shape{Width: tc.side, Height: tc.side, Frames: 5, FPS: 24}
		if dit == nil {
			dit = testcheck.Must(NewVSRDenoiser(ctx, root, shape, tc.scale))(t)
			defer func() {
				testcheck.NoError(t, errors.Join(codec.Close(), up.Close(), dit.Close()))
			}()
		}
		count := 0
		testcheck.NoError(t, run.window(ctx, root, shape, tc.scale, rgb, &up, dit, func(index int, got []float32, h, w int) error {
			if index != count || h != tc.output || w != tc.output || len(got) != h*w*media.RGBChannels {
				return fmt.Errorf("unexpected frame %d at %dx%d", index, w, h)
			}
			var abs, sq, peak float64
			for i, x := range got {
				diff := math.Abs(float64(x - want[len(got)*index+i]))
				abs += diff
				sq += diff * diff
				peak = max(peak, diff)
			}
			mae, rms := abs/float64(len(got)), math.Sqrt(sq/float64(len(got)))
			t.Logf("%gx frame %d: MAE %.4f RMS %.4f peak %.4f / 255", tc.scale, index, mae*math.MaxUint8, rms*math.MaxUint8, peak*math.MaxUint8)
			// Require one BF16 unit roundoff in mean and one spacing in RMS.
			// At isolated edges allow one rounding per transformer block per
			// evaluation. This is a regression budget, not a forward error proof.
			const blocks = 32 // num_visual_blocks in transformer/config.json
			if !(mae <= roundoff.BF16 && rms <= roundoff.BF16Epsilon && peak <= vsrEvaluations*blocks*roundoff.BF16) {
				return fmt.Errorf("frame %d exceeds video SR regression limits", index)
			}
			count++
			return nil
		}))
		if count != shape.Frames {
			t.Fatalf("got %d frames", count)
		}
		for _, stage := range []*vsrGraph{codec.encoder.graph, up.graph, codec.decoder.graph} {
			if stage == nil || stage.session != dit.graph.session {
				t.Fatalf("%g× allocated a separate video SR workspace", tc.scale)
			}
		}
	}
}

func compareVSRExport(t *testing.T) {
	type preparer interface {
		PrepareStoredClip(context.Context, media.ClipEnhancement, int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error)
	}
	prepare, ok := any(ClipFinish{}).(preparer)
	if !ok {
		t.Fatal("no saved video SR")
	}
	var ask media.ClipEnhancement
	testcheck.NoError(t, json.Unmarshal([]byte(`{"video_sr":4,"cuts":"6"}`), &ask))
	if _, _, err := prepare.PrepareStoredClip(t.Context(), ask, 25); err == nil {
		t.Fatal("accepted the wrong clock")
	}
	dir := t.TempDir()
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	run := func(args ...string) []byte {
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: ffmpeg, Dir: dir, Args: append([]string{"-v", "error"}, args...)}))(t)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "cue.srt"), []byte("1\n00:00:00,100 --> 00:00:00,300\nCut\n\n"), 0600))
	// First six frames require two overlapping windows and a padded
	// tail. The final three start a new shot and need their own padding.
	run("-f", "lavfi", "-i", "color=black:s=128x128:r=24:d=0.375,drawbox=color=white:t=fill:enable='gte(n,6)'", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.375", "-i", "cue.srt", "-c:v", "libx264", "-c:a", "aac", "-c:s", "mov_text", "in.mp4")
	identity, render, err := prepare.PrepareStoredClip(t.Context(), ask, 24)
	testcheck.NoError(t, err)
	before := driver.ProcessCurrentBytes()
	driver.ResetStagePeakBytes()
	data, encoding, err := render(testcheck.Must(os.ReadFile(filepath.Join(dir, "in.mp4")))(t))
	testcheck.NoError(t, err)
	peak, after := driver.StagePeakBytes(), driver.ProcessCurrentBytes()
	if budget := ask.DeviceBytes(nil); after != before || peak <= before || peak-before > budget {
		t.Fatalf("saved video SR memory before %d peak %d after %d, budget %d", before, peak, after, budget)
	}
	shape := testcheck.Must(media.MP4FrameGrid(data))(t)
	if shape.Width != 512 || shape.Height != 512 || shape.Frames != 9 || shape.FPS != 24 || encoding.Finish == nil || encoding.Finish.Scale != 4 || len(encoding.Finish.Runtime) != 1 || encoding.Tool != identity.Tool {
		t.Fatalf("wrong saved clip or receipt %+v %+v", shape, encoding)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "out.mp4"), data, 0600))
	for _, format := range []string{"s16le", "srt"} {
		before := run("-i", "in.mp4", "-f", format, "pipe:1")
		after := run("-i", "out.mp4", "-f", format, "pipe:1")
		if len(before) == 0 || !bytes.Equal(before, after) {
			t.Errorf("changed %s track", format)
		}
	}
	luma := run("-i", "out.mp4", "-vf", "scale=1:1", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1")
	if len(luma) != 9 {
		t.Fatalf("unexpected frames %v", luma)
	}
	for i, v := range luma {
		if (v > math.MaxUint8/2) != (i >= 6) {
			t.Fatalf("shifted cut in %v", luma)
		}
	}
}
