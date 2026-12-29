package latentvideo

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/vitencoder"
)

func storedClipFixture(t *testing.T) (string, func(...string) []byte, []byte) {
	t.Helper()
	dir := t.TempDir()
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	run := func(args ...string) []byte {
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: ffmpeg, Dir: dir, Args: append([]string{"-v", "error"}, args...)}))(t)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "words.srt"), []byte("1\n00:00:00,050 --> 00:00:00,200\nSample\n\n"), 0600))
	run("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=0.25", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25", "-i", "words.srt", "-c:v", "libx264", "-c:a", "aac", "-c:s", "mov_text", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "in.mp4")
	data := testcheck.Must(os.ReadFile(filepath.Join(dir, "in.mp4")))(t)
	return dir, run, data
}

func checkStoredTracks(t *testing.T, dir string, run func(...string) []byte, data []byte) {
	t.Helper()
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "out.mp4"), data, 0600))
	for _, format := range []string{"s16le", "srt"} {
		before := run("-i", "in.mp4", "-f", format, "pipe:1")
		after := run("-i", "out.mp4", "-f", format, "pipe:1")
		if len(before) == 0 || !bytes.Equal(before, after) {
			t.Errorf("changed %s: %d bytes to %d", format, len(before), len(after))
		}
	}
}

func checkBT709Tags(t *testing.T, path string) {
	t.Helper()
	tags := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: "ffprobe", Args: []string{"-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries", "-of", "csv=p=0", path}}))(t)
	if string(bytes.TrimSpace(tags)) != "yuv420p,tv,bt709,bt709,bt709" {
		t.Fatalf("expected limited-range YUV420P with BT.709 matrix, transfer and primaries, got %s", tags)
	}
}

func TestStoredClipStereoFramesAndSize(t *testing.T) {
	recordedRuntimes(t, media.ClipRuntimes{})
	dir, run, data := storedClipFixture(t)
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	shape := testcheck.Must(media.MP4FrameGrid(data))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "source.mp4"), data, 0600))
	// Each frame is flat on its own. Only a scan of all six produces
	// the correct shift for frames two and three of the preview.
	var reads int
	effect := &storedStereo{request: media.ClipEnhancement{Stereo: "sbs", Disparity: 10}, load: func(context.Context) (vitencoder.ClipDepth, func() error, error) {
		reads = 0
		return func(unit []float32, h, w int) ([]float32, error) {
			plane := make([]float32, w*h)
			for i := range plane {
				plane[i] = float32(reads)
			}
			reads++
			return plane, nil
		}, func() error { return nil }, nil
	}}
	full := testcheck.Must((ClipFinish{}).renderStored(t.Context(), data, 0, 0, effect))(t)
	if full.Width != 640 || full.Height != 180 || full.FPS != 24 || full.Frames != 6 || full.SourceClip != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, data))(t) || reads != 6 {
		t.Fatalf("full %dx%d, %d frames, %d reads", full.Width, full.Height, full.Frames, reads)
	}
	checkStoredTracks(t, dir, run, full.Data)
	for _, layout := range []string{"sbs", "half-sbs", "red-cyan"} {
		effect.request.Stereo = layout
		preview := testcheck.Must((ClipFinish{}).renderStored(t.Context(), data, 2, 4, effect))(t)
		width := 320
		if layout == "sbs" {
			width *= 2
		}
		if preview.Width != width || preview.Height != 180 || preview.Frames != 2 || preview.FPS != 24 || reads != 6 {
			t.Fatalf("%s preview %dx%d, %d frames, %d reads", layout, preview.Width, preview.Height, preview.Frames, reads)
		}
	}
	effect.request.Stereo = "sbs"
	var frames [][]float32
	sink := func(i int, pixels []float32, h, w int) error {
		frames = append(frames, slices.Clone(pixels))
		return nil
	}
	testcheck.NoError(t, effect.stream(t.Context(), ffmpeg, storedSource{dir: dir, shape: shape}, 0, 6, sink))
	testcheck.NoError(t, effect.stream(t.Context(), ffmpeg, storedSource{dir: dir, shape: shape}, 2, 4, sink))
	for i := range 2 {
		frame := frames[6+i]
		if !slices.Equal(frame, frames[i+2]) {
			t.Fatal("preview differs from full take")
		}
		shift := 4 + i*2
		if !slices.Equal(frame[shift:320], frame[320:640-shift]) || slices.Equal(frame[:320], frame[320:640]) {
			t.Fatal("incorrect eye displacement")
		}
	}
	for _, e := range []media.ClipEnhancement{{Stereo: "sbs", VideoSR: 2}, {Stereo: "half-sbs", Convergence: 1.1}, {Stereo: "other"}, {Disparity: 8}} {
		if _, _, err := (ClipFinish{}).PrepareStoredClip(t.Context(), e, 24); err == nil {
			t.Errorf("accepted %+v", e)
		}
	}
}

// Saved BookStudio v14 takes declare BT.709 primaries and matrix with
// the sRGB transfer. Identical encoded levels must yield different light.
func TestStoredClipSRGBTransfer(t *testing.T) {
	recordedRuntimes(t, media.ClipRuntimes{})
	levels := srgbTo709()
	// Reference levels include the two adjacent codes at each transfer knee.
	for code, want := range map[byte]byte{0: 0, 8: 3, 10: 3, 11: 4, 16: 6, 32: 17, 36: 20, 37: 21, 64: 48, 128: 115, 192: 185, 255: 255} {
		if levels[code] != want {
			t.Errorf("sRGB %d converted to %d, want %d", code, levels[code], want)
		}
	}
	dir, run, _ := storedClipFixture(t)
	for _, trc := range []string{"bt709", "iec61966-2-1", "smpte2084"} {
		run("-f", "lavfi", "-i", "color=gray:s=160x96:r=24:d=0.1,setparams=colorspace=bt709:color_primaries=bt709:color_trc="+trc, "-c:v", "libx264", trc+".mp4")
		data := testcheck.Must(os.ReadFile(filepath.Join(dir, trc+".mp4")))(t)
		var samples []float32
		effect := &storedStereo{request: media.ClipEnhancement{Stereo: "sbs"}, load: func(context.Context) (vitencoder.ClipDepth, func() error, error) {
			return func(unit []float32, h, w int) ([]float32, error) {
				samples = append(samples, unit[0]*255)
				return make([]float32, h*w), nil
			}, func() error { return nil }, nil
		}}
		result, err := (ClipFinish{}).renderStored(t.Context(), data, 0, 0, effect)
		if trc == "smpte2084" {
			if err == nil || len(samples) > 0 {
				t.Fatal("HDR reached depth estimation")
			}
			continue
		}
		testcheck.NoError(t, err)
		// IEC 61966-2-1 level 128 is linear 0.21586 and BT.709 level 115.
		// Allow two levels for limited-range YUV conversion and AVC coding.
		want := float32(128)
		if trc == "iec61966-2-1" {
			want = 115
		}
		if len(samples) != 3 || samples[0] < want-2 || samples[0] > want+2 {
			t.Fatalf("%s depth input %v, want %g", trc, samples, want)
		}
		name := trc + "-pair.mp4"
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, name), result.Data, 0600))
		checkBT709Tags(t, filepath.Join(dir, name))
		rgb := run("-i", name, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1")
		if len(rgb) != 320*96*3 || float32(rgb[0]) < want-2 || float32(rgb[0]) > want+2 || rgb[0] != rgb[160*3] {
			t.Fatalf("%s output disagrees with depth input %v", trc, samples)
		}
	}
}
