//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestFinishStoredClipKeepsTimingAndSound(t *testing.T) {
	type renderer interface {
		FinishStoredClip(context.Context, []byte, int, int) (EncodedVideo, error)
	}
	finish, ok := any(ClipFinish{Upscale: 2, UpscaleLevel: "high"}).(renderer)
	if !ok {
		t.Fatal("cannot finish an existing clip")
	}
	dir := t.TempDir()
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	run := func(args ...string) []byte {
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: ffmpeg, Dir: dir, Args: append([]string{"-v", "error"}, args...)}))(t)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "words.srt"), []byte("1\n00:00:00,050 --> 00:00:00,200\nSample\n\n"), 0600))
	run("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=0.25", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.25", "-i", "words.srt", "-c:v", "libx264", "-c:a", "aac", "-c:s", "mov_text", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "in.mp4")
	data := testcheck.Must(os.ReadFile(filepath.Join(dir, "in.mp4")))(t)
	untouched := testcheck.Must(any(ClipFinish{}).(renderer).FinishStoredClip(t.Context(), data, 0, 0))(t)
	if !bytes.Equal(untouched.Data, data) || !untouched.Encoding.IsZero() {
		t.Fatal("a no-op re-encoded the clip")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := finish.FinishStoredClip(ctx, data, 0, 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: %v", err)
	}
	if _, err := finish.FinishStoredClip(t.Context(), data, 3, 7); err == nil {
		t.Fatal("accepted frames past the end")
	}
	// Silent generated clips can start at a nonzero presentation time.
	run("-i", "in.mp4", "-map", "0:v", "-c", "copy", "-movflags", "frag_keyframe+empty_moov", "source.mp4")
	fragment := testcheck.Must(os.ReadFile(filepath.Join(dir, "source.mp4")))(t)
	preview := testcheck.Must(finish.FinishStoredClip(t.Context(), fragment, 2, 5))(t)
	if preview.Frames != 3 || preview.FPS != 24 {
		t.Fatalf("preview %d frames at %d fps", preview.Frames, preview.FPS)
	}
	run("-f", "lavfi", "-i", "color=s=320x181:r=24,format=yuv444p", "-frames:v", "1", "-c:v", "libx264", "odd.mp4")
	odd := testcheck.Must(os.ReadFile(filepath.Join(dir, "odd.mp4")))(t)
	if _, err := any(ClipFinish{Denoise: 1}).(renderer).FinishStoredClip(t.Context(), odd, 0, 0); err == nil {
		t.Fatal("accepted odd dimensions for a 4:2:0 export")
	}
	done := testcheck.Must(finish.FinishStoredClip(t.Context(), data, 0, 0))(t)
	if done.Frames != 6 || done.FPS != 24 || done.Width != 640 || done.Height != 360 || done.Encoding.Finish == nil || done.Encoding.Finish.Scale != 2 || len(done.Encoding.Finish.Runtime) == 0 || done.SourceClip != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, data))(t) {
		t.Fatalf("finished %dx%d, %d frames at %d fps, %+v", done.Width, done.Height, done.Frames, done.FPS, done.Encoding)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "out.mp4"), done.Data, 0600))
	for _, format := range []string{"s16le", "srt"} {
		before := run("-i", "in.mp4", "-f", format, "pipe:1")
		after := run("-i", "out.mp4", "-f", format, "pipe:1")
		if len(before) == 0 || !bytes.Equal(before, after) {
			t.Errorf("changed %s: %d bytes to %d", format, len(before), len(after))
		}
	}
}
