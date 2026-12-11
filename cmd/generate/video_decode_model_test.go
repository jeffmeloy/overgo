//go:build modeltest

package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestDecodeVideoFileFFmpeg(t *testing.T) {
	// The FFmpeg a served clip is written and read with (media.FFmpeg), where this machine has one.
	ffmpeg, err := media.FFmpeg()
	if err != nil {
		t.Fatal(err.Error())
	}
	path := filepath.Join(t.TempDir(), "input.mkv")
	// FFmpeg runs through processcontrol, which tells a program that is none of the module's code from one that is
	// (SQA-746: run raw, its unnamed path read as a child running the module, and the test kept no reach).
	if output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: ffmpeg, Args: []string{
		"-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=16x16:rate=4:duration=1", "-c:v", "ffv1", path,
	}}); err != nil {
		t.Fatalf("create test video: %v: %s", err, output)
	}
	frames := testcheck.Must(media.DecodeVideoFile(t.Context(), path, ffmpeg, 2, 3))(t)
	if len(frames) != 2 {
		t.Fatalf("decoded frames = %d, want 2", len(frames))
	}
	for index, frame := range frames {
		if frame.Bounds().Dx() != 16 || frame.Bounds().Dy() != 16 {
			t.Fatalf("frame %d bounds = %v", index, frame.Bounds())
		}
	}
}
