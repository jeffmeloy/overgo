//go:build modeltest

package media

import (
	"path/filepath"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// TestExternalProcessLifecycle proves media decoding rides the shared
// supervisor: a synthesized clip decodes to frames through the
// contained FFmpeg tree. Absent FFmpeg skips: the media path is
// exercised wherever its dependency exists.
func TestExternalProcessLifecycle(t *testing.T) {
	ffmpeg, err := ResolveFFmpeg("")
	if err != nil {
		t.Fatalf("UNAVAILABLE: %v", err)
	}
	clip := filepath.Join(t.TempDir(), "lifecycle.mp4")
	receipt, err := processcontrol.Run(t.Context(), processcontrol.Command{
		Path: ffmpeg,
		Args: []string{"-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
			"testsrc=size=64x64:rate=4:duration=1", "-pix_fmt", "yuv420p", clip},
	})
	if err != nil || receipt.ExitCode != 0 {
		t.Fatalf("synthesize clip = (%+v, %v)", receipt, err)
	}
	frames := testcheck.Must(DecodeVideoFile(t.Context(), clip, ffmpeg, 4, 3))(t)
	if len(frames) != 3 {
		t.Fatalf("decoded %d frames, want the first three", len(frames))
	}
}
