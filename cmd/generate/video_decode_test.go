package main

import (
	"path/filepath"
	"testing"

	"overgo/internal/media"
)

func TestResolveFFmpegRejectsMissingConfiguredPath(t *testing.T) {
	if _, err := media.ResolveFFmpeg(filepath.Join(t.TempDir(), "missing.exe")); err == nil {
		t.Fatal("missing configured FFmpeg was accepted")
	}
}
