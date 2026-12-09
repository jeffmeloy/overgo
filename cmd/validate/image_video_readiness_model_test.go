//go:build modeltest

package main

import (
	"os"
	"testing"

	"overgo/internal/cuda/kernel"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestImageVideoWorktreeReadiness(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	for _, dir := range []string{roots.Store, roots.Models, roots.Datasets, roots.Checkpoints} {
		info, err := os.Stat(dir)
		if err != nil || !info.IsDir() {
			t.Fatalf("media readiness: missing directory %q: %v", dir, err)
		}
	}
	testcheck.NoError(t, kernel.ValidateAssets())
	ffmpeg := testcheck.Must(media.ResolveFFmpeg(""))(t)
	t.Logf("store=%s models=%s datasets=%s checkpoints=%s FFmpeg=%s", roots.Store, roots.Models, roots.Datasets, roots.Checkpoints, ffmpeg)
}
