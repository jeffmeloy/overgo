//go:build modeltest

package latentvideo

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/cuda/driver"
	"overgo/internal/media"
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
	dir, run, data := storedClipFixture(t)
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
	checkStoredTracks(t, dir, run, done.Data)
}

func TestStereoDepthExport(t *testing.T) {
	dir, run, src := storedClipFixture(t)
	e := media.ClipEnhancement{Stereo: "sbs", Convergence: 0.25}
	identity, render, err := (ClipFinish{}).PrepareStoredClip(t.Context(), e, 24)
	testcheck.NoError(t, err)
	before := driver.ProcessCurrentBytes()
	driver.ResetStagePeakBytes()
	data, got, err := render(src)
	testcheck.NoError(t, err)
	peak, after := driver.StagePeakBytes(), driver.ProcessCurrentBytes()
	t.Logf("device bytes before %d peak %d after %d", before, peak, after)
	if after != before || peak <= before || peak-before > e.DeviceBytes(src) {
		t.Fatal("unexpected depth residency")
	}
	shape := testcheck.Must(media.MP4FrameGrid(data))(t)
	if shape.Width != 640 || shape.Height != 180 || shape.Frames != 6 || shape.FPS != 24 || identity.Finish == nil || len(identity.Finish.Runtime) != 1 || !reflect.DeepEqual(identity.Finish, got.Finish) || identity.Tool != got.Tool {
		t.Fatalf("export %+v, encoding %+v", shape, got)
	}
	checkStoredTracks(t, dir, run, data)
}
