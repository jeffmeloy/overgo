package main

import (
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// Keep the calibration's original clock. A stale or short output may
// look good when only its first frames are scored.
func TestStudioDeliveryControls(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	read := upscaleScorer{ctx: t.Context(), ffmpeg: testcheck.Must(media.FFmpeg())(t), scratch: t.TempDir()}
	plane := upscaleWidth * upscaleHeight
	a, b := make([]float32, media.RGBChannels*plane), make([]float32, media.RGBChannels*plane)
	c, d := make([]float32, len(a)), make([]float32, len(a))
	for i := range a {
		// Invert a moving checkerboard. A one-frame shift reverses every square.
		a[i] = float32((i%upscaleWidth/32 + i%plane/upscaleWidth/32) % 2)
		b[i] = 1 - a[i]
		c[i], d[i] = a[i]*(254.0/255), b[i]*(254.0/255)
	}
	var truth, late, near [][]float32
	for range upscaleFrames {
		truth = append(truth, a)
		late = append(late, b)
		near = append(near, c)
		a, b = b, a
		c, d = d, c
	}
	var good, bad, peak, low float64
	for _, wrong := range [][][]float32{late[:len(late)-1], append(late, a)} {
		if err := read.add(truth, wrong, &good, &peak, 1); err == nil {
			t.Fatalf("scored %d output frames against %d", len(wrong), len(truth))
		}
	}
	short := append([][]float32(nil), late...)
	short[0] = short[0][:plane]
	if err := read.add(truth, short, &good, &peak, 1); err == nil || good != 0 || peak != 0 {
		t.Fatalf("malformed frames entered the calibration: %v %v %v", good, peak, err)
	}
	testcheck.NoError(t, read.add(truth, near, &good, &peak, 1))
	testcheck.NoError(t, read.add(truth, late, &bad, &low, 1))
	if !(good > bad && peak > low) || math.IsInf(peak, 0) {
		t.Fatalf("missed a one-frame shift: aligned VMAF %g PSNR %g, shifted VMAF %g PSNR %g", good, peak, bad, low)
	}
}
