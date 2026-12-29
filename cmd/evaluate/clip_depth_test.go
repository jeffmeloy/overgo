package main

import (
	"encoding/json"
	"image"
	"os"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// An exact reader returns red as depth. A ramp then has four cell
// transitions. A one-cell slide has no changes after alignment.
func TestClipDepthScaleRecord(t *testing.T) {
	t.Parallel()
	r := depthRecord{Cell: 8, Disparity: 32}
	still := image.NewRGBA(image.Rect(0, 0, depthWide, depthSide))
	for i := 0; i < len(still.Pix); i += 4 {
		still.Pix[i] = byte((i / 4 % depthWide) * 255 / (depthWide - 1))
		still.Pix[i+3] = 255
	}
	red := func(pixels []float32, h, w int) ([]float32, error) {
		z := make([]float32, h*w)
		for i := range z {
			z[i] = pixels[i*3]
		}
		return z, nil
	}
	slide := testcheck.Must(r.series([]image.Image{still}, red, true))(t)
	if slide.Cells != 64*63 || len(slide.Changes) != 48 || slices.Max(slide.Changes) != 0 || slide.Raw[0][0] != 0 || slide.Raw[48][2] != 1 || slide.Raw[0][1] >= slide.Raw[48][1] {
		t.Fatalf("slide %+v", slide)
	}
	dark := image.NewGray(still.Bounds())
	frames := testcheck.Must(r.series([]image.Image{dark, still, dark}, red, false))(t)
	if frames.Cells != 64*64 || !slices.Equal(frames.Changes, []int{4096, 4096}) {
		t.Fatalf("uncompensated %+v", frames)
	}
	raw := testcheck.Must(os.ReadFile("testdata/clip_depth.json"))(t)
	r = depthRecord{}
	testcheck.NoError(t, json.Unmarshal(raw, &r))
	if r.Project != depthProject || !r.pinned() || !r.Model.Valid() || !r.Decoder.Valid() || r.Cell != 8 || r.Disparity != 32 {
		t.Fatal("wrong project, inputs or settings")
	}
	check := func(s depthSeries, n, cells int) {
		t.Helper()
		if len(s.Raw) != n || s.Cells != cells || len(s.Changes) != n-1 || slices.Min(s.Changes) < 0 || slices.Max(s.Changes) > cells {
			t.Fatal("missing or invalid depth pairs")
		}
		for _, v := range s.Raw {
			if v[0] < 0 || !slices.IsSorted(v[:]) {
				t.Fatalf("invalid depth order %v", v)
			}
		}
	}
	check(r.Slide, 49, 64*63)
	var slideChanged, takeChanged int
	for _, n := range r.Slide.Changes {
		slideChanged += n
	}
	for _, take := range r.Takes {
		check(take.Series, depthFrames, 64*64)
		for _, n := range take.Series.Changes {
			takeChanged += n
		}
	}
	if slideChanged != 5824 || takeChanged != 521762 {
		t.Fatalf("depth shift totals: slide %d, takes %d", slideChanged, takeChanged)
	}
}
