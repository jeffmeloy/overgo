package main

import (
	"encoding/json"
	"image"
	"image/color"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
)

func TestHeldMediaControls(t *testing.T) {
	t.Parallel()
	report, err := readHeldMedia(t.Context(), dataroot.ForBase(t.TempDir()))
	if err == nil || report.Failed != 10 || report.Attempted != 10 {
		t.Fatalf("missing media lost from denominator: %+v", report)
	}
	for _, pair := range report.Pairs {
		for _, c := range pair.Cases {
			if c.Failure == "" || c.Motion != nil || c.Speech != nil {
				t.Fatalf("missing case credited: %+v", c)
			}
		}
	}
	if _, err := json.Marshal(report); err != nil {
		t.Fatal(err)
	}
	// A neutral shadow changes luminance and RGB extent, without changing
	// the size of the red block. A larger block must still read larger.
	frame := func(side int, shadow bool) evaluation.FrameTrace {
		pic := image.NewRGBA(image.Rect(0, 0, 16, 16))
		if shadow {
			pic.SetRGBA(1, 1, color.RGBA{120, 120, 120, 255})
		}
		for y := 6; y < 6+side; y++ {
			for x := 6; x < 6+side; x++ {
				pic.SetRGBA(x, y, color.RGBA{255, 0, 0, 255})
			}
		}
		return testcheck.Must(evaluation.TraceObject(pic))(t)
	}
	start, shade, end := frame(2, false), frame(2, true), frame(4, true)
	if start.Radius >= shade.Radius || start.ColorRadius != shade.ColorRadius || end.ColorRadius <= shade.ColorRadius {
		t.Fatal("shadow changed the color zoom or a real zoom was lost")
	}
	assigned := evaluation.ObjectTarget{Frames: []evaluation.FrameTrace{start}, Zoom: 1}
	swapped := evaluation.ObjectTarget{Frames: []evaluation.FrameTrace{end}, Zoom: -1}
	backwards := testcheck.Must(evaluation.MeasureObjectMotion([]evaluation.FrameTrace{end, shade, start}, assigned, swapped))(t)
	if *backwards.Assigned.ColorZoom >= 0 || *backwards.Swapped.ColorZoom <= 0 || *backwards.Held.ColorZoom != 0 {
		t.Fatal("reversed zoom or frozen control credited")
	}
	if _, err := evaluation.MeasureObjectMotion([]evaluation.FrameTrace{start, shade, end}, assigned, assigned); err == nil {
		t.Fatal("duplicate zoom control admitted")
	}
}
