package latentvideo

import (
	"testing"

	"overgo/internal/testcheck"
)

// TestTheDefaultUpscaleLevelIsTheReadingsBest holds the level an upscale naming none runs at to the reading it is read
// from (UpscaleReading): the built-in reading names one, which a page shows and a finish runs; of a reading, the level
// read at every factor whose VMAF summed over them is highest is the default, a level read at fewer factors is not
// compared, and a reading of a level the effect has not names none.
func TestTheDefaultUpscaleLevelIsTheReadingsBest(t *testing.T) {
	t.Parallel()
	built := testcheck.Must(upscaleDefault())(t)
	if UpscaleLevel("").Default() != string(built) {
		t.Fatalf("a page shows %q where the built-in reading names %q", UpscaleLevel("").Default(), built)
	}
	finish := ClipFinish{Upscale: 2}
	testcheck.NoError(t, finish.Validate())
	if stages := finish.levels(); len(stages) != 1 || stages[0].level != upscaleLevels[built] {
		t.Fatalf("an upscale naming no level runs %+v, want the reading's %s", stages, built)
	}
	reading := UpscaleReading{Levels: []LevelReading{
		{Level: "bicubic", Factor: 2, VMAF: 96}, {Level: "bicubic", Factor: 4, VMAF: 67},
		{Level: "high", Factor: 2, VMAF: 99}, {Level: "high", Factor: 4, VMAF: 86},
		{Level: "clean-high", Factor: 2, VMAF: 99.5}, {Level: "clean-high", Factor: 4, VMAF: 85},
		{Level: "ultra", Factor: 2, VMAF: 100},
	}}
	if got := testcheck.Must(reading.Default())(t); got != "high" {
		t.Fatalf("the reading's default is %s, want high: 185 summed over both factors, ultra read at one", got)
	}
	reading.Levels = append(reading.Levels, LevelReading{Level: "sharpest", Factor: 2, VMAF: 100})
	if got, err := reading.Default(); err == nil {
		t.Fatalf("a reading of a level the effect has not names %s", got)
	}
}
