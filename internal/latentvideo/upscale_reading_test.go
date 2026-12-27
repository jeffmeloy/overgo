package latentvideo

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestTheDefaultUpscaleLevelIsTheReadingsBest holds the level an upscale naming none runs at to the reading the data
// root keeps (UpscaleReading): with none kept there is no default, and an upscale naming no level is refused naming the
// command that reads one; once one is written, a page shows its default and a finish runs it, with no program started
// again. Of a reading, the level read at every factor whose VMAF summed over them is highest is the default, a level
// read at fewer factors is not compared, and a reading of a level the effect has not names none and is not written.
func TestTheDefaultUpscaleLevelIsTheReadingsBest(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	finish := ClipFinish{Upscale: 2}
	if err := finish.Validate(); err == nil || !strings.Contains(err.Error(), ReadUpscaleLevelsCommand) || UpscaleLevel("").Default() != "" {
		t.Fatalf("with no reading kept an upscale naming no level is refused with %v and a page shows %q; want a refusal naming %s and no default",
			err, UpscaleLevel("").Default(), ReadUpscaleLevelsCommand)
	}
	reading := UpscaleReading{Levels: []LevelReading{
		{Level: "bicubic", Factor: 2, VMAF: 96}, {Level: "bicubic", Factor: 4, VMAF: 67},
		{Level: "high", Factor: 2, VMAF: 99}, {Level: "high", Factor: 4, VMAF: 86},
		{Level: "clean-high", Factor: 2, VMAF: 99.5}, {Level: "clean-high", Factor: 4, VMAF: 85},
		{Level: "ultra", Factor: 2, VMAF: 100},
	}}
	if got := testcheck.Must(WriteUpscaleReading(roots, reading))(t); got != "high" {
		t.Fatalf("the reading's default is %s, want high: 185 summed over both factors, ultra read at one", got)
	}
	// A second reading of ultra at 2× cannot stand in for its missing 4×
	// result, even if it would otherwise give ultra the highest total.
	for _, extra := range []LevelReading{
		reading.Levels[len(reading.Levels)-1],
		{Level: "ultra", Factor: 4, Clips: 1, VMAF: 100},
		{Level: "ultra", Factor: 1, VMAF: 100},
	} {
		bad := reading
		bad.Levels = append(bad.Levels, extra)
		if got, err := WriteUpscaleReading(roots, bad); err == nil {
			t.Fatalf("mismatched calibration %+v selected %s", extra, got)
		}
	}
	named := reading
	named.Levels = []LevelReading{{Level: "high", Factor: 2, Clips: 2, VMAF: 99}}
	for _, names := range [][]string{{"a", "a"}, {"a"}, {"a", ""}} {
		named.Clips = names
		if got, err := named.Default(); err == nil {
			t.Fatalf("calibration with sources %q selected %s", names, got)
		}
	}
	named.Clips = []string{"a", "b"}
	if got := testcheck.Must(named.Default())(t); got != "high" {
		t.Fatalf("matched named clips selected %s", got)
	}
	testcheck.NoError(t, finish.Validate())
	if stages := finish.levels(); UpscaleLevel("").Default() != "high" || len(stages) != 1 || stages[0].level != upscaleLevels["high"] {
		t.Fatalf("with the reading kept a page shows %q and an upscale naming no level runs %+v, want high", UpscaleLevel("").Default(), stages)
	}
	reading.Levels = append(reading.Levels, LevelReading{Level: "sharpest", Factor: 2, VMAF: 100})
	if got, err := WriteUpscaleReading(roots, reading); err == nil {
		t.Fatalf("a reading of a level the effect has not names %s", got)
	}
	if UpscaleLevel("").Default() != "high" {
		t.Fatalf("a reading refused for a level the effect has not replaced the one kept: a page shows %q", UpscaleLevel("").Default())
	}
}

// TestAnUnchangedReadingLeavesItsFile holds the data root's upscale reading to what it reads (SQA-757): taken again on
// another day, reading what the kept one does, it leaves the file as it is, its bytes and its time, so nothing that read
// it is held to read it again; one that reads otherwise is written, with its own day. Stamped with the day it was
// taken, every reading had been a new file, and the one the cycle took at 15:28 voided all its cells and lane passes.
func TestAnUnchangedReadingLeavesItsFile(t *testing.T) {
	t.Parallel()
	roots, _ := overgodbtest.DataRoot(t)
	reading := UpscaleReading{Read: "2026-12-10", Levels: []LevelReading{{Level: "high", Factor: 2, VMAF: 99}}}
	testcheck.Must(WriteUpscaleReading(roots, reading))(t)
	path := UpscaleReadingPath(roots)
	older := time.Now().Add(-time.Hour).Truncate(time.Second)
	testcheck.NoError(t, os.Chtimes(path, older, older))
	kept := testcheck.Must(os.ReadFile(path))(t)
	again := reading
	again.Read = "2026-12-11"
	testcheck.Must(WriteUpscaleReading(roots, again))(t)
	if info := testcheck.Must(os.Stat(path))(t); !info.ModTime().Equal(older) || !bytes.Equal(testcheck.Must(os.ReadFile(path))(t), kept) {
		t.Fatalf("the reading taken again, reading what the kept one does, wrote its file anew at %v", info.ModTime())
	}
	again.Levels = []LevelReading{{Level: "high", Factor: 2, VMAF: 98}}
	testcheck.Must(WriteUpscaleReading(roots, again))(t)
	if written, kept, err := ReadUpscaleReading(roots); err != nil || !kept || written.Read != again.Read || written.Levels[0].VMAF != 98 {
		t.Fatalf("a reading of other levels kept %+v (%t, %v); want it written with its own day", written, kept, err)
	}
}
