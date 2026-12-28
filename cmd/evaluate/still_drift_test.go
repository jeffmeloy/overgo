package main

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

const (
	driftSeed    = 42
	driftRepaint = "ultra-image-to-image-turbo"
)

// Drawn for this measurement on the bedroom and tunnel cards of
// proj-20261224-055534-625f5d revision 1. The two views share a project.
var stillScenes = []struct {
	file, digest, instruction string
	box                       image.Rectangle
}{
	{"loc-ch1-02-bedroom.png", "399db8c8610904922588bc676f52a60ff183f964eb6bc4041414cd25c42fafcc", "Replace the framed cat picture above the bedside lamp with a picture of a blue sailboat. Preserve the room.", image.Rect(444, 198, 590, 372)},
	{"loc-ch2-03-level1-tunnel.png", "166706a4554c9cd9900a261e0b81eaad0e7c34d1a27faef81f43d00374999dcb", "Turn the flame of the closest torch on the left bright blue. Keep the stone walls and other torches unchanged.", image.Rect(142, 126, 258, 300)},
}

type driftReading struct {
	Saved                   bookstudio.Saved
	Selection               bookstudio.TrackedSelection
	Instruction, Editor     string
	Recipe                  artifact.ID
	Detail                  int
	Strength                float64
	Window                  image.Rectangle
	Canvas                  image.Point
	Output                  string
	Seconds                 float64
	Protected, Resize, Edge media.RegionStats
}

func driftSelection(id artifact.ID, box image.Rectangle, size image.Point) bookstudio.TrackedSelection {
	point := func(p image.Point) bookstudio.MaskPoint {
		return bookstudio.MaskPoint{X: float64(p.X) / float64(size.X), Y: float64(p.Y) / float64(size.Y)}
	}
	stroke := bookstudio.MaskStroke{Tool: "box", Points: []bookstudio.MaskPoint{point(box.Min), point(box.Max)}}
	return bookstudio.TrackedSelection{Label: "Local color", Still: true, Source: id, To: 1, Keys: []bookstudio.MaskKeyframe{{Strokes: []bookstudio.MaskStroke{stroke}}}}
}

func checkDrift(t testing.TB, r driftReading) {
	t.Helper()
	if r.Recipe.Kind() != artifact.KindRecipe || r.Saved.Revision <= 0 || r.Saved.Film == "" || r.Seconds <= 0 || !artifact.ValidHexDigest(r.Output) || r.Protected.Protected <= 0 || r.Edge.Protected <= 0 || r.Protected.Protected != r.Resize.Protected {
		t.Fatalf("incomplete reading %+v", r)
	}
}

// A project is the unit of replication. Neither a second picture
// from it nor another pixel supplies a second independent observation.
func TestStillEditDriftRecord(t *testing.T) {
	t.Parallel()
	var record struct {
		Seed                 int
		Repaint, GPU, Commit string
		Power                evaluation.AuditPower
		Readings             []driftReading
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("testdata/still_drift.json"))(t), &record))
	if record.Seed != driftSeed || record.Repaint != driftRepaint || record.GPU == "" || record.Commit == "" {
		t.Fatal("missing environment or different request")
	}
	if record.Power != evaluation.SignPower(1) {
		t.Fatal("expected one production")
	}
	size := image.Pt(1344, 768)
	type pair struct {
		editor, source string
		strength       float64
	}
	arms := map[pair][2]driftReading{}
	recipes := map[string]artifact.ID{}
	films := map[string]bookstudio.Saved{}
	for _, r := range record.Readings {
		checkDrift(t, r)
		source := r.Selection.Source
		if r.Detail != 1 && r.Detail != 2 || source.Kind() != artifact.KindFile {
			t.Fatal("invalid source or magnification")
		}
		if prev, ok := recipes[r.Editor]; ok && prev != r.Recipe {
			t.Fatal("editor changed recipe")
		}
		if prev, ok := films[source.String()]; ok && prev != r.Saved {
			t.Fatal("different saved revision")
		}
		recipes[r.Editor], films[source.String()] = r.Recipe, r.Saved
		key := pair{r.Editor, source.DigestHex(), r.Strength}
		rows := arms[key]
		if rows[r.Detail-1].Seconds != 0 {
			t.Fatalf("duplicate %+v", key)
		}
		rows[r.Detail-1] = r
		arms[key] = rows
	}
	for _, scene := range stillScenes {
		for _, e := range []struct {
			editor   string
			strength float64
		}{{"klein", 0}, {"kontext", 0}, {"moss", .72}, {"moss", 1}} {
			key := pair{e.editor, scene.digest, e.strength}
			rows, ok := arms[key]
			if !ok || rows[0].Output == rows[1].Output {
				t.Fatalf("missing or reused picture %+v", key)
			}
			delete(arms, key)
			for i, r := range rows {
				if r.Detail != i+1 || r.Instruction != scene.instruction || !reflect.DeepEqual(r.Selection, driftSelection(r.Selection.Source, scene.box, size)) {
					t.Fatalf("different edit %+v", key)
				}
				window := r.Window.Size()
				if window != size.Div(i+1) || !scene.box.Inset(-1).In(r.Window) || !r.Window.In(image.Rectangle{Max: size}) ||
					r.Protected.Protected != window.X*window.Y-scene.box.Dx()*scene.box.Dy() ||
					r.Edge.Protected != 2*(scene.box.Dx()+scene.box.Dy())+4 {
					t.Fatalf("different sampling area %+v", r)
				}
				if e.editor != "moss" && (r.Canvas != image.Pt(1408, 832) || driftRGB(r.Resize) == 0) {
					t.Fatal("missing editor resize control")
				}
				if e.editor == "moss" && (r.Canvas != window || r.Resize.Changed != 0 || driftRGB(r.Resize) != 0) {
					t.Fatal("repaint changed the source grid")
				}
				t.Logf("%s %s strength %g detail %d RGB RMS protected %.3f resize %.3f edge %.3f, %.2fs", scene.file, e.editor, e.strength, r.Detail, driftRGB(r.Protected), driftRGB(r.Resize), driftRGB(r.Edge), r.Seconds)
			}
		}
	}
	if len(arms) != 0 {
		t.Fatal("unexpected comparison")
	}
}

// RegionChange reports population moments, so mean square = variance + mean squared.
func driftRGB(s media.RegionStats) float64 {
	var total float64
	for c := range media.RGBChannels {
		total += s.Mean[c]*s.Mean[c] + s.Deviation[c]*s.Deviation[c]
	}
	return math.Sqrt(total / media.RGBChannels)
}
