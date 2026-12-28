//go:build modeltest

package main

import (
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

func TestHeldConditionedVideoQuality(t *testing.T) {
	// Serial: the speech recognizer reads the frozen recordings once.
	report := testcheck.Must(readHeldMedia(t.Context(), testcheck.Must(dataroot.Resolve())(t)))(t)
	if report.Attempted != 10 || report.Failed != 0 || len(report.Pairs) != 5 || report.Judge != "recipe:sha256:1f1acf2ab1b5287ef7fa7068d92f8fea64467611b61c450ce1e0a9a717fd35e5" {
		t.Fatalf("incomplete media pilot or different speech judge: %+v", report)
	}
	for _, p := range report.Pairs {
		if p.Attempted != 2 || p.Failed != 0 || p.Cases[0].Binding != p.Cases[1].Binding {
			t.Fatalf("unpaired %s", p.Task)
		}
		for i, c := range p.Cases {
			if p.Task == "drama" {
				w := c.Speech
				if w == nil || w.Words != 12-i || w.SwappedWords != 11+i || w.Edits != 0 || w.SwappedEdits != 12 || w.UnchangedEdits != 0 {
					t.Errorf("%s recognition or controls changed: %+v", c.Name, w)
				}
				continue
			}
			m := c.Motion
			if m == nil || m.Frames != c.Binding.Frames || m.MeanChange <= 0 || m.LargestChange < m.MeanChange || m.Held.StartError != 0 || m.Assigned.StartError >= m.Swapped.StartError {
				t.Fatalf("%s missing motion or wrong starting reference: %+v", c.Name, m)
			}
			t.Logf("%s frames=%d change=%g largest=%g dx=%g", c.Name, m.Frames, m.MeanChange, m.LargestChange, m.DisplacementX)
			a, b, h := m.Assigned, m.Swapped, m.Held
			switch p.Task {
			case "camera":
				// The original border contrast reports growth in BOTH captures.
				// Preserve its negative reading for zoom out alongside the color check.
				if *a.DirectedZoom*float64(1-2*i) <= 0 || *a.ColorZoom <= 0 || *b.ColorZoom != -*a.ColorZoom || *h.ColorZoom != 0 {
					t.Errorf("%s zoom controls changed", c.Name)
				}
			case "control":
				if *a.PathError >= min(*b.PathError, *h.PathError) {
					t.Errorf("%s path did not separate", c.Name)
				}
			case "inp", "h3":
				if *a.EndError >= min(*b.EndError, *h.EndError) {
					t.Errorf("%s endpoint did not separate", c.Name)
				}
			default:
				t.Fatalf("unknown task %s", p.Task)
			}
		}
	}
}
