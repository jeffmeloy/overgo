package bookstudio

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func selectionBox(top, width, bottom float64) func(float64) []MaskStroke {
	return func(x float64) []MaskStroke {
		return []MaskStroke{{Tool: "box", Points: []MaskPoint{{x, top}, {x + width, bottom}}}}
	}
}

func TestSelectionFollowsTheSourceAndSkipsOcclusions(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := m.create(river()).ID
	clipID := m.keep(clip(t, 24, 10, 0), media.MP4MediaType)
	path := []string{"production", "selections"}
	box := selectionBox(.25, .125, .75)
	hand := MaskStroke{Tool: "protect", Width: .125, Points: []MaskPoint{{.15625, .5}}}
	keys := []MaskKeyframe{
		{At: .125, Strokes: append(box(0), hand)},
		{At: .25, Strokes: box(.25)},
		{At: .375, Occluded: true},
		{At: .5, Strokes: append(box(.5),
			MaskStroke{Tool: "erase", Width: .125, Points: []MaskPoint{{.5625, .5}}},
			MaskStroke{Tool: "paint", Width: .125, Points: []MaskPoint{{.625, .5}, {.75, .5}}})},
		{At: .75, Strokes: box(.625)},
	}
	value := TrackedSelection{Source: clipID, Label: "Crossing", From: .125, To: .875, Keys: keys}
	raw := func(selection ...TrackedSelection) string {
		return string(testcheck.Must(json.Marshal(selection))(t))
	}
	for _, change := range []func(*TrackedSelection){
		func(s *TrackedSelection) { s.From = .2 },
		func(s *TrackedSelection) { s.To = .75 },
		func(s *TrackedSelection) { s.Still = true },
		func(s *TrackedSelection) { s.Keys[0].At = s.Keys[1].At },
		func(s *TrackedSelection) { s.Keys[1].Strokes = box(1) },
		func(s *TrackedSelection) { s.Keys[2].Strokes = box(.375) },
		func(s *TrackedSelection) { s.Keys[3].Strokes = s.Keys[3].Strokes[1:] },
		func(s *TrackedSelection) { s.Keys[0].Strokes = []MaskStroke{hand} },
		func(s *TrackedSelection) {
			s.Keys[0].Strokes = append(box(0), hand, MaskStroke{Tool: "paint", Width: .25, Points: hand.Points})
		},
		func(s *TrackedSelection) { s.Keys = s.Keys[2:3] },
		func(s *TrackedSelection) {
			s.Keys[1].Strokes = append(box(.25), MaskStroke{Tool: "erase", Width: 1, Points: []MaskPoint{{.3125, .5}}})
		},
	} {
		bad := value
		bad.Keys = slices.Clone(keys)
		change(&bad)
		if m.edit(id, path, "null", raw(bad)) == nil {
			t.Errorf("saved invalid selection %s", raw(bad))
		}
	}
	if m.edit(id, path, "null", raw(value, value)) == nil {
		t.Error("saved conflicting masks for the same source")
	}
	testcheck.NoError(t, m.edit(id, path, "null", raw(value)))
	if err := m.edit(id, path, "null", "null"); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale selection edit: %v", err)
	}
	reopened := m.film(id)
	if !slices.Contains(reopened.files(), clipID) || len(reopened.Production.Selections) != 1 {
		t.Fatal("selection lost its source on reopen")
	}
	s := reopened.Production.Selections[0]
	for _, at := range []float64{0, .375, .4375, .875} {
		if bytes.Contains(s.MaskAt(at, 128, 64).Pix, []byte{255}) {
			t.Errorf("nonempty mask at %g", at)
		}
	}
	before, after := s.MaskAt(.1875, 128, 64), s.MaskAt(.625, 128, 64)
	// With no later foreground anchor, the hand stays at x=20 while the
	// subject moves behind it. The next pose ends protection.
	if before.AlphaAt(20, 32).A != 0 || before.AlphaAt(20, 20).A != 255 ||
		before.AlphaAt(24, 32).A != 255 || before.AlphaAt(8, 32).A != 0 || before.AlphaAt(40, 32).A != 0 ||
		after.AlphaAt(80, 32).A != 0 || after.AlphaAt(80, 20).A != 255 || after.AlphaAt(100, 32).A != 255 || after.AlphaAt(24, 32).A != 0 {
		t.Fatal("the interpolated mask lost its position, erased dab or painted line")
	}
	// The same hand covers both subject and background. Complementing the
	// final mask would paint over it, and over every hidden frame.
	s.Inverted = true
	inverse, bounds := s.raster(.1875, 128, 64)
	if bounds != inverse.Rect || inverse.AlphaAt(20, 32).A != 0 || inverse.AlphaAt(20, 20).A != 0 ||
		inverse.AlphaAt(8, 32).A != 255 || inverse.AlphaAt(40, 32).A != 255 {
		t.Fatal("background guide lost the full frame or the foreground")
	}
	for _, at := range []float64{0, .375, .4375, .875} {
		if bytes.Contains(s.MaskAt(at, 128, 64).Pix, []byte{255}) {
			t.Errorf("nonempty background at %g", at)
		}
	}
	for i, a := range s.MaskAt(.625, 128, 64).Pix {
		if a != 255-after.Pix[i] {
			t.Fatalf("background ignored paint or erase at pixel %d", i)
		}
	}
}
