package bookstudio

import (
	"errors"
	"image"
	"image/color"
	"image/draw"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestCharacterEditRequiresTheChosenLikeness(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	img := image.NewNRGBA(image.Rect(0, 0, clipWidth, clipHeight))
	draw.Draw(img, img.Rect, image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	portrait := m.keep(testcheck.Must(pngPicture(img))(t), media.PNGMediaType)
	f := river()
	f.Production.Presenters = []Presenter{
		{ID: "visitor", Portrait: portrait, LikenessConsent: true, Layout: "full", Framing: "headshot"},
		{ID: "reader", Character: "ines", Outfit: "coat", Layout: "full", Framing: "bust"},
	}
	key := Picture{Of: "ines", Outfit: "coat"}.key()
	f.Made = map[string]Made{key: {File: portrait}}
	selection := TrackedSelection{Source: m.keep(clip(t, 6, 0, 0), media.MP4MediaType), To: 1, Keys: []MaskKeyframe{
		{Strokes: []MaskStroke{{Tool: "box", Points: []MaskPoint{{0, 0}, {1, 1}}}}},
		{At: .5, Occluded: true},
	}}
	f.Production.Selections = []TrackedSelection{selection}
	film := m.create(f)
	marks := faceMarks{Left: MaskPoint{.4, .35}, Right: MaskPoint{.6, .35}, Mouth: MaskPoint{.5, .6}}
	e := characterEdit{Presenter: "visitor", Source: marks, Portrait: marks}
	ask := askAlternate{Film: film.ID, Revision: film.Revision, Source: selection.Source, Character: &e}
	refuse := func(reason string) {
		t.Helper()
		if _, err := m.alternate(t.Context(), ask); err == nil {
			t.Fatalf("accepted %s", reason)
		}
	}
	refuse("no permission for the replacement")
	e.Consent = true
	e.Presenter = "stranger"
	refuse("missing presenter")
	e.Presenter = "visitor"
	f.Production.Presenters[0].LikenessConsent = false
	if _, err := f.characterPortrait(e); err == nil {
		t.Fatal("request overrode missing portrait consent")
	}
	e.Presenter = "reader"
	e.Neutral = 3
	refuse("neutral face behind foreground")
	e.Neutral = 0
	e.Portrait.Left.X = 1
	refuse("eye off canvas")
	e.Portrait = marks
	ask.Candidate = portrait
	refuse("candidate alongside character")
	ask.Candidate = artifact.ID{}
	output := testcheck.Must(m.alternate(t.Context(), ask))(t)
	if output == selection.Source || !output.Valid() {
		t.Fatal("missing cast alternate")
	}
	f.Made[key] = Made{File: portrait, Asked: "previous costume"}
	if _, err := f.characterPortrait(e); err == nil {
		t.Fatal("used stale cast art")
	}
	ask.Revision++
	if _, err := m.alternate(t.Context(), ask); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale revision: %v", err)
	}
}
