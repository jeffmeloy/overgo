package bookstudio

import (
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestWardrobeFollowsTheBoxBehindAnArm(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	panel := image.NewNRGBA(image.Rect(0, 0, 32, 32))
	draw.Draw(panel, panel.Rect, image.NewUniform(color.NRGBA{B: 230, A: 255}), image.Point{}, draw.Src)
	draw.Draw(panel, image.Rect(0, 0, 16, 32), image.NewUniform(color.NRGBA{R: 230, A: 255}), image.Point{}, draw.Src)
	draw.Draw(panel, image.Rect(12, 0, 20, 8), image.Transparent, image.Point{}, draw.Src)
	garment := m.keep(testcheck.Must(pngPicture(panel))(t), media.PNGMediaType)
	const count = 12
	source := clip(t, count, 30, 0)
	box := selectionBox(0, .5, 1)
	track := TrackedSelection{Source: m.keep(source, media.MP4MediaType), To: 1, Keys: []MaskKeyframe{
		{Strokes: box(0)}, {At: 4. / count, Strokes: append(box(.25), MaskStroke{Tool: "erase", Width: .25, Points: []MaskPoint{{.375, 0}, {.375, 1}}})},
		{At: 6. / count, Occluded: true}, {At: 9. / count, Strokes: box(.5)},
	}}
	between := TrackedSelection{Source: m.keep(clip(t, count, 35, 0), media.MP4MediaType), From: .01, To: .02, Keys: []MaskKeyframe{{At: .01, Strokes: box(0)}}}
	f := river()
	f.Production.Selections = []TrackedSelection{track, between}
	film := m.create(f)
	op := testcheck.Must(OperationNamed("alternate"))(t)
	edit := map[string]any{"garment": garment}
	ask := map[string]any{"source": track.Source, "film": film.ID, "revision": film.Revision, "wardrobe": edit}
	send := func() (any, error) { return op.Do(t.Context(), m.Studio, testcheck.Must(json.Marshal(ask))(t)) }
	out := testcheck.Must(send())(t)
	data, _, err := m.file(t.Context(), out.(artifact.ID))
	testcheck.NoError(t, err)
	decode := func(data []byte) []image.Image {
		return testcheck.Must(media.DecodeEncodedVideo(t.Context(), data, "", 24, count))(t)
	}
	before, after := decode(source), decode(data)
	if len(after) != count {
		t.Fatalf("got %d frames", len(after))
	}
	for n, img := range after {
		left := min(n, 4) * 14
		if n >= 9 {
			left = 112
		}
		for _, pt := range []image.Point{{X: left + 28, Y: 64}, {X: left + 84, Y: 64}, {X: left + 56, Y: 12}} {
			c := color.NRGBAModel.Convert(img.At(pt.X, pt.Y)).(color.NRGBA)
			switch {
			case pt.Y == 12 || n >= 6 && n < 9 || n >= 4 && n < 6 && pt.X == left+28:
				if c != color.NRGBAModel.Convert(before[n].At(pt.X, pt.Y)) {
					t.Fatalf("frame %d covered the neckline, arm or hidden shirt at %v", n, pt)
				}
			case pt.X == left+28:
				if int(c.R) <= 2*int(c.B) {
					t.Fatalf("frame %d lost red panel %v", n, c)
				}
			default:
				if int(c.B) <= 2*int(c.R) {
					t.Fatalf("frame %d lost blue panel %v", n, c)
				}
			}
		}
	}
	refuse := func(what string) {
		t.Helper()
		if _, err := send(); err == nil {
			t.Errorf("accepted %s", what)
		}
	}
	ask["candidate"] = garment
	refuse("two edits")
	delete(ask, "candidate")
	ask["source"] = between.Source
	refuse("selection between frames")
	ask["source"] = track.Source
	edit["garment"] = track.Source
	refuse("movie as a garment")
	clear(panel.Pix)
	edit["garment"] = m.keep(testcheck.Must(pngPicture(panel))(t), media.PNGMediaType)
	refuse("fully transparent garment")
	edit["garment"] = garment
	crossed := []MaskPoint{{0, 0}, {1, 1}, {1, 0}, {0, 1}}
	edit["fit"] = [][]MaskPoint{crossed, crossed, crossed}
	refuse("folded corners")
	edit["fit"] = [][]MaskPoint{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}}
	refuse("missing poses")
}
