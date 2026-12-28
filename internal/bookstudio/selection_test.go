package bookstudio

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"slices"
	"testing"

	"overgo/internal/artifact"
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

func TestSelectionRasterLayer(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	keep := func(pic image.Image) artifact.ID {
		return m.keep(testcheck.Must(pngPicture(pic))(t), media.PNGMediaType)
	}
	layer := image.NewGray(image.Rect(0, 0, 8, 4))
	layer.SetGray(0, 0, color.Gray{Y: 80})
	layer.SetGray(1, 0, color.Gray{Y: 255})
	mask := keep(layer)
	source := image.NewNRGBA(layer.Rect)
	source.SetNRGBA(1, 0, color.NRGBA{R: 255, A: 255})
	id := keep(source)
	film := m.create(river())
	path := []string{"production", "selections"}
	selection := func(layer artifact.ID) string {
		return fmt.Sprintf(`[{"source":%q,"label":"Sign","still":true,"from":0,"to":1,"raster":%q,"keys":[{"at":0}]}]`, id, layer)
	}
	for _, bad := range []artifact.ID{id, keep(image.NewGray(image.Rect(0, 0, 8, 3))), keep(image.NewGray(layer.Rect))} {
		if err := m.edit(film.ID, path, "null", selection(bad)); err == nil {
			t.Errorf("accepted invalid mask %s", bad)
		}
	}
	testcheck.NoError(t, m.edit(film.ID, path, "null", selection(mask)))
	saved := m.film(film.ID)
	if !slices.Contains(saved.files(), mask) {
		t.Fatal("saved mask is unreachable")
	}
	s := saved.Production.Selections[0]
	s.Inverted = true
	s.Keys[0].Strokes = []MaskStroke{
		{Tool: "erase", Width: .25, Points: []MaskPoint{{1.5 / 8, .5 / 4}}},
		{Tool: "paint", Width: .25, Points: []MaskPoint{{2.5 / 8, .5 / 4}}},
	}
	testcheck.NoError(t, s.check())
	got := testcheck.Must(m.selectionMask(ctx, s, 0, 8, 4))(t)
	if !slices.Equal(got.Pix[:4], []byte{175, 255, 0, 255}) {
		t.Fatalf("raster, strokes, invert: %v", got.Pix)
	}
}

func TestSelectionPolygonEllipseGrowAndShrink(t *testing.T) {
	t.Parallel()
	fold := MaskStroke{Tool: "polygon", Points: []MaskPoint{{0, 0}, {1, 1}, {0, 1}, {1, 0}}}
	hole := MaskStroke{Tool: "ellipse", Subtract: true, Points: []MaskPoint{{.25, 0}, {.75, .5}}}
	s := TrackedSelection{Still: true, To: 1, Keys: []MaskKeyframe{{Strokes: []MaskStroke{fold, hole}}}}
	testcheck.NoError(t, s.check())
	// Two triangles touch in the middle. The ellipse cuts only the top lobe.
	a := s.MaskAt(0, 16, 16)
	for _, p := range []struct {
		x, y int
		want byte
	}{{3, 1, 255}, {5, 0, 255}, {7, 3, 0}, {12, 7, 0}, {7, 12, 255}, {7, 8, 255}, {8, 8, 0}} {
		if got := a.AlphaAt(p.x, p.y).A; got != p.want {
			t.Errorf("at %d,%d got %d want %d", p.x, p.y, got, p.want)
		}
	}
	s.Inverted = true
	for i, v := range s.MaskAt(0, 16, 16).Pix {
		if v != 255-a.Pix[i] {
			t.Fatalf("complement differs at %d", i)
		}
	}
	for _, bad := range []TrackedSelection{
		{To: 1, Keys: s.Keys},
		{To: 1, Keys: []MaskKeyframe{{Strokes: selectionBox(0, 1, 1)(0)}}, Grow: -1},
		{Still: true, To: 1, Keys: []MaskKeyframe{{Strokes: []MaskStroke{hole}}}},
		{Still: true, To: 1, Keys: []MaskKeyframe{{Strokes: []MaskStroke{{Tool: "polygon", Points: fold.Points[:2]}}}}},
		{Still: true, To: 1, Keys: []MaskKeyframe{{Strokes: []MaskStroke{{Tool: "ellipse", Points: fold.Points[1:3]}}}}},
	} {
		if bad.check() == nil {
			t.Errorf("accepted invalid mask %+v", bad)
		}
	}
	// Compare every pixel to the direct square neighbourhood, including
	// partial coverage, windows larger than an axis and clipped edges.
	for _, size := range []image.Point{{1, 7}, {9, 1}, {13, 8}} {
		src := image.NewAlpha(image.Rectangle{Max: size})
		for i := range src.Pix {
			src.Pix[i] = byte(i*i + 17*i)
		}
		for _, grow := range []int{-9, -3, -1, 1, 3, 9} {
			got := image.NewAlpha(src.Rect)
			copy(got.Pix, src.Pix)
			TrackedSelection{Grow: grow}.finishMask(got)
			r := max(grow, -grow)
			for y := range size.Y {
				for x := range size.X {
					want := src.AlphaAt(x, y).A
					for j := max(y-r, 0); j <= min(size.Y-1, y+r); j++ {
						for i := max(x-r, 0); i <= min(size.X-1, x+r); i++ {
							v := src.AlphaAt(i, j).A
							if grow > 0 {
								want = max(want, v)
							} else {
								want = min(want, v)
							}
						}
					}
					if got.AlphaAt(x, y).A != want {
						t.Fatalf("%v grow %d at %d,%d got %d want %d", size, grow, x, y, got.AlphaAt(x, y).A, want)
					}
				}
			}
		}
	}
}

func TestDepthBandSelection(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	calls := 0
	m.StillDepth = func(pic image.Image) ([]float32, error) {
		calls++
		return []float32{
			0, 2, 3, 0, 2,
			2, 1, 2, 0, 1,
			0, 0, 0, 3, 3,
		}, nil
	}
	src := m.keep(testcheck.Must(pngPicture(image.NewGray(image.Rect(0, 0, 5, 3))))(t), media.PNGMediaType)
	q := askDepthMask{Source: src, Start: MaskPoint{.25, .5}, End: MaskPoint{.5, .1}}
	mask := func(want []byte) {
		t.Helper()
		result := testcheck.Must(m.depthMask(t.Context(), q))(t)
		high := float32(3)
		if q.High != nil {
			high = *q.High
		}
		if result.Min != 0 || result.Max != 3 || result.Low != 1 || result.High != high {
			t.Fatalf("wrong depth limits %+v", result)
		}
		raster := testcheck.Must(m.readPicture(t.Context(), result.Raster))(t).(*image.Gray)
		if !bytes.Equal(raster.Pix, want) {
			t.Fatalf("got %v want %v", raster.Pix, want)
		}
	}
	// The other island touches diagonally and wraps around a row boundary.
	full := []byte{0, 255, 255, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0}
	mask(full)
	q.Start, q.End = q.End, q.Start
	mask(full)
	lo, hi := float32(1), float32(2)
	q.Low, q.High = &lo, &hi
	mask([]byte{0, 255, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0})
	hi, lo = 0, 0
	if _, err := m.depthMask(t.Context(), q); err == nil {
		t.Error("picked an island outside the drag")
	}
	if calls != 1 {
		t.Errorf("model ran %d times on the same picture", calls)
	}
	q.Start.X = -1
	if _, err := m.depthMask(t.Context(), q); err == nil {
		t.Error("accepted drag outside picture")
	}
}
