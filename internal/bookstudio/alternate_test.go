package bookstudio

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestAlternateKeepsTheUnselectedPictureAndSound(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const frames = 24
	a, b := clip(t, frames, 0, frames), clip(t, frames, 55, 0)
	box := []MaskStroke{{Tool: "box", Points: []MaskPoint{{0, 0}, {.5, 1}}}}
	source := m.keep(a, media.MP4MediaType)
	mov := TrackedSelection{Source: source, Label: "Sleeve", From: .25, To: .875, Keys: []MaskKeyframe{
		{At: .25, Strokes: box}, {At: .5, Occluded: true}, {At: .75, Strokes: box},
	}}
	still := func(c color.Color) artifact.ID {
		img := image.NewRGBA(image.Rect(0, 0, 2, 1))
		img.Set(0, 0, c)
		img.Set(1, 0, c)
		var data bytes.Buffer
		testcheck.NoError(t, png.Encode(&data, img))
		return m.keep(data.Bytes(), media.PNGMediaType)
	}
	photo := TrackedSelection{Source: still(color.Black), Label: "Card", Still: true, To: 1, Keys: []MaskKeyframe{{Strokes: box}}}
	f := river()
	f.Production.Selections = []TrackedSelection{mov, photo}
	film := m.create(f)
	preview := func(s TrackedSelection, candidate artifact.ID, background bool) []byte {
		t.Helper()
		id := testcheck.Must(m.alternate(ctx, askAlternate{Film: film.ID, Revision: film.Revision, Source: s.Source, Candidate: candidate, Background: background, Hold: !candidate.Valid()}))(t)
		data, _, err := m.file(ctx, id)
		testcheck.NoError(t, err)
		return data
	}
	card := testcheck.Must(png.Decode(bytes.NewReader(preview(photo, still(color.White), false))))(t)
	if color.GrayModel.Convert(card.At(0, 0)) != (color.Gray{Y: 255}) || color.GrayModel.Convert(card.At(1, 0)) != (color.Gray{}) {
		t.Fatal("the still lost the selection boundary")
	}
	candidate := m.keep(b, media.MP4MediaType)
	got := preview(mov, candidate, false)
	held := preview(mov, artifact.ID{}, false)
	decode := func(data []byte) []image.Image {
		return testcheck.Must(media.DecodeEncodedVideo(ctx, data, "", frames, frames))(t)
	}
	base, edit, out, background := decode(a), decode(b), decode(got), decode(preview(mov, candidate, true))
	pause := decode(held)
	if len(out) != frames || len(background) != frames || len(pause) != frames {
		t.Fatalf("got %d subject, %d background and %d held frames", len(out), len(background), len(pause))
	}
	for i, img := range out {
		for y := range clipHeight {
			for x := range clipWidth {
				want, behind := base[i], base[i]
				visible := i >= 6 && i < 12 || i >= 18 && i < 21
				if (!visible || i == 6 || x >= clipWidth/2) && pause[i].At(x, y) != base[i].At(x, y) {
					t.Fatalf("hold changed protected pixel at frame %d (%d,%d)", i, x, y)
				}
				if visible {
					if x < clipWidth/2 {
						want = edit[i]
					} else {
						behind = edit[i]
					}
				}
				if background[i].At(x, y) != behind.At(x, y) {
					t.Fatalf("wrong background at frame %d (%d,%d)", i, x, y)
				}
				if img.At(x, y) != want.At(x, y) {
					t.Fatalf("frame %d at %d,%d got %v want %v", i, x, y, img.At(x, y), want.At(x, y))
				}
			}
		}
	}
	sound := func(data []byte) []byte {
		dir := t.TempDir()
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "clip.mp4"), data, 0600))
		testcheck.Must(ffmpeg(ctx, dir, "-i", "clip.mp4", "-map", "0:a", "-c:a", "copy", "-f", "adts", "sound.aac"))(t)
		return testcheck.Must(os.ReadFile(filepath.Join(dir, "sound.aac")))(t)
	}
	original := sound(a)
	if !bytes.Equal(original, sound(got)) || !bytes.Equal(original, sound(held)) || m.film(film.ID).Revision != film.Revision {
		t.Fatal("a preview changed the soundtrack or the project")
	}
}
