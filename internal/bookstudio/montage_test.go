package bookstudio

import (
	"image/color"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestMovieCutawayKeepsTheSound(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	film := filmed(m)
	dark := m.keep(clip(t, 60, 0, 60), "video/mp4")
	testcheck.Must(m.Change(t.Context(), film.ID, func(f *Film) error {
		f.Production.Cuts = []PictureCut{{Shot: "a", From: mixRate, To: mixRate * 3 / 2, Picture: dark, Inset: 50}}
		return nil
	}))(t)
	testcheck.NoError(t, m.run(film.ID, ""))
	film = m.film(film.ID)
	frames := testcheck.Must(media.DecodeVideoFileAt(t.Context(), filepath.Join(m.Folder, film.ID, film.Cut.Film), "", 24, 200, 32, 18))(t)
	y := func(i, x, z int) uint8 { return color.GrayModel.Convert(frames[i].At(x, z)).(color.Gray).Y }
	loud := m.loudness(film.ID, film.Cut.Film)
	if !(y(30, 4, 4) < y(20, 4, 4) && y(30, 4, 4) < y(39, 4, 4) && y(30, 4, 4) < y(30, 24, 13) && loud(30) > loud(4)) {
		t.Fatalf("picture before, behind speaker, inset, after %d %d %d %d, sound %g vs %g", y(20, 4, 4), y(30, 4, 4), y(30, 24, 13), y(39, 4, 4), loud(30), loud(4))
	}
}

func BenchmarkTimelinePictures(b *testing.B) {
	screens := make([]Screen, 10000)
	var cuts []PictureCut
	for i := range screens {
		key := strconv.Itoa(i)
		screens[i] = Screen{Shot: key, Samples: mixRate}
		if i%10 == 0 {
			cuts = append(cuts, PictureCut{Shot: key, To: mixRate / 2})
		}
	}
	b.ReportAllocs()
	for b.Loop() {
		for i := range screens {
			screens[i].Pictures = screens[i].Pictures[:0]
		}
		attachPictures(screens, cuts)
	}
}
