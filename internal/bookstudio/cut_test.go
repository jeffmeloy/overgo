package bookstudio

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/xml"
	"image"
	"image/color"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// filmed is the river film with takes and recordings of its own: each clip turns from black and silent to grey and loud at
// frame 12.
func filmed(m *served) *Film {
	film := river()
	film.fill()
	for i := range film.Script.Scenes {
		for n := range film.Script.Scenes[i].Shots {
			shot := &film.Script.Scenes[i].Shots[n]
			id := m.keep(clip(m.t, 60, i+n, 12), "video/mp4")
			film.Takes[shot.ID] = []Take{{Clip: id, Frames: 60}}
			film.Keep[shot.ID] = id.String()
		}
	}
	film.Made["voice/speaker"] = Made{File: m.keep(testcheck.Must(media.EncodeWAVPCM16(tone(1), 44100))(m.t), "audio/wav"), Seconds: 1}
	film.Made["line/b/2"] = film.Made["voice/speaker"]
	return m.create(film)
}

func TestTheFilmKeepsPictureAndSoundTogether(t *testing.T) {
	m := newServed(t)
	id := filmed(m).ID
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		f.Titles = true
		f.Takes["c"][0].From = 6
		return nil
	}))(t)
	testcheck.NoError(t, m.run(id, ""))
	film := m.film(id)
	home := filepath.Join(m.Folder, id)
	// A title of 77 frames before each chapter; 60 frames of each shot, 6 of them cut away once; 13 shared by two of them.
	const title, shared = 77, 13
	whole := title + 60 + 60 - shared + title + 54
	if film.Cut.Seconds != float64(whole)/24 {
		t.Errorf("the film runs %.3f seconds, want %.3f", film.Cut.Seconds, float64(whole)/24)
	}
	frames := testcheck.Must(media.DecodeVideoFileAt(context.Background(), filepath.Join(home, film.Cut.Film), "", 24, 2*whole, 32, 18))(t)
	if len(frames) != whole {
		t.Errorf("the film has %d frames, want %d", len(frames), whole)
	}
	testcheck.Must(ffmpeg(context.Background(), home, "-i", film.Cut.Film, "-ac", "1", "-ar", "2400", "-c:a", "pcm_s16le", "sound.wav"))(t)
	sound, _, err := media.DecodeAudio(context.Background(), testcheck.Must(os.ReadFile(filepath.Join(home, "sound.wav")))(t), 1<<20)
	testcheck.NoError(t, err)
	loud := func(frame int) float64 {
		sum := 0.0
		for _, v := range sound.Samples[frame*100 : (frame+1)*100] {
			sum += math.Abs(float64(v))
		}
		return sum / 100
	}
	bright := func(frame int) float64 {
		y := color.GrayModel.Convert(frames[frame].At(4, 9)).(color.Gray).Y
		return float64(y) / math.MaxUint8
	}
	// turn is the frame, of some, that rises most over the one before it.
	turn := func(of func(int) float64, from, to int) int {
		best := from
		for n := from; n < to; n++ {
			if of(n)-of(n-1) > of(best)-of(best-1) {
				best = n
			}
		}
		return best
	}
	// Each clip turns loud when it turns bright, also after a title, a dissolve and another chapter. The loudspeaker is
	// heard 0.35 seconds into its shot, while its clip is still silent.
	b, c := title+60-shared, whole-54
	for name, at := range map[string]struct{ from, to, light, sound int }{
		"a": {title + 1, b, title + 12, title + 12}, "b": {b + 1, b + 12, 0, b + 8}, "c": {c + 1, whole, c + 6, c + 6},
	} {
		light, heard := turn(bright, at.from, at.to), turn(loud, at.from, at.to)
		if at.light > 0 && light != at.light || heard < at.sound || heard > at.sound+1 {
			t.Errorf("%s turns bright at %d and loud at %d, want %d and %d", name, light, heard, at.light, at.sound)
		}
	}
	text := string(testcheck.Must(os.ReadFile(filepath.Join(home, film.Cut.Subtitles)))(t))
	if want := "2\n00:00:05,517 --> 00:00:06,517\nThe last ferry leaves at nine.\n"; !strings.Contains(text, want) || !strings.HasPrefix(text, "1\n00:00:03,208 --> 00:00:05,517\nNobody is coming back.\n") {
		t.Errorf("the subtitles are:\n%s", text)
	}
	// Changing one chapter leaves the other's file as it is, and what is of no more use is gone.
	before := testcheck.Must(filepath.Glob(filepath.Join(home, "*.mov")))(t)
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Takes["c"][0].From = 12; return nil }))(t)
	testcheck.NoError(t, m.run(id, ""))
	after := testcheck.Must(filepath.Glob(filepath.Join(home, "*")))(t)
	kept := 0
	for _, file := range before {
		if _, err := os.Stat(file); err == nil {
			kept++
		}
	}
	if len(before) != 2 || kept != 1 || len(after) != 4 {
		t.Errorf("of %v, %d are kept; the folder has %v", before, kept, after)
	}
	// A film whose file was deleted is put together again.
	testcheck.NoError(t, os.Remove(filepath.Join(home, film.Cut.Film)))
	testcheck.NoError(t, m.run(id, ""))
	testcheck.Must(os.Stat(filepath.Join(home, film.Cut.Film)))(t)
}

func TestAFilmGoesToAnEditingProgram(t *testing.T) {
	m := newServed(t)
	id := filmed(m).ID
	var archive bytes.Buffer
	testcheck.NoError(t, m.Export(context.Background(), id, &archive))
	files := map[string]string{}
	for _, file := range testcheck.Must(zip.NewReader(bytes.NewReader(archive.Bytes()), int64(archive.Len())))(t).File {
		files[file.Name] = string(testcheck.Must(io.ReadAll(testcheck.Must(file.Open())(t)))(t))
	}
	var list editList
	testcheck.NoError(t, xml.Unmarshal([]byte(files["timeline.xml"]), &list))
	if len(list.Video) != 2 || len(list.Audio) != 3 || list.Duration != 60+60-13+60 {
		t.Fatalf("the timeline is %+v", list)
	}
	second := list.Video[1].Clips[0]
	if second.Name != "b.mp4" || second.Start != 47 || second.End != 107 || second.File.Path != "clips/b.mp4" || files["clips/b.mp4"] == "" {
		t.Errorf("the shot that dissolves in is %+v", second)
	}
	if line := list.Audio[2].Clips[0]; line.Start != 55 || line.Out != 24 || files["recordings/b-1.wav"] == "" || files["subtitles.srt"] == "" {
		t.Errorf("the recorded line is %+v of %d files", line, len(files))
	}
}

func TestWatchingFindsCutsAndStops(t *testing.T) {
	t.Parallel()
	paint := func(shade func(n int, x, y int) uint8) []image.Image {
		frames := make([]image.Image, 48)
		for n := range frames {
			picture := image.NewGray(image.Rect(0, 0, 32, 18))
			for i := range picture.Pix {
				picture.Pix[i] = shade(n, i%32, i/32)
			}
			frames[n] = picture
		}
		return frames
	}
	bars := func(at, x int) uint8 { return uint8(60 + 120*((x+at)/4%2)) }
	for name, c := range map[string]struct {
		frames []image.Image
		want   string
	}{
		"slow movement": {paint(func(n, x, y int) uint8 { return uint8(60 + (x*3+n)%128) }), ""},
		"fast movement": {paint(func(n, x, _ int) uint8 { return bars(n, x) }), ""},
		"a cut": {paint(func(n, x, y int) uint8 {
			if n < 30 {
				return uint8(60 + (x*3+n)%100)
			}
			return uint8(60 + (y*9+n)%100)
		}), "jump: The picture or its light changes at once at 1.2 seconds"},
		"a light that goes out": {paint(func(n, x, _ int) uint8 {
			if n < 12 {
				return uint8(110 + (x+n)%30)
			}
			return uint8(60 + (x+n)%30)
		}), "jump: The picture or its light changes at once at 0.5 seconds"},
		"a stop": {paint(func(n, x, _ int) uint8 { return uint8(60 + (x*3+min(n, 36))%128) }), "still: The picture stands still for 0.5 of 2.0 seconds"},
	} {
		var got []string
		for _, f := range watch(c.frames) {
			got = append(got, f.Code+": "+f.Detail)
		}
		if strings.Join(got, "; ") != c.want {
			t.Errorf("%s: found %q, want %q", name, got, c.want)
		}
	}
	for heard, want := range map[string]float64{"Nobody is coming back!": 1, "body is coming": 0.5, "": 0, "is is is": 0.25} {
		if got := wordsHeard("Nobody is coming back.", heard); got != want {
			t.Errorf("%q is %.2f of the line, want %.2f", heard, got, want)
		}
	}
	// As a recogniser writes a book's words.
	for line, heard := range map[string]string{
		"He’d hardly come to-night. Mate.": "He'd hardly come tonight. Mate.", "I wish for two hundred pounds.": "I wish for £200.",
		"Two hundred pounds.": "£200", "It leaves at nine, in ten minutes.": "It leaves at 9, in 10 minutes",
		"It cost a hundred pounds.": "It cost £100.", "Two hundred and fifty pounds ten shillings.": "£250.10s",
	} {
		if got := wordsHeard(line, heard); got != 1 {
			t.Errorf("%q is heard for %.2f as %q", line, got, heard)
		}
	}
	for heard, times := range map[string]int{"Come tonight, mate.": 1, "Come tonight. Mate. Mate.": 2, "Ultimately.": 0} {
		if got := timesHeard("Mate.", heard); got != times {
			t.Errorf("a line is heard %d times in %q", got, heard)
		}
	}
	// A line that is only an amount.
	if silent, other, twice := wordsHeard("Two hundred pounds.", ""), wordsHeard("Two hundred pounds.", "Thank you."), timesHeard("Two hundred pounds.", "£200. £200."); silent != 0 || other != 0 || twice != 2 {
		t.Errorf("an amount is heard for %.2f in silence and %.2f in other words, and %d times", silent, other, twice)
	}
	if got := timesHeard("Not to-night.", "Not tonight. Not tonight."); got != 2 {
		t.Errorf("a line that is written in another way is heard %d times", got)
	}
}

func TestSubtitlesKeepTheLinesOfAShotApart(t *testing.T) {
	t.Parallel()
	got := subtitles(cues([]part{{shots: []placed{{runs: 72, says: []string{"I should hardly think that he will come.", "No."}}}, runs: 72}}))
	if want := "1\n00:00:00,000 --> 00:00:01,930\nI should hardly think that he will come.\n\n2\n00:00:01,930 --> 00:00:03,000\nNo.\n\n"; got != want {
		t.Errorf("got %q", got)
	}
}
