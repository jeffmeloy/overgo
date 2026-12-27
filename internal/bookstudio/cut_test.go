package bookstudio

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/xml"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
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

// loudness reads the sound of a file in a film's folder, and gives how loud each of its frames is.
func (m *served) loudness(film, file string) func(frame int) float64 {
	home := filepath.Join(m.Folder, film)
	testcheck.Must(ffmpeg(context.Background(), home, "-i", file, "-ac", "1", "-ar", "2400", "-c:a", "pcm_s16le", "sound.wav"))(m.t)
	sound, _, err := media.DecodeAudio(context.Background(), testcheck.Must(os.ReadFile(filepath.Join(home, "sound.wav")))(m.t), 1<<20)
	testcheck.NoError(m.t, err)
	return func(frame int) float64 {
		sum := 0.0
		for _, v := range sound.Samples[frame*100 : (frame+1)*100] {
			sum += math.Abs(float64(v))
		}
		return sum / 100
	}
}

func TestTheFilmKeepsPictureAndSoundTogether(t *testing.T) {
	t.Parallel()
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
	loud := m.loudness(id, film.Cut.Film)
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
	screens := testcheck.Must(m.State(t.Context(), id))(t).Screens
	if len(screens) != 3 || screens[0].At != title*mixRate/24 || screens[1].At != b*mixRate/24 || screens[2].At != c*mixRate/24 || screens[2].SoundOffset != 6*mixRate/24 {
		t.Fatalf("editor disagrees with the chapter titles, dissolve or trim in the cut: %+v", screens)
	}
	for name, at := range map[string]struct{ from, to, light, sound int }{
		"a": {title + 1, b, title + 12, title + 12}, "b": {b + 1, b + 12, 0, b + 8}, "c": {c + 1, whole, c + 6, c + 6},
	} {
		light, heard := turn(bright, at.from, at.to), turn(loud, at.from, at.to)
		if at.light > 0 && light != at.light || heard < at.sound || heard > at.sound+1 {
			t.Errorf("%s turns bright at %d and loud at %d, want %d and %d", name, light, heard, at.light, at.sound)
		}
	}
	// The sound dissolves with the picture. The first clip's falls evenly over the frames the two shots share, here before
	// the loudspeaker is heard; the second's, which the loudspeaker covers where it turns loud, ends with its chapter, over
	// the 14.4 frames in which the picture goes into black. Joined without the dissolve it would be 13 frames late. Each is
	// held to within what the sound falls in one frame: a dissolve that is a frame off is not told from the loudness
	// FFmpeg evens the film to, and one that is two frames off is.
	// Measure the lossless chapter before the final AAC encode too. A silent
	// denominator otherwise yields NaN and passes a difference-only check.
	chapters := testcheck.Must(film.timeline())(t)
	chapterSound := m.loudness(id, testcheck.Must(chapters[0].name())(t))
	const closing = 14.4
	ends := b + 60
	for name, at := range map[string]struct {
		frame, full int
		left, of    float64 // the frames of its fade that are left in the middle of the frame, and all of them
	}{
		"a, before the dissolve": {b - 1, b - shared, shared, shared}, "a, early in the dissolve": {b + 2, b - shared, shared - 2.5, shared},
		"a, half through the dissolve": {b + 6, b - shared, shared - 6.5, shared}, "b, half into black": {ends - 8, ends - 16, 7.5, closing},
	} {
		for stage, level := range map[string]func(int) float64{"chapter": chapterSound, "film": loud} {
			full, heard, want := level(at.full), level(at.frame), at.left/at.of
			if full == 0 || math.Abs(heard/full-want) > 1/at.of {
				t.Errorf("%s %s, frame %d level %g, frame %d level %g, want ratio %.2f", stage, name, at.frame, heard, at.full, full, want)
			}
		}
	}
	text := string(testcheck.Must(os.ReadFile(filepath.Join(home, film.Cut.Subtitles)))(t))
	if want := "2\n00:00:05,517 --> 00:00:06,517\nThe last ferry leaves at nine.\n"; !strings.Contains(text, want) || !strings.HasPrefix(text, "1\n00:00:03,208 --> 00:00:05,517\nNobody is coming back.\n") {
		t.Errorf("the subtitles are:\n%s", text)
	}
	// Changing one chapter leaves the other's file as it is, and what is of no more use is gone.
	before := testcheck.Must(filepath.Glob(filepath.Join(home, "*.mov")))(t)
	var put []os.FileInfo
	for _, file := range before {
		put = append(put, testcheck.Must(os.Stat(file))(t))
	}
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Takes["c"][0].From = 12; return nil }))(t)
	testcheck.NoError(t, m.run(id, ""))
	after := testcheck.Must(filepath.Glob(filepath.Join(home, "*")))(t)
	kept := 0
	for n, file := range before {
		// A chapter that is put together again has the same name, and is another file.
		if now, err := os.Stat(file); err == nil && os.SameFile(now, put[n]) {
			kept++
		}
	}
	if len(before) != 2 || kept != 1 || len(after) != 4 {
		t.Errorf("of %v, %d are kept; the folder has %v", before, kept, after)
	}
	// A film whose file was deleted is put together again. A torn
	// checkpoint still has the right name but no usable sample table.
	checkpoint := testcheck.Must(filepath.Glob(filepath.Join(home, "*.mov")))(t)[0]
	testcheck.NoError(t, os.Truncate(checkpoint, 16))
	testcheck.NoError(t, os.Remove(filepath.Join(home, film.Cut.Film)))
	testcheck.NoError(t, m.run(id, ""))
	testcheck.Must(media.MP4FileShape(checkpoint))(t)
	testcheck.Must(os.Stat(filepath.Join(home, film.Cut.Film)))(t)
	// The subtitles are those of the film that is there. With a line changed and no room for the new film, the change is
	// taken back: the film is the one of before it, and its subtitles had been the new ones.
	words := string(testcheck.Must(os.ReadFile(filepath.Join(home, film.Cut.Subtitles)))(t))
	testcheck.NoError(t, os.Mkdir(filepath.Join(home, "unfinished.mp4"), 0o700))
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		f.Script.Scenes[0].Shots[0].Beats[0].Line = "Somebody is coming back."
		return nil
	}))(t)
	if err := m.run(id, ""); err == nil || !strings.Contains(err.Error(), "unfinished.mp4") {
		t.Fatalf("a film is put together where there is no room for it: %v", err)
	}
	testcheck.Must(m.history(context.Background(), askHistory{Film: id}))(t)
	if now := string(testcheck.Must(os.ReadFile(filepath.Join(home, m.film(id).Cut.Subtitles)))(t)); now != words {
		t.Errorf("the subtitles of the film that stayed are now\n%s", now)
	}
}

// A shot that a person has open with a fade comes out of black within its chapter: the shot before it goes into black over
// half of the frames that the two share, and it comes out of it over the other half. Both clips are bright all through, so
// that a dissolve of the two would show no dark frame.
func TestAShotComesThroughBlack(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := filmed(m).ID
	bright := m.keep(clip(t, 60, 0, 0), "video/mp4")
	film := testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		for _, shot := range []string{"a", "b"} {
			f.Takes[shot], f.Keep[shot] = []Take{{Clip: bright, Frames: 60}}, bright.String()
		}
		f.Script.Scenes[0].Shots[1].Opens, f.Script.Scenes[0].Shots[1].Readable = ByFade, nil
		return nil
	}))(t)
	testcheck.NoError(t, m.run(id, ""))
	chapter := testcheck.Must(film.timeline())(t)[0]
	const shared = 15 // a quarter of 60, where the 1.2 seconds of a fade are 28
	frames := testcheck.Must(media.DecodeVideoFileAt(context.Background(), filepath.Join(m.Folder, id, testcheck.Must(chapter.name())(t)), "", 24, 2*chapter.runs, 32, 18))(t)
	b := chapter.shots[1].at
	if len(frames) != 120-shared || b != 60-shared {
		t.Fatalf("two shots of 60 frames that share %d are %d frames, the second from %d", shared, len(frames), b)
	}
	of := func(frame int) float64 {
		return float64(color.GrayModel.Convert(frames[frame].At(4, 9)).(color.Gray).Y) / math.MaxUint8
	}
	if before, middle, after := of(b-1), of(b+shared/2), of(b+shared); before == 0 || shared*middle > min(before, after) {
		t.Errorf("before the frames they share the picture is %.2f bright, in the middle of them %.2f, after them %.2f", before, middle, after)
	}
}

// A chapter goes into black over 0.6 seconds. Its last shot can be cut shorter than that, down to one frame, and the film is
// put together all the same: the picture and the sound then go out over the whole shot. The fade used to start before the
// shot did, which FFmpeg refuses.
func TestAChapterEndsWithAShotShorterThanItsFade(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := filmed(m).ID
	for _, cut := range []struct {
		shot     string
		from, to int
	}{{"c", 0, 1}, {"b", 0, 1}, {"b", 59, 0}, {"b", 0, 4}, {"b", 0, 14}} {
		testcheck.NoError(t, m.whole(id, cut.shot, 0, func(take *Take) { take.From, take.To = cut.from, cut.to }))
		err := m.run(id, "")
		film := m.film(id)
		frames := 0
		for _, chapter := range testcheck.Must(film.timeline())(t) {
			frames += chapter.runs
		}
		if err != nil || film.Cut == nil || film.Cut.Seconds != float64(frames)/24 {
			t.Errorf("%s is shown from frame %d to frame %d, and no film of %d frames is put together: %.300v", cut.shot, cut.from, cut.to, frames, err)
		}
	}
}

// The sound of a shot comes in evenly over the frames it has for that. Here the clips are silent or loud from their first
// frame to their last, the recorded lines are silent and nobody speaks on screen, so that nothing covers a clip, turns it
// down or brings it to the loudness of a voice. The sound is that of the chapter's own file: the film's loudness is evened
// out after it, which raises what follows a silence.
func TestTheSoundOfAShotComesInEvenly(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := filmed(m).ID
	silent, loud := m.keep(clip(t, 60, 0, 60), "video/mp4"), m.keep(clip(t, 60, 0, 0), "video/mp4")
	unheard := Made{File: m.keep(testcheck.Must(media.EncodeWAVPCM16(make([]float32, 44100), 44100))(t), "audio/wav"), Seconds: 1}
	// heard gives a another clip, shown from one of its frames on, before b's loud one, and puts the film together. It gives
	// how loud a frame of the first chapter is, of what the chapter is 20 frames into b, and where b starts.
	heard := func(a artifact.ID, from int) (func(frame int) float64, int) {
		film := testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
			for shot, take := range map[string]Take{"a": {Clip: a, Frames: 60, From: from}, "b": {Clip: loud, Frames: 60}} {
				f.Takes[shot], f.Keep[shot] = []Take{take}, take.Clip.String()
			}
			f.Made["voice/speaker"], f.Made["line/b/2"], f.Script.Scenes[0].Shots[0].Beats[0].Line = unheard, unheard, ""
			return nil
		}))(t)
		testcheck.NoError(t, m.run(id, ""))
		chapter := testcheck.Must(film.timeline())(t)[0]
		sound, b := m.loudness(id, testcheck.Must(chapter.name())(t)), chapter.shots[1].at
		return func(frame int) float64 { return sound(frame) / sound(b+20) }, b
	}
	// After a silent shot, the second shot's sound dissolves in with its picture, over the 13 frames the two share. A
	// chapter's first shot that is shorter than the 0.6 seconds a chapter comes out of black in, here of 4 frames, comes in
	// over its own length. Each is held to within what the sound rises in one frame.
	const shared, short = 13, 4
	second, b := heard(silent, 0)
	first, _ := heard(loud, 60-short)
	for name, at := range map[string]struct {
		level  func(frame int) float64
		frame  int
		in, of float64 // the frames of its fade that have passed in the middle of the frame, and all of them
	}{
		"b, early in the dissolve": {second, b + 2, 2.5, shared}, "b, half through the dissolve": {second, b + 6, 6.5, shared},
		"b, late in the dissolve": {second, b + 10, 10.5, shared}, "a first shot of 4 frames, in its third": {first, 2, 2.5, short},
	} {
		if got, want := at.level(at.frame), at.in/at.of; math.Abs(got-want) > 1/at.of {
			t.Errorf("%s, at frame %d, the sound is %.2f of what it is after the fade, want %.2f", name, at.frame, got, want)
		}
	}
}

func (m *served) editArchive(id string) (editList, map[string]string) {
	t := m.t
	t.Helper()
	var archive bytes.Buffer
	testcheck.NoError(t, m.Export(context.Background(), id, &archive, nil))
	files := map[string]string{}
	for _, file := range testcheck.Must(zip.NewReader(bytes.NewReader(archive.Bytes()), int64(archive.Len())))(t).File {
		files[file.Name] = string(testcheck.Must(io.ReadAll(testcheck.Must(file.Open())(t)))(t))
	}
	var list editList
	testcheck.NoError(t, xml.Unmarshal([]byte(files["timeline.xml"]), &list))
	return list, files
}

func TestAFilmGoesToAnEditingProgram(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	list, files := m.editArchive(filmed(m).ID)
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

// lost is a store that no longer holds one of its files.
type lost struct {
	Store
	file artifact.ID
}

func (l lost) OpenContent(ctx context.Context, id artifact.ID) (artifact.Descriptor, io.Reader, bool, error) {
	if id == l.file {
		return artifact.Descriptor{}, nil, false, nil
	}
	return l.Store.OpenContent(ctx, id)
}

func TestAFileTheStoreDoesNotHoldIsNamed(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := filmed(m).ID
	film, held := m.film(id), m.Store
	for name, file := range map[string]artifact.ID{"a recording": film.Made["line/b/2"].File, "a clip": film.Takes["a"][0].Clip} {
		m.Store = lost{held, file}
		if err := m.run(id, ""); err == nil || !strings.Contains(err.Error(), "film: Crossing: the store has no longer "+file.String()) || m.film(id).Cut != nil {
			t.Errorf("without %s the film is put together: %v", name, err)
		}
		if err := m.Export(context.Background(), id, io.Discard, nil); err == nil || !strings.Contains(err.Error(), file.String()) {
			t.Errorf("without %s the film is exported: %v", name, err)
		}
	}
	// A film is not kept with a file that the store never held.
	m.Store = held
	never := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("never kept")))(t)
	for name, change := range map[string]func(f *Film){
		"a recording": func(f *Film) { f.Made["line/b/2"] = Made{File: never, Seconds: 1} }, "a clip": func(f *Film) { f.Takes["a"][0].Clip = never },
	} {
		if _, err := m.Change(context.Background(), id, func(f *Film) error { change(f); return nil }); err == nil || !strings.Contains(err.Error(), never.String()) {
			t.Errorf("a film is kept with %s that the store never held: %v", name, err)
		}
	}
	if now := m.film(id); now.Revision != film.Revision {
		t.Errorf("the film is changed: revision %d, was %d", now.Revision, film.Revision)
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

// A flash and a one-sample pulse start together at frame 30. Each continued
// shot repeats 22 frames, so consecutive joins should advance by exactly 34.
func TestContinuationHoldsSoundAndPicture(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx, dir := t.Context(), t.TempDir()
	testcheck.Must(ffmpeg(ctx, dir, "-f", "lavfi", "-i", "color=black:s=224x128:r=24,drawbox=c=white:t=fill:enable='eq(n,30)'",
		"-f", "lavfi", "-i", "aevalsrc='eq(n,60000)':s=48000", "-t", "2.333333333", "-c:v", "libx264", "-c:a", "pcm_s16le", "input.mov"))(t)
	id := m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, "input.mov")))(t), "video/mp4")
	var p part
	for i := range 3 {
		take := Take{Clip: id, Frames: 56}
		if i > 0 {
			take.From = limitsNow().HeldFrames.count()
		}
		from, runs := take.shown()
		p.shots = append(p.shots, placed{shot: &Shot{}, clip: id, at: p.runs, from: from, runs: runs})
		p.runs += runs
	}
	file := filepath.Join(dir, "output.mov")
	testcheck.NoError(t, m.assemble(ctx, p, file))
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, file, "", 24, 150, 32, 18))(t)
	testcheck.Must(ffmpeg(ctx, dir, "-i", file, "-map", "0:a", "-ac", "1", "-f", "s16le", "audio.pcm"))(t)
	sound := testcheck.Must(os.ReadFile(filepath.Join(dir, "audio.pcm")))(t)
	const whole = 56 + 2*34
	if len(frames) != whole || len(sound) != whole*2000*2 {
		t.Fatalf("got %d frames and %d samples", len(frames), len(sound)/2)
	}
	for i, f := range frames {
		flash := color.GrayModel.Convert(f.At(4, 9)).(color.Gray).Y > 128
		want := i == 30 || i == 64 || i == 98
		if flash != want {
			t.Fatalf("flash at frame %d = %t", i, flash)
		}
		for j := range 2000 {
			k := (i*2000 + j) * 2
			if pulse := sound[k+1] != 0; pulse != (want && j == 0) {
				t.Fatalf("pulse at frame %d sample %d = %t", i, j, pulse)
			}
		}
	}
}

// Eight seconds end on both a video frame and an AAC packet boundary.
// The take sounds at 500 Hz and the recorded line at 441 Hz, so the
// background can be measured even while the voice dominates the mix.
func TestExportedMixMeetsItsTargets(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const frames = 8 * 24
	f := Film{ID: "delivery", Script: Script{Title: "Delivery"}}
	voice := m.keep(testcheck.Must(media.EncodeWAVPCM16(tone(2), 44100))(t), "audio/wav")
	p := part{size: Resolution{Width: clipWidth, Height: clipHeight}, runs: frames, shots: []placed{{
		shot: &Shot{ID: "a", Opens: ByCut}, clip: m.keep(clip(t, frames, 1, 0), media.MP4MediaType), runs: frames,
		lines: []placedLine{{recording: voice, at: 2, runs: 2, line: "A line.", effect: "close"}},
	}}}
	cut := testcheck.Must(m.cut(ctx, &f, []part{p}))(t)
	home := filepath.Join(m.Folder, f.ID)
	chapter := testcheck.Must(p.name())(t)
	p.shots[0].lines = nil
	control, _, err := m.chapter(ctx, home, p)
	testcheck.NoError(t, err)
	read := func(file string) []byte { return testcheck.Must(os.ReadFile(filepath.Join(home, file)))(t) }
	shape := testcheck.Must(media.MP4FileShape(filepath.Join(home, cut.Film)))(t)
	if shape.Frames != frames || shape.FPS != 24 || shape.Width != clipWidth || shape.Height != clipHeight {
		t.Fatalf("delivered video %+v", shape)
	}
	log := testcheck.Must(ffmpeg(ctx, home, "-i", cut.Film, "-map", "0:a:0", "-af", "ebur128=peak=true", "-c:a", "pcm_s16le", "mix.wav", "-map", "0:s:0", "-c:s", "srt", "embedded.srt"))(t)
	for _, file := range []string{cut.Subtitles, "embedded.srt"} {
		if got := strings.TrimSpace(string(read(file))); got != "1\n00:00:02,000 --> 00:00:04,000\nA line." {
			t.Errorf("%s: %q", file, got)
		}
	}

	var bounds struct {
		Loudness   limit `json:"loudness_lu"`
		Background limit `json:"background_fraction"`
		Recovery   limit `json:"recovery_db"`
		Leakage    limit `json:"leakage_fraction"`
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("testdata/delivery.json", &bounds))
	now := limitsNow()
	check := func(log string, wantLevel, wantPeak bool) {
		t.Helper()
		_, summary, _ := strings.Cut(log, "Summary:")
		readDB := func(label string) float64 {
			_, s, _ := strings.Cut(summary, label)
			var db float64
			if _, err := fmt.Sscan(s, &db); err != nil {
				t.Fatalf("missing %q in %s: %v", label, summary, err)
			}
			return db
		}
		level, peak := readDB(" I:"), readDB(" Peak:")
		t.Logf("%.1f LUFS, %.1f dBTP", level, peak)
		if (math.Abs(level-now.Loudness.Value) <= bounds.Loudness.Value) != wantLevel || (peak <= now.LoudestPeak.Value) != wantPeak {
			t.Errorf("measured %.1f LUFS and %.1f dBTP, targets %g and <=%g", level, peak, now.Loudness.Value, now.LoudestPeak.Value)
		}
	}
	check(log, true, true)
	f.ID = "silent"
	p.shots[0].clip = m.keep(clip(t, 24, 0, 24), media.MP4MediaType)
	p.runs, p.shots[0].runs = 24, 24
	silent := testcheck.Must(m.cut(ctx, &f, []part{p}))(t)
	check(testcheck.Must(ffmpeg(ctx, filepath.Join(m.Folder, f.ID), "-i", silent.Film, "-map", "0:a", "-af", "ebur128=peak=true", "-f", "null", "-"))(t), false, true)
	check(testcheck.Must(ffmpeg(ctx, home, "-i", "mix.wav", "-af", "volume=100,aformat=sample_fmts=s16,ebur128=peak=true", "-f", "null", "-"))(t), false, false)

	// Project one whole second onto each frequency. Compare the same
	// windows with and without narration, cancelling overall export gain.
	measure := func(file string) func(int, int) float64 {
		if file != "mix.wav" {
			testcheck.Must(ffmpeg(ctx, home, "-i", file, "-map", "0:a:0", "-c:a", "pcm_s16le", "chapter.wav"))(t)
			file = "chapter.wav"
		}
		audio, _, err := media.DecodeAudio(ctx, read(file), 1<<20)
		testcheck.NoError(t, err)
		if audio.Format.SampleRate != mixRate || audio.Format.Channels != 2 || len(audio.Samples) != 8*mixRate*2 {
			t.Fatalf("%s: %+v with %d samples", file, audio.Format, len(audio.Samples))
		}
		return func(second, hz int) float64 {
			var x, y float64
			for i := range mixRate {
				n := 2 * (second*mixRate + i)
				sample := float64(audio.Samples[n] + audio.Samples[n+1])
				s, c := math.Sincos(2 * math.Pi * float64(i*hz) / mixRate)
				x += sample * c
				y += sample * s
			}
			return math.Hypot(x, y) / mixRate
		}
	}
	plain := measure(control)
	for _, file := range []string{chapter, "mix.wav"} {
		level := measure(file)
		background := func(at int) float64 { return level(at, 500) / plain(at, 500) }
		during, after := background(3)/background(1), background(5)/background(1)
		t.Logf("%s: background during %.3f, after %.3f, speech %.3f", file, during, after, level(3, 441))
		// Require at least a halving under speech, recovery within 1 dB
		// and a clear voice confined to the subtitle interval.
		if !(during > 0 && during < bounds.Background.Value && math.Abs(20*math.Log10(after)) < bounds.Recovery.Value &&
			level(3, 441) > level(3, 500) && max(level(1, 441), level(5, 441)) < level(3, 441)*bounds.Leakage.Value) {
			t.Errorf("%s: missing speech, ducking or recovery", file)
		}
	}
}
