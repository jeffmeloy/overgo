package bookstudio

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/media"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

func TestMovieSequencePreservesSourceTakes(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	film := filmed(m)
	id := film.ID
	state := func() *State { return testcheck.Must(m.State(ctx, id))(t) }
	edit := func(shot, command string) error {
		return m.edit(id, []string{"sequence", shot}, strconv.Itoa(m.film(id).Revision), command)
	}
	before := state()
	// Split a narrated movie shot through an insert and the spoken line.
	image := m.keep(clip(t, 60, 0, 60), media.MP4MediaType)
	cuts := fmt.Sprintf(`[{"shot":"b","from":12000,"to":72000,"picture":%q}]`, image)
	testcheck.NoError(t, m.edit(id, []string{"production", "cuts"}, "null", cuts))
	lock := []string{"production", "locks"}
	for _, track := range []string{"picture", "sound", "captions"} {
		value := fmt.Sprintf(`{%q:true}`, track)
		testcheck.NoError(t, m.edit(id, lock, "null", value))
		if err := edit("b", `{"action":"trim","to":36000}`); err == nil || !strings.Contains(err.Error(), "unlock") {
			t.Fatalf("trim under %s lock: %v", track, err)
		}
		if track == "picture" {
			if err := m.edit(id, []string{"production", "cuts"}, cuts, "null"); err == nil || !strings.Contains(err.Error(), "unlock") {
				t.Fatalf("picture lock: %v", err)
			}
		}
		if track == "captions" && edit("b", `{"action":"caption","caption":"Wrong."}`) == nil {
			t.Fatal("overwrote locked caption")
		}
		testcheck.NoError(t, m.edit(id, lock, value, "null"))
	}
	if edit("b", `{"action":"split","from":36001}`) == nil || edit("b", `{"action":"slip","offset":2000}`) == nil || m.edit(id, []string{"sequence", "b"}, strconv.Itoa(before.Revision), `{"action":"split","from":36000}`) == nil {
		t.Fatal("accepted a fractional frame, an impossible slip or stale sequence")
	}
	testcheck.NoError(t, edit("b", `{"action":"split","from":36000}`))
	split := state()
	if len(split.Screens) != 4 || split.Screens[1].Samples != 36000 || split.Screens[2].Offset != 36000 || split.Screens[2].At != split.Screens[1].At+36000 || len(split.Screens[2].Pictures) != 1 || split.Screens[2].Pictures[0].Offset != 24000 || split.Screens[2].Pictures[0].To != 36000 {
		t.Fatalf("split restarted the source or insert: %+v", split.Screens)
	}
	testcheck.NoError(t, edit("c", `{"action":"move","before":"a"}`))
	testcheck.NoError(t, edit("c", `{"action":"caption","caption":"At the river."}`))
	view := state()
	parts := testcheck.Must(view.timeline())(t)
	if len(parts) != 1 || len(parts[0].shots) != 4 || parts[0].shots[0].shot.ID != "c" || !reflect.DeepEqual(before.Takes, view.Takes) || !reflect.DeepEqual(before.Keep, view.Keep) {
		t.Fatalf("wrong scene order or approvals: %+v", view.Screens)
	}
	a, b := parts[0].shots[2], parts[0].shots[3]
	// Bound the rounded delay, subtraction at the split and subtraction from the one-second line.
	const rounding = 3 * roundoff.F64
	if len(a.lines) != 1 || len(b.lines) != 1 || math.Abs(a.lines[0].runs-.4) > rounding || math.Abs(b.lines[0].from-.4) > rounding || math.Abs(b.lines[0].runs-.6) > rounding {
		t.Fatalf("narration was lost or restarted: %+v %+v", a.lines, b.lines)
	}
	testcheck.NoError(t, m.run(id, ""))
	cut := m.film(id).Cut
	home := filepath.Join(m.Folder, id)
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, filepath.Join(home, cut.Film), "", 24, 250, 32, 18))(t)
	last := view.Screens[3]
	if len(frames)*mixRate/24 != last.At+last.Samples || !strings.Contains(string(testcheck.Must(os.ReadFile(filepath.Join(home, cut.Subtitles)))(t)), "At the river.") {
		t.Fatalf("rendered %d frames for %+v", len(frames), last)
	}
}

func TestSequenceKeepsUnassignedSoundAndApprovals(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	const rate = 44100
	mix := m.keep(testcheck.Must(media.EncodeWAVPCM16(tone(2), rate))(t), media.WAVMediaType)
	f := river()
	f.Production = Production{Mode: followAudio, Recording: mix, Presenters: dialogueCast(m), Ranges: []AudioRange{{From: rate / 2, To: rate, Text: "Hold"}, {From: rate, To: rate + rate/2, Speaker: "blue"}}}
	id := m.create(f).ID
	state := func() *State { return testcheck.Must(m.State(t.Context(), id))(t) }
	testcheck.NoError(t, m.edit(id, []string{"sequence", "recording/22050"}, strconv.Itoa(state().Revision), `{"action":"caption","caption":"Silence"}`))
	s := state()
	req := OutputRequest{Revision: s.Revision, Quality: "draft", Scope: "production", Height: clipHeight}
	if _, err := s.rendition(req); err == nil || !strings.Contains(err.Error(), "approve") {
		t.Fatalf("rendered unapproved performer: %v", err)
	}
	req.Scope, req.To = "selection", rate
	r := testcheck.Must(s.rendition(req))(t)
	if len(s.Screens) != 4 || s.Output.Samples != 2*rate || len(r.sound) != 1 || r.sound[0].File != mix || r.sound[0].From != 0 || r.sound[0].To != rate || s.Screens[3].SoundOffset != 3*rate/2 {
		t.Fatalf("lost sound at unassigned edges: %+v", s.Screens)
	}
}

func TestNarrationSequenceCarriesPauses(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	f := river()
	f.Production = Production{Mode: readScript, Reading: "One. Two.", Speech: "speech", Presenter: "red", Presenters: dialogueCast(m)}
	f.fill()
	for i, l := range f.Production.scriptLines() {
		l.Kind = "narration"
		l.Pause = (i + 1) * 100
		f.Production.Directions = append(f.Production.Directions, l.LineDirection)
		testcheck.NoError(t, f.prepareLine(&l))
		file := m.keep(testcheck.Must(media.EncodeWAVPCM16(tone(float64(i+1)), 44100))(t), media.WAVMediaType)
		f.Made[l.audioKey], f.Keep[l.AudioKey] = Made{File: file, Seconds: float64(i + 1)}, file.String()
	}
	id := m.create(f).ID
	view := testcheck.Must(m.State(t.Context(), id))(t)
	a, b := view.Screens[0], view.Screens[1]
	testcheck.NoError(t, m.edit(id, []string{"sequence", b.Shot}, strconv.Itoa(view.Revision), fmt.Sprintf(`{"action":"move","before":%q}`, a.Shot)))
	view = testcheck.Must(m.State(t.Context(), id))(t)
	r := testcheck.Must(view.rendition(OutputRequest{Revision: view.Revision, Scope: "production", Height: clipHeight, Quality: "draft", Captions: true}))(t)
	if r.To != 33*mixRate/10 || len(r.sound) != 2 || r.sound[0].File != b.Sound || r.sound[1].File != a.Sound || r.sound[1].From != 22*mixRate/10 || !strings.Contains(r.words, "00:00:02,200 --> 00:00:03,200\nOne.") {
		t.Fatalf("misplaced narration or pause: %+v, %s", r.sound, r.words)
	}
}

func TestSubtitleCuesFollowWordTimes(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	const rate = 16000
	wav := testcheck.Must(media.EncodeWAVPCM16(make([]float32, rate), rate))(t)
	mix := m.keep(wav, media.WAVMediaType)
	id := m.create(Film{Script: Script{Title: "Interview"}, Production: Production{Mode: followAudio, Recording: mix}}).ID
	path := []string{"production", "ranges"}
	ranges := `[{"from":1600,"to":14400,"words":[{"from":1920,"to":3200,"text":"One"},{"from":5600,"to":8000,"text":"two"},{"from":9600,"to":13600,"text":"two."}]}]`
	if err := m.edit(id, path, "null", ranges); err != nil {
		t.Fatalf("save word times on the original recording: %v", err)
	}
	for _, bad := range []string{"1500", "3000", "8000"} {
		if m.edit(id, path, ranges, strings.Replace(ranges, "5600", bad, 1)) == nil {
			t.Fatalf("accepted invalid second word start %s", bad)
		}
	}
	replacement := make([]float32, rate)
	replacement[rate/2] = .5
	other := m.keep(testcheck.Must(media.EncodeWAVPCM16(replacement, rate))(t), media.WAVMediaType)
	if m.edit(id, []string{"production", "recording"}, strconv.Quote(mix.String()), strconv.Quote(other.String())) == nil {
		t.Fatal("the same duration let another recording inherit these words")
	}
	state := func() *State { return testcheck.Must(m.State(t.Context(), id))(t) }
	render := func(from, to int) string {
		s := state()
		r := testcheck.Must(s.rendition(OutputRequest{Revision: s.Revision, Scope: "selection", From: from, To: to, Quality: "draft", Height: clipHeight, Captions: true}))(t)
		return r.words
	}
	_, original := m.editArchive(id)
	if original["recordings/mix-1.wav"] != string(wav) || original["subtitles.srt"] != render(0, rate) {
		t.Fatal("archive changed the audio or disagrees with the render")
	}
	// Trim through the first and last words, then select across a pause.
	testcheck.NoError(t, m.edit(id, []string{"sequence", "recording/1600"}, strconv.Itoa(state().Revision), `{"action":"trim","from":800,"to":9600}`))
	_, trimmed := m.editArchive(id)
	want := "1\n00:00:00,100 --> 00:00:00,150\nOne\n\n2\n00:00:00,300 --> 00:00:00,450\ntwo\n\n3\n00:00:00,550 --> 00:00:00,650\ntwo.\n\n"
	if got := render(0, state().Output.Samples); got != want || trimmed["subtitles.srt"] != want {
		t.Fatalf("trim: render %q, archive %q", got, trimmed["subtitles.srt"])
	}
	if got := render(6400, 8800); got != "1\n00:00:00,000 --> 00:00:00,050\ntwo\n\n" {
		t.Fatalf("selection retained a removed word or filled a pause: %q", got)
	}
	testcheck.NoError(t, m.edit(id, []string{"sequence", "recording/1600"}, strconv.Itoa(state().Revision), `{"action":"split","from":4000}`))
	if got := render(0, state().Output.Samples); got != want {
		t.Fatalf("a picture split broke a continuous word into two cues: %q", got)
	}
}
