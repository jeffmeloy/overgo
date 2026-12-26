package bookstudio

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// A chaptered book arrives in two attachment-sized pieces, then another
// recording starts. A selection can straddle that file boundary.
func TestRecordedBookChaptersAndNativeSelection(t *testing.T) {
	// Serial: newServed locates FFmpeg relative to its own data root.
	m := newServed(t)
	dir := t.TempDir()
	const metadata = ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/44100\nSTART=0\nEND=22050\ntitle=First\n[CHAPTER]\nTIMEBASE=1/44100\nSTART=22050\nEND=44100\ntitle=Second\n"
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "titles"), []byte(metadata), 0600))
	testcheck.Must(ffmpeg(t.Context(), dir, "-f", "lavfi", "-i", "sine=d=1:r=44100", "-i", "titles", "-map_metadata", "1", "-map_chapters", "1", "-c:a", "alac", "-f", "mp4", "book.m4b"))(t)
	book := testcheck.Must(os.ReadFile(filepath.Join(dir, "book.m4b")))(t)
	a, b := m.keep(book[:len(book)/2], "audio/mp4"), m.keep(book[len(book)/2:], "audio/mp4")
	end := m.keep(testcheck.Must(media.EncodeWAVPCM16([]float32{0.5, -0.5, 0}, 44100))(t), media.WAVMediaType)
	asked := fmt.Sprintf(`{"title":"River","production":{"mode":"avatar-audio","presenters":[{"id":"reader","layout":"full","framing":"headshot"}],"presenter":"reader","recording":%q,"sources":[{"title":"Book","parts":[%q,%q]},{"title":"End","parts":[%q]}],"preview":{"from":0.99995,"to":1.00005}}}`, a, a, b, end)
	testcheck.Must(m.do("create", json.RawMessage(asked)))(t)
	var track struct {
		Samples  int
		Chapters []struct {
			At    int
			Title string
		}
		Mix []struct{ File artifact.ID }
	}
	testcheck.NoError(t, json.Unmarshal([]byte(testcheck.Must(m.do("film", askPart{Film: "river", At: []string{"soundtrack"}}))(t)), &track))
	if track.Samples != 44103 || len(track.Chapters) != 3 || track.Chapters[0].Title != "First" || track.Chapters[1].At != 22050 || track.Chapters[1].Title != "Second" || track.Chapters[2].At != 44100 || len(track.Mix) != 2 {
		t.Fatalf("chapter clock: %+v", track)
	}
	for _, wrong := range []string{`[{"from":0,"to":44104}]`, `[{"from":4,"to":4}]`, `[{"from":0,"to":4},{"from":3,"to":7}]`, `[{"from":2,"to":3,"speaker":"missing"}]`} {
		if err := m.edit("river", []string{"production", "ranges"}, "null", wrong); err == nil {
			t.Fatalf("accepted %s", wrong)
		}
	}
	if err := m.edit("river", []string{"production", "stem"}, "null", fmt.Sprintf(`[{"title":"short","parts":[%q]}]`, end)); err == nil {
		t.Fatal("accepted a stem shorter than the original mix")
	}
	decode := func(id artifact.ID) []float32 {
		data, _, err := m.file(t.Context(), id)
		testcheck.NoError(t, err)
		audio, _, err := media.DecodeAudio(t.Context(), data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		return audio.Samples
	}
	testcheck.Must(m.do("make", askMake{Film: "river", Preview: m.film("river").Revision, Until: Reading}))(t)
	progress := Progress{Running: true}
	for progress.Running {
		progress = testcheck.Must(m.Progress(t.Context(), "river", progress.Lines))(t)
	}
	if progress.Left != "" {
		t.Fatal(progress.Left)
	}
	state := testcheck.Must(m.State(t.Context(), "river"))(t)
	if !slices.Equal(decode(state.Preview.Audio), append(decode(track.Mix[0].File)[44098:], 0.5, -0.5)) {
		t.Fatal("selection did not cross the files on the source sample clock")
	}
}

// A long guide repeats the same samples under the held frames. Neither the
// original mix nor the displayed section includes that overlap a second time.
func TestRecordedSpeechCarriesItsOwnOpening(t *testing.T) {
	m := smallScreen(t)
	const rate = 44100
	l := limitsNow()
	quiet := (l.LongestClipFrames.count() - l.ClipFramesStep.count()) * rate / l.FramesPerSecond.count()
	pcm := tone(21)
	clear(pcm[quiet-rate/8 : quiet+rate/8])
	mix := m.keep(testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t), media.WAVMediaType)
	portrait := m.keep([]byte("portrait"), media.PNGMediaType)
	f := river()
	f.Production = Production{Mode: followAudio, Avatar: "avatar", Recording: mix, Presenters: []Presenter{{ID: "a", Portrait: portrait, LikenessConsent: true, Framing: "headshot", Layout: "full"}}, Ranges: []AudioRange{{From: 0, To: len(pcm), Speaker: "a"}}}
	f.Production.Ranges[0].Performance.Cues = []PerformanceCue{
		{From: quiet - rate/2, To: quiet + rate/2, Gaze: "up"},
		{From: quiet + rate, To: quiet + 2*rate, Gesture: "wave"},
	}
	id := m.create(f).ID
	testcheck.NoError(t, m.run(id, Filming))
	st := testcheck.Must(m.State(t.Context(), id))(t)
	if len(st.Recorded) != 2 || len(m.filmed) != 2 || len(st.Screens) != 2 {
		t.Fatalf("recording %+v, requests %d", st.Recorded, len(m.filmed))
	}
	a, b := st.Recorded[0], st.Recorded[1]
	skip := 22 * rate / 24
	// This cue starts within the repeated frames. Measure both clipped
	// prompts from their own first frame, including the continuation.
	if !strings.Contains(m.filmed[0].Prompt, fmt.Sprintf("From %.6f to %.6f seconds, gaze: up.", float64(quiet)/rate-0.5, float64(quiet)/rate)) ||
		strings.Contains(m.filmed[0].Prompt, "wave") ||
		!strings.Contains(m.filmed[1].Prompt, "From 0.416667 to 1.416667 seconds, gaze: up. From 1.916667 to 2.916667 seconds, gesture: wave.") {
		t.Fatal(m.filmed[0].Prompt, m.filmed[1].Prompt)
	}
	if !m.filmed[0].SaveTail || !m.filmed[1].Tail.Valid() || m.filmed[1].Overlap != 22 || m.filmed[1].SaveTail || a.To != quiet || b.From != a.To || b.To != len(pcm) || b.Skip != skip || st.Screens[1].Offset != skip || st.Screens[1].SoundOffset != a.To {
		t.Fatalf("boundary %d: %+v", quiet, st.Recorded)
	}
	decode := func(file artifact.ID) []float32 {
		data, _, err := m.file(t.Context(), file)
		testcheck.NoError(t, err)
		wave, _, err := media.DecodeAudio(t.Context(), data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		return wave.Samples
	}
	src := decode(mix)
	if !slices.Equal(decode(m.filmed[0].DrivingAudio), src[:quiet]) || !slices.Equal(decode(m.filmed[1].DrivingAudio), src[quiet-skip:]) {
		t.Fatal("the second request should hear the overlap exactly once")
	}
	continuation := m.filmed[1]
	testcheck.NoError(t, m.run(id, Filming))
	if len(m.filmed) != 0 {
		t.Fatal("resuming redrew finished shots")
	}
	testcheck.NoError(t, m.edit(id, []string{"production", "ranges", "0", "performance", "cues", "1", "gesture"}, `"wave"`, `"nod"`))
	testcheck.NoError(t, m.run(id, Filming))
	edited := testcheck.Must(m.State(t.Context(), id))(t)
	if len(m.filmed) != 1 || m.filmed[0].Tail != continuation.Tail || m.filmed[0].DrivingAudio != continuation.DrivingAudio ||
		m.filmed[0].Prompt != strings.Replace(continuation.Prompt, "wave", "nod", 1) || edited.Recorded[0] != a || edited.Recorded[1].Raw == b.Raw {
		t.Fatalf("editing the second cue should reuse the opening and guide: %+v", m.filmed)
	}
}

// A 362-frame take followed by a 340-frame advance ends exactly at
// 29.25 seconds. Rounding each take and each 22-frame hold separately
// moves that cut, and can expose the last held picture a second time.
func TestH3AudioRateAndStepGrid(t *testing.T) {
	m := smallScreen(t)
	const rate = 32000
	pcm := make([]float32, 1031*rate/24)
	for _, at := range []int{362 * rate / 24, 702 * rate / 24, len(pcm) - rate/100} {
		pcm[at] = .75
	}
	mix := m.keep(testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t), media.WAVMediaType)
	p := Presenter{ID: "reader", Portrait: m.keep([]byte("portrait"), media.PNGMediaType), LikenessConsent: true, Framing: "headshot", Layout: "full"}
	f := river()
	f.Production = Production{Mode: followAudio, Avatar: "avatar", Recording: mix, Presenters: []Presenter{p}, Ranges: []AudioRange{{To: len(pcm), Speaker: p.ID}}}
	id := m.create(f).ID
	testcheck.NoError(t, m.run(id, Filming))
	st := testcheck.Must(m.State(t.Context(), id))(t)
	if len(st.Recorded) != 3 || len(m.filmed) != 3 || len(st.Screens) != 3 {
		t.Fatalf("unexpected continuation count: %+v", st.Recorded)
	}
	r := rendition{rate: rate, OutputRequest: OutputRequest{To: len(pcm)}}
	r.place(st.Screens)
	for i, end := range []int{362 * rate / 24, 702 * rate / 24, len(pcm)} {
		shot := st.Recorded[i]
		if shot.To != end || i > 0 && r.pictures[i].base.frame != 22 {
			t.Errorf("take %d ends at %d, want %d, first retained frame %d", i, shot.To, end, r.pictures[i].base.frame)
		}
		raw, _, err := m.file(t.Context(), m.filmed[i].DrivingAudio)
		testcheck.NoError(t, err)
		wave, _, err := media.DecodeAudio(t.Context(), raw, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		if wave.Format.SampleRate != rate || !slices.Equal(wave.Samples, pcm[shot.From-shot.Skip:shot.To]) || i < 2 && (len(wave.Samples)*24+rate-1)/rate != 362 {
			t.Fatalf("guide %d moved off the decoder grid", i)
		}
	}
	take := testcheck.Must(m.joinLine(t.Context(), mix, st.Recorded, st.Soundtrack))(t)
	data, _, err := m.file(t.Context(), take.Clip)
	testcheck.NoError(t, err)
	if shape := testcheck.Must(media.DecodeMP4Shape(data))(t); shape.Frames != 1031 || shape.FPS != 24 {
		t.Fatalf("joined video: %+v", shape)
	}
	dir := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "line.mp4"), data, 0600))
	testcheck.Must(ffmpeg(t.Context(), dir, "-i", "line.mp4", "-map", "0:a", "-c:a", "pcm_f32le", "heard.wav"))(t)
	heard, _, err := media.DecodeAudio(t.Context(), testcheck.Must(os.ReadFile(filepath.Join(dir, "heard.wav")))(t), artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	if heard.Format.SampleRate != rate || len(heard.Samples) < len(pcm) {
		t.Fatalf("joined audio: %v, %d samples", heard.Format, len(heard.Samples))
	}
	for i, x := range pcm {
		if x != 0 && (heard.Samples[i] < x/2 || heard.Samples[i] != slices.Max(heard.Samples[i-32:i+33])) {
			t.Errorf("missing or shifted impulse at sample %d", i)
		}
	}
}
