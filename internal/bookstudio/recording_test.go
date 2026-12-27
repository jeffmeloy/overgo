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
	"overgo/internal/recipecontract"
	"overgo/internal/speechsynth"
	"overgo/internal/testcheck"
)

func TestStudioSoundtrackSources(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx, dir := t.Context(), t.TempDir()
	save := func(name string, args ...string) artifact.ID {
		testcheck.Must(ffmpeg(ctx, dir, append(args, name)...))(t)
		return m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, name)))(t), media.MP4MediaType)
	}
	decode := func(id artifact.ID) media.DecodedAudio {
		data, kind, err := m.file(ctx, id)
		testcheck.NoError(t, err)
		audio, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		if kind != media.WAVMediaType || id.Kind() != artifact.KindFile {
			t.Fatalf("working audio %s is %s", id, kind)
		}
		return audio
	}
	// Compare with a direct, unsegmented stereo decode. This checks gain
	// without assuming how much a lossy codec attenuates an impulse.
	reference := func(input string) []float32 {
		path := input + ".wav"
		testcheck.Must(ffmpeg(ctx, dir, "-i", input, "-ar", "48000", "-ac", "2", "-c:a", "pcm_f32le", path))(t)
		return decode(m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, path)))(t), media.WAVMediaType)).Samples
	}
	project := func(id artifact.ID) Film {
		return Film{Script: Script{Title: "Track"}, Production: Production{Mode: followAudio, Recording: id}}
	}
	const picture = "color=s=16x16:r=25:d=0.3"
	const pulse = "aevalsrc=if(eq(n\\,960)\\,0.75\\,0)|-if(eq(n\\,960)\\,0.75\\,0):s=48000:d=0.1"
	// The audio begins a tenth of a second into the video. Its channels
	// would cancel if import or a selection downmixed them.
	video := save("offset.mp4", "-f", "lavfi", "-i", picture, "-itsoffset", "0.1", "-f", "lavfi", "-i", pulse, "-c:a", "alac")
	film := m.film(m.create(project(video)).ID)
	track := film.Soundtrack
	if film.Production.Recording != video || track.Rate != 48000 || track.Samples != 9600 || len(track.Mix) != 1 {
		t.Fatalf("lost the clip or its offset: %+v", track)
	}
	sound := decode(track.Mix[0].File)
	if sound.Format.Channels != 2 || sound.Samples[5760*2] != .75 || sound.Samples[5760*2+1] != -.75 || slices.Max(track.Mix[0].Peaks) != 75 {
		t.Fatal("the stereo pulse moved or vanished")
	}
	// Isolate the right microphone after the container delay, exactly once.
	right := testcheck.Must(m.channelGuide(ctx, track, SpeakerGuide{Channel: 2}))(t)
	if samples := decode(right[0].File).Samples; len(samples) != track.Samples || samples[5760] != -.75 || slices.Min(samples) != -.75 {
		t.Fatal("the channel guide lost the source offset or mixed microphones")
	}
	// A common pulse cancels. Quiet pieces are valid when another
	// piece carries a voice. Keep the final sample and half its level.
	common := save("common.mov", "-f", "lavfi", "-i", strings.Replace(pulse, "|-", "|", 1), "-c:a", "pcm_f32le")
	side := SpeakerGuide{StereoDifference: true}
	centered := m.create(project(common)).Soundtrack
	if _, err := m.channelGuide(ctx, centered, side); err == nil || !strings.Contains(err.Error(), "cancel") {
		t.Fatalf("accepted complete cancellation: %v", err)
	}
	if _, err := m.backgroundBalance(ctx, centered, recipecontract.SampleSpan{End: 960}); err == nil {
		t.Fatal("estimated the stereo balance from silence")
	}
	oneSide := save("left.mov", "-f", "lavfi", "-i", "aevalsrc=0.25+if(eq(n\\,4799)\\,0.5\\,0)|0.25:s=48000:d=0.1", "-c:a", "pcm_f32le")
	pair := testcheck.Must(m.soundtrack(ctx, []AudioSource{{Parts: []artifact.ID{common}}, {Parts: []artifact.ID{oneSide}}}, 0))(t)
	diff := testcheck.Must(m.channelGuide(ctx, pair, side))(t)
	if len(diff) != 2 || !diff[0].Silent || diff[1].From != 4800 || diff[1].To != 9600 {
		t.Fatal("stereo difference lost a piece or its position")
	}
	if tail := decode(diff[1].File).Samples; len(tail) != 4800 || tail[4799] != .25 || slices.Max(tail[:4799]) != 0 || slices.Min(tail) != 0 {
		t.Fatal("wrong difference, gain or tail")
	}
	// The background is twice as loud on the left. Estimate it across
	// the file boundary, outside both the leading and trailing voices.
	stereo := func(name, expression string) AudioSource {
		return AudioSource{Parts: []artifact.ID{save(name+".mov", "-f", "lavfi", "-i", "aevalsrc="+expression+":s=48000:d=0.1", "-c:a", "pcm_f32le")}}
	}
	first := stereo("first", "0.5|0.25+if(eq(n\\,0)\\,0.375\\,0)")
	// The channels of one microphone share a non-binary gain. Their
	// float32 difference contains rounding noise even with an exact fit.
	shared := "0.5*sin(n)|0.3535*sin(n)"
	weighted := SpeakerGuide{StereoDifference: true, Background: &recipecontract.SampleSpan{End: 2400}}
	for _, extra := range []string{"", "+if(eq(n\\,4799)\\,1/16384\\,0)"} {
		piece := stereo("shared"+fmt.Sprint(len(extra)), shared+extra)
		track := m.create(project(piece.Parts[0])).Soundtrack
		guide, err := m.channelGuide(ctx, track, weighted)
		if extra == "" {
			if err == nil || !strings.Contains(err.Error(), "cancel") {
				t.Fatalf("accepted a guide containing only rounding noise: %v", err)
			}
		} else {
			testcheck.NoError(t, err)
			if got := media.StoredPCM16(decode(guide[0].File).Samples[4799]); got != -1.0/32768 {
				t.Fatalf("lost a one-unit PCM16 difference: %v", got)
			}
		}
	}
	last := stereo("last", "0.5|0.25+if(eq(n\\,4799)\\,0.375\\,0)")
	balanced := project(first.Parts[0])
	balanced.Production.Sources = []AudioSource{first, last}
	balanced.Production.Presenters = dialogueCast(m)
	id := m.create(balanced).ID
	setGuide := func(start, end int) error {
		return m.edit(id, []string{"production", "guides"}, "null", fmt.Sprintf(`[{"speaker":"red","stereo_difference":true,"background":{"start":%d,"end":%d}}]`, start, end))
	}
	for _, span := range [][2]int{{0, 0}, {1, 9601}, {0, 2}} {
		if err := setGuide(span[0], span[1]); err == nil {
			t.Fatal("accepted invalid or inconsistent background", span)
		}
	}
	testcheck.NoError(t, setGuide(1, 9599))
	savedGuide := m.film(id).Soundtrack.Guides["red"]
	if len(savedGuide) != 2 {
		t.Fatalf("expected two guide pieces, got %d", len(savedGuide))
	}
	for i, piece := range savedGuide {
		want := make([]float32, 4800)
		want[i*4799] = -.25
		if !slices.Equal(decode(piece.File).Samples, want) {
			t.Fatalf("wrong background balance, sample or gain in piece %d", i)
		}
	}
	compressed := save("aac.mp4", "-f", "lavfi", "-i", picture, "-f", "lavfi", "-i", pulse, "-c:a", "aac")
	aac := m.create(project(compressed)).Soundtrack
	heard := decode(aac.Mix[0].File).Samples
	if aac.Samples != 4800 || len(heard) != 9600 || !slices.Equal(heard, reference("aac.mp4")[:len(heard)]) || heard[960*2] <= 0 || heard[960*2] != slices.Max(heard) {
		t.Fatalf("AAC priming or padding leaked into %d frames", aac.Samples)
	}
	pcm := make([]float32, 4410)
	pcm[2205] = .5
	spoken := testcheck.Must(speechsynth.WAVContent(speechsynth.Audio{PCM: pcm, SampleRate: 44100, Channels: 1}))(t)
	testcheck.Must(artifact.Publish(ctx, m.Store, artifact.Batch{Key: "spoken", Contents: []artifact.Content{spoken}}))(t)
	speech := spoken.Descriptor.ID
	if got := decode(m.create(project(speech)).Soundtrack.Mix[0].File); !slices.Equal(got.Samples, pcm) {
		t.Fatal("synthesized speech changed")
	}
	silence := m.keep(testcheck.Must(media.EncodeWAVPCM16(make([]float32, 4800), 48000))(t), media.WAVMediaType)
	f := project(speech)
	f.Production.Sources = []AudioSource{{"Speech", []artifact.ID{speech}}, {"Clip", []artifact.ID{video}}, {"Silence", []artifact.ID{silence}}}
	guide := func(n int) []AudioSource {
		file := m.keep(testcheck.Must(media.EncodeWAVPCM16(make([]float32, n), 44100))(t), media.WAVMediaType)
		return []AudioSource{{"Guide", []artifact.ID{file}}}
	}
	f.Production.Stem = guide(17640)
	mixed := m.film(m.create(f).ID)
	track = mixed.Soundtrack
	if mixed.Production.Sources[0].Parts[0] != speech || mixed.Production.Sources[1].Parts[0] != video ||
		track.Rate != 48000 || track.Samples != 19200 || len(track.Mix) != 3 || track.Mix[2].File != silence ||
		len(track.Guide) != 1 || track.Guide[0].To != track.Samples ||
		!slices.Equal(track.Chapters, []AudioChapter{{0, "Speech"}, {4800, "Clip"}, {14400, "Silence"}}) {
		t.Fatalf("ordered sources: %+v", track)
	}
	var mapping []struct {
		Rate  int `json:"source_rate"`
		Start int `json:"source_start"`
	}
	saved := testcheck.Must(m.do("film", askPart{Film: mixed.ID, At: []string{"soundtrack", "mix"}}))(t)
	testcheck.NoError(t, json.Unmarshal([]byte(saved), &mapping))
	if len(mapping) != 3 || mapping[0].Rate != 44100 || mapping[1].Rate != 48000 || mapping[1].Start != 9600 || mapping[2].Start != 14400 {
		t.Fatalf("source clocks: %+v", mapping)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "spoken.wav"), testcheck.Must(media.EncodeWAVPCM16(pcm, 44100))(t), 0600))
	joined := decode(testcheck.Must(m.selection(ctx, track, 0, track.Samples, false))(t).File)
	if joined.Format.SampleRate != 48000 || joined.Format.Channels != 2 || len(joined.Samples) != 38400 ||
		!slices.Equal(joined.Samples[:4800*2], reference("spoken.wav")) || joined.Samples[2400*2] != slices.Max(joined.Samples[:4800*2]) || !slices.Equal(joined.Samples[4800*2:14400*2], sound.Samples) || slices.Max(joined.Samples[14400*2:]) != 0 {
		t.Fatalf("mixed-rate selection lost audio, stereo separation or silence: %v, %d scalar samples", joined.Format, len(joined.Samples))
	}
	f.Production.Stem = guide(17639)
	if _, err := m.channelGuide(ctx, mixed.Soundtrack, side); err == nil {
		t.Fatal("subtracted a missing channel")
	}
	if _, err := m.channelGuide(ctx, mixed.Soundtrack, SpeakerGuide{Channel: 2}); err == nil {
		t.Fatal("accepted a channel missing from part of the book")
	}
	if _, err := m.Create(ctx, f, ""); err == nil || !strings.Contains(err.Error(), "must match") {
		t.Fatalf("mismatched guide: %v", err)
	}
	for _, bad := range []artifact.ID{save("mute.mp4", "-f", "lavfi", "-i", picture), m.keep([]byte("broken"), "audio/mpeg")} {
		if _, err := m.Create(ctx, project(bad), ""); err == nil {
			t.Fatalf("accepted missing or corrupt audio in %s", bad)
		}
	}
}

// A chaptered book arrives in two attachment-sized pieces, then another
// recording starts. A selection can straddle that file boundary.
func TestRecordedBookChaptersAndNativeSelection(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
	m := newServed(t)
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
	f.Production.Ranges[0].Performance.NeutralPrompt = true
	id := m.create(f).ID
	testcheck.NoError(t, m.run(id, Filming))
	st := testcheck.Must(m.State(t.Context(), id))(t)
	if len(st.Recorded) != 2 || len(m.filmed) != 2 || len(st.Screens) != 2 {
		t.Fatalf("recording %+v, requests %d", st.Recorded, len(m.filmed))
	}
	a, b := st.Recorded[0], st.Recorded[1]
	for _, draw := range m.filmed {
		if !strings.HasPrefix(draw.Prompt, "Steady front-facing headshot of the person in <Picture 1> looking directly at the camera.") {
			t.Fatal("lost the neutral direction across a continuation", draw.Prompt)
		}
	}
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
	t.Parallel()
	m := newServed(t)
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

func TestRecordingGuideEdges(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const rate = 44100
	pcm := make([]float32, rate)
	pcm[rate/2] = .5
	file := m.keep(testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t), media.WAVMediaType)
	p := Presenter{ID: "reader", Portrait: m.keep([]byte("face"), media.PNGMediaType), LikenessConsent: true, Framing: "headshot", Layout: "full"}
	f := river()
	f.Production = Production{Mode: followAudio, Avatar: "avatar", Recording: file, Stem: []AudioSource{{Parts: []artifact.ID{file}}}, Presenters: []Presenter{p}, Ranges: []AudioRange{{To: rate, Speaker: p.ID}}}
	id := m.create(f).ID
	path := []string{"production", "guide_offset"}
	if err := m.edit(id, path, "null", fmt.Sprint(rate)); err == nil {
		t.Fatal("accepted an offset that moved the entire guide outside the recording")
	}
	before := "null"
	for _, offset := range []int{1024, -64, 0} {
		testcheck.NoError(t, m.edit(id, path, before, fmt.Sprint(offset)))
		before = fmt.Sprint(offset)
		testcheck.NoError(t, m.run(id, Filming))
		now := m.film(id)
		if len(m.filmed) != 1 || now.Soundtrack.Mix[0].File != file || now.Soundtrack.Mix[0].From != 0 {
			t.Fatalf("guide edit changed the mix or reused a stale take: offset=%d, requests=%d, original=%v, from=%d", offset, len(m.filmed), now.Soundtrack.Mix[0].File == file, now.Soundtrack.Mix[0].From)
		}
		data, _, err := m.file(ctx, m.filmed[0].DrivingAudio)
		testcheck.NoError(t, err)
		got, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		want := make([]float32, rate)
		want[rate/2+offset] = .5
		if !slices.Equal(got.Samples, want) {
			t.Fatalf("offset %d changed the guide length or pulse location", offset)
		}
		if offset != 0 {
			start := 0
			if offset < 0 {
				start = rate + offset
			}
			pad := testcheck.Must(m.selection(ctx, now.Soundtrack, start, start+64, true))(t)
			quiet := testcheck.Must(media.EncodeWAVPCM16(make([]float32, 64), rate))(t)
			if pad.File != m.keep(quiet, media.WAVMediaType) {
				t.Fatal("guide edge was not silent")
			}
		}
	}
}

func TestRecordingSectionsStayOnTheMix(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	const rate = 44100
	mix := m.keep(testcheck.Must(media.EncodeWAVPCM16(make([]float32, rate), rate))(t), media.WAVMediaType)
	p := Production{Mode: followAudio, Recording: mix, Stem: []AudioSource{{Parts: []artifact.ID{mix}}}, Locks: TrackLocks{Sound: true}}
	id := m.create(Film{Script: Script{Title: "Ridges"}, Production: p}).ID
	if err := m.edit(id, []string{"production", "guide_offset"}, "null", "1"); err == nil || !strings.Contains(err.Error(), "unlock") {
		t.Fatalf("shifted locked guide: %v", err)
	}
	path := []string{"production", "sections"}
	for _, bad := range []string{
		`[{"title":" ","from":0,"to":2}]`,
		`[{"title":"Echo","from":0,"to":44101}]`,
		`[{"title":"Echo","from":0,"to":9},{"title":"Echo","from":8,"to":15}]`,
		`[{"title":"Echo","from":7,"to":10,"beats":[0,3]}]`,
		`[{"title":"Echo","from":0,"to":10,"beats":[3,3]}]`,
	} {
		if err := m.edit(id, path, "null", bad); err == nil {
			t.Fatalf("accepted invalid sections %s", bad)
		}
	}
	testcheck.NoError(t, m.edit(id, path, "null", `[{"title":"Echo","from":22051,"to":44100},{"title":"Echo","from":0,"to":22051,"beats":[0,22050]}]`))
	s := testcheck.Must(m.State(t.Context(), id))(t)
	if len(s.Production.Ranges) != 0 || len(s.Screens) != 1 {
		t.Fatalf("markers changed the performance: %+v", s.Production)
	}
	r := testcheck.Must(s.rendition(OutputRequest{Revision: s.Revision, Scope: "production", Quality: "draft", Height: clipHeight}))(t)
	if len(r.sound) != 1 || r.sound[0].File != mix || r.sound[0].From != 0 || r.sound[0].To != rate {
		t.Fatalf("sections fragmented the mix: %+v", r.sound)
	}
	// A cutaway placed before casting must survive new range boundaries.
	still := m.keep([]byte("slate"), "image/png")
	cuts := fmt.Sprintf(`[{"shot":"recording/0","from":1000,"to":44000,"picture":%q}]`, still)
	testcheck.NoError(t, m.edit(id, []string{"production", "cuts"}, "null", cuts))
	testcheck.NoError(t, m.edit(id, []string{"production", "locks"}, `{"sound":true}`, "null"))
	testcheck.NoError(t, m.edit(id, []string{"production", "ranges"}, "null", `[{"from":2000,"to":22051,"text":"Beacon"}]`))
	sections := testcheck.Must(m.do("film", askPart{Film: id, At: path}))(t)
	testcheck.NoError(t, m.edit(id, path, sections, "null"))
	s = testcheck.Must(m.State(t.Context(), id))(t)
	if len(s.Screens) != 3 {
		t.Fatalf("expected a line between two holds: %+v", s.Screens)
	}
	for _, screen := range s.Screens {
		if len(screen.Pictures) != 1 || screen.Pictures[0].Offset != max(0, screen.At-1000) ||
			screen.Pictures[0].To != min(screen.Samples, 44000-screen.At) {
			t.Fatalf("cutaway moved after casting: %+v", screen)
		}
	}
}

// Audition a slice inside a directed turn. Preview seconds are on the mix,
// but cue samples start at the turn and the prompt starts at the selection.
func TestRecordedPreviewCues(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	const rate = 44100
	mix := m.keep(testcheck.Must(media.EncodeWAVPCM16(tone(3), rate))(t), media.WAVMediaType)
	p := Presenter{ID: "reader", Portrait: m.keep([]byte("face"), media.PNGMediaType), LikenessConsent: true, Framing: "headshot", Layout: "full"}
	other := p
	other.ID, other.Portrait = "guest", m.keep([]byte("guest"), media.PNGMediaType)
	turn := AudioRange{From: rate / 2, To: 3 * rate, Speaker: p.ID, Performance: Performance{Listener: other.ID, Cues: []PerformanceCue{
		{From: 0, To: 3 * rate / 4, Expression: "lips gently closed"},
		{From: rate, To: 2 * rate, Gaze: "up"},
		{From: 2 * rate, To: 5 * rate / 2, Gesture: "wave"},
	}}}
	f := m.create(Film{Script: Script{Title: "Pause"}, Production: Production{
		Mode: followAudio, Avatar: "avatar", Recording: mix, Presenter: p.ID, Presenters: []Presenter{p, other},
		Ranges: []AudioRange{turn}, Preview: PreviewSelection{From: 1, To: 2},
	}})
	preview := func() *PresenterPreview { return testcheck.Must(f.presenterPreview())(t) }
	f.Made[preview().audioKey] = testcheck.Must(m.previewRange(t.Context(), f, ""))(t)
	a := preview()
	if !strings.HasSuffix(a.request.Prompt, " From 0.000000 to 0.250000 seconds, expression: lips gently closed. From 0.500000 to 1.000000 seconds, gaze: up.") {
		t.Fatal(a.request.Prompt)
	}
	cues := f.Production.Ranges[0].Performance.Cues
	cues[2].Gesture = "nod"
	if preview().raw != a.raw {
		t.Fatal("cue outside selection invalidated the take")
	}
	cues[0].Expression = "smile"
	b := preview()
	if b.raw == a.raw || b.Audio != a.Audio || !strings.Contains(b.request.Prompt, "smile") {
		t.Fatal("cue edit must change only the picture")
	}
	if b.other == nil || b.other.Portrait != other.Portrait || b.asked == b.raw {
		t.Fatal("missing silent listener")
	}
	f.Production.Ranges[0].Performance.NeutralPrompt = true
	neutral := preview()
	if neutral.Audio != b.Audio || neutral.raw == b.raw || neutral.other == nil || *neutral.other != *b.other ||
		neutral.request.Prompt != strings.Replace(b.request.Prompt, "speaking in time with the recording.", "looking directly at the camera.", 1) {
		t.Fatal("neutral direction should change only the preview prompt", neutral.request.Prompt)
	}
	f.Production.Presenter = other.ID
	if c := preview(); c.other != nil || c.Waits != "" || c.request.Prompt != "Steady front-facing headshot of the person in <Picture 1> speaking directly to camera." {
		t.Fatal("borrowed another speaker's directions")
	}
}
