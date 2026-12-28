package bookstudio

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func dialogueCast(m *served) []Presenter {
	person := func(id string, level uint8) Presenter {
		pic := image.NewGray(image.Rect(0, 0, 8, 8))
		for i := range pic.Pix {
			pic.Pix[i] = level
		}
		var data bytes.Buffer
		testcheck.NoError(m.t, png.Encode(&data, pic))
		return Presenter{ID: id, Portrait: m.keep(data.Bytes(), media.PNGMediaType), LikenessConsent: true, Framing: "bust", Layout: "full"}
	}
	return []Presenter{person("red", 255), person("blue", 0)}
}

func TestRecordedDialogue(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	cast := dialogueCast(m)
	ctx := t.Context()
	const rate = 44100
	var sources []AudioSource
	for i, p := range []string{"red", "blue", "red"} {
		pcm := tone(1)
		clear(pcm[:i*rate/4])
		file := m.keep(testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t), media.WAVMediaType)
		sources = append(sources, AudioSource{Title: p, Parts: []artifact.ID{file}})
	}
	f := river()
	f.Production = Production{Mode: followAudio, Avatar: "video", Presenters: cast, Recording: sources[0].Parts[0], Sources: sources,
		Ranges: []AudioRange{
			{From: 0, To: rate, Speaker: "red"},
			{From: rate, To: 2 * rate, Speaker: "blue", Performance: Performance{Listener: "red", Cues: []PerformanceCue{{From: rate / 4, To: rate / 2, Expression: "smile", Gaze: "right", Gesture: "nod"}}}},
			{From: 2 * rate, To: 3 * rate, Speaker: "red", Performance: Performance{Listener: "blue"}},
		},
	}
	id := m.create(f).ID
	testcheck.NoError(t, m.run(id, Filming))
	state := testcheck.Must(m.State(ctx, id))(t)
	if len(m.filmed) != 3 || len(state.Recorded) != 3 || len(state.Screens) != 3 {
		t.Fatalf("draws %d screens %+v", len(m.filmed), state.Screens)
	}
	for i, req := range m.filmed {
		person := cast[i%2]
		screen := state.Screens[i]
		if len(req.Pictures) != 1 || req.Pictures[0].Label != person.ID || req.Pictures[0].SHA256 != person.Portrait.DigestHex() ||
			req.DrivingAudio != sources[i].Parts[0] || screen.Sound != req.DrivingAudio || screen.Speaker != person.ID ||
			screen.At != i*rate || screen.Samples != rate || !screen.Clip.Valid() || req.Tail.Valid() || req.SaveTail {
			t.Fatalf("turn %d: %+v, %+v", i, req, screen)
		}
		if strings.Contains(req.Prompt, "From 0.250000 to 0.500000 seconds, expression: smile. gaze: right. gesture: nod.") != (i == 1) {
			t.Fatal(req.Prompt)
		}
		if i == 0 {
			continue
		}
		raw, _, err := m.file(ctx, screen.Clip)
		testcheck.NoError(t, err)
		frames := testcheck.Must(media.DecodeEncodedVideoCovering(ctx, raw, "", 24, 24, clipWidth, clipHeight))(t)
		for _, frame := range frames {
			left := color.GrayModel.Convert(frame.At(clipWidth/4, clipHeight/2)).(color.Gray).Y
			right := color.GrayModel.Convert(frame.At(3*clipWidth/4, clipHeight/2)).(color.Gray).Y
			if left >= right || i == 1 && right < 250 || i == 2 && left > 5 {
				t.Fatalf("turn %d left %d right %d", i, left, right)
			}
		}
	}
	at := []string{"production", "ranges", "1", "performance"}
	old := string(testcheck.Must(json.Marshal(f.Production.Ranges[1].Performance))(t))
	for _, bad := range []string{
		`{"listener":"blue"}`, `{"listener":"unknown"}`,
		`{"cues":[{"from":0,"to":44101,"gaze":"left"}]}`,
		`{"cues":[{"from":-1,"to":2,"gesture":"nod"}]}`,
		`{"cues":[{"from":0,"to":2,"gesture":"nod"},{"from":1,"to":3,"gaze":"up"}]}`,
		`{"cues":[{"from":0,"to":2,"gaze":"<Picture 2>"}]}`,
	} {
		if err := m.edit(id, at, old, bad); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
	testcheck.NoError(t, m.edit(id, at, old, strings.Replace(old, "smile", "frown", 1)))
	testcheck.NoError(t, m.run(id, Filming))
	edited := testcheck.Must(m.State(ctx, id))(t)
	if len(m.filmed) != 1 || !strings.Contains(m.filmed[0].Prompt, "frown") || m.filmed[0].DrivingAudio != sources[1].Parts[0] || !slices.Equal(state.Soundtrack.Mix[1].Peaks, edited.Soundtrack.Mix[1].Peaks) {
		t.Fatal("cue edit changed the performance", m.filmed)
	}
	// The mock varies metadata with the prompt. Compositing strips that
	// metadata, so count both saved placements even for identical pixels.
	if state.Recorded[1].Raw == edited.Recorded[1].Raw || len(edited.Takes[state.Screens[1].Shot]) != 4 {
		t.Fatal("the edited turn needs a new draw and a new placement")
	}
	for i, shot := range state.Recorded {
		if i != 1 && shot != edited.Recorded[i] || state.Screens[i].Sound != edited.Screens[i].Sound {
			t.Fatal("wrong invalidation", edited.Recorded)
		}
	}
	testcheck.NoError(t, m.edit(id, append(at, "listener"), `"red"`, `null`))
	testcheck.NoError(t, m.run(id, Filming))
	if len(m.filmed) != 0 || testcheck.Must(m.State(ctx, id))(t).Screens[1].Clip != edited.Recorded[1].Raw {
		t.Fatal("hiding the listener redrew the speaker")
	}
}

func TestScriptVisualCueKeepsAudition(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	f := river()
	f.Production = Production{Mode: readScript, Reading: "Guide: Walk over here now.", Split: "speaker", Presenter: "red", Speech: "speak", Avatar: "video", Presenters: dialogueCast(m),
		Overrides: []PresenterOverride{{Scene: "Guide", Presenter: "blue"}}}
	d := LineDirection{ID: f.Production.scriptLines()[0].ID, Voice: "red", Performance: Performance{Listener: "red", Cues: []PerformanceCue{{From: mixRate / 2, To: mixRate, Gesture: "wave"}}}}
	f.Production.Directions = []LineDirection{d}
	id := m.create(f).ID
	line := func() ReadingLine { return testcheck.Must(m.State(ctx, id))(t).Lines[0] }
	makeLine := func(stage string) {
		testcheck.Must(m.do("make", askMake{Film: id, Shot: d.ID, Until: stage, Preview: m.film(id).Revision}))(t)
		for p := (Progress{Running: true}); p.Running; {
			p = testcheck.Must(m.Progress(ctx, id, p.Lines))(t)
			if p.Left != "" {
				t.Fatal(p.Left)
			}
		}
	}
	makeLine(Reading)
	heard := line()
	testcheck.NoError(t, m.edit(id, []string{"keep", heard.AudioKey}, "null", `"`+heard.Audio.String()+`"`))
	makeLine(Filming)
	before := line()
	if !before.Clip.Valid() || len(m.filmed) != 1 || !strings.Contains(m.filmed[0].Prompt, "From 0.500000 to 1.000000 seconds, gesture: wave.") {
		t.Fatal(before, m.filmed)
	}
	screen := testcheck.Must(m.State(ctx, id))(t).Screens[0]
	if screen.Speaker != "blue" || m.filmed[0].Pictures[0].Label != screen.Speaker || before.Speaker != "Guide" || screen.Sound != heard.Audio {
		t.Fatalf("the timeline should identify the on-camera presenter: %+v", screen)
	}
	testcheck.NoError(t, m.edit(id, []string{"production", "directions", d.ID, "performance", "cues", "0", "gesture"}, `"wave"`, `"nod"`))
	if after := line(); !after.Accepted || after.Audio != before.Audio || after.AudioKey != before.AudioKey || after.Clip.Valid() || after.TakeKey == before.TakeKey {
		t.Fatal(after)
	}
	makeLine(Filming)
	if m.count("/v1/audio/speech") != 1 || len(m.filmed) != 2 || !strings.Contains(m.filmed[1].Prompt, "nod") || m.filmed[1].DrivingAudio != heard.Audio {
		t.Fatal(m.asked)
	}
}

// The two takes brighten at different frames. Holding a listener still,
// swapping sides or restarting either picture changes the decoded sequence.
func TestDuetMovesBothPictures(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	cast := dialogueCast(m)
	red := Take{Clip: m.keep(clip(t, 24, 50, 14), media.MP4MediaType), Frames: 24}
	blue := m.keep(clip(t, 24, 50, 6), media.MP4MediaType)
	mix := m.keep(testcheck.Must(media.EncodeWAVPCM16(make([]float32, 44100), 44100))(t), media.WAVMediaType)
	duet := testcheck.Must(m.placePresenter(ctx, red, &cast[0], &cast[1], blue, mix))(t)
	data, _, err := m.file(ctx, duet.Clip)
	testcheck.NoError(t, err)
	frames := testcheck.Must(media.DecodeEncodedVideoCovering(ctx, data, "", 24, 24, clipWidth, clipHeight))(t)
	for i, frame := range frames {
		for side, change := range []int{6, 14} {
			level := color.GrayModel.Convert(frame.At((2*side+1)*clipWidth/4, clipHeight/2)).(color.Gray).Y
			if (level > 50) != (i >= change) {
				t.Fatalf("side %d frame %d level %d, change expected at %d", side, i, level, change)
			}
		}
	}
}

func TestDuetGuidesStayOnTheMixClock(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const rate = 44100
	save := func(n, at int) artifact.ID {
		samples := make([]float32, n)
		samples[at] = .5
		return m.keep(testcheck.Must(media.EncodeWAVPCM16(samples, rate))(t), media.WAVMediaType)
	}
	guide := func(who string, file artifact.ID) SpeakerGuide {
		return SpeakerGuide{Speaker: who, Sources: []AudioSource{{Parts: []artifact.ID{file}}}}
	}
	mix, red, blue := save(2*rate, 0), save(2*rate, rate), save(2*rate, rate+1)
	f := river()
	f.Production = Production{Mode: followAudio, Avatar: "video", Recording: mix, Presenters: dialogueCast(m),
		Ranges: []AudioRange{{From: rate / 2, To: rate + rate/2, Speaker: "red", Overlap: "blue"}},
		Guides: []SpeakerGuide{guide("red", red), guide("blue", blue)}}
	id := m.create(f).ID
	testcheck.NoError(t, m.run(id, Filming))
	if len(m.filmed) != 2 {
		t.Fatal(m.filmed)
	}
	for i, req := range m.filmed {
		raw, _, err := m.file(ctx, req.DrivingAudio)
		testcheck.NoError(t, err)
		wave, _, err := media.DecodeAudio(ctx, raw, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		if len(wave.Samples) != rate || wave.Samples[rate/2+i] != .5 {
			t.Fatalf("performer %d guide shifted", i)
		}
	}
	before := testcheck.Must(m.State(ctx, id))(t).Recorded[0]
	if !before.Raw.Valid() || !before.Overlap.Valid() || !before.Clip.Valid() {
		t.Fatal(before)
	}
	path := []string{"production", "guides", "1", "sources", "0", "parts", "0"}
	quoted := func(file artifact.ID) string { return string(testcheck.Must(json.Marshal(file))(t)) }
	if err := m.edit(id, path, quoted(blue), quoted(save(2*rate-1, rate))); err == nil || !strings.Contains(err.Error(), "must match") {
		t.Fatalf("short guide: %v", err)
	}
	if err := m.edit(id, []string{"production", "ranges", "0", "overlap"}, `"blue"`, `"red"`); err == nil {
		t.Fatal("same performer twice")
	}
	testcheck.NoError(t, m.edit(id, path, quoted(blue), quoted(red)))
	if err := m.run(id, Filming); err == nil || len(m.filmed) != 0 {
		t.Fatalf("same guide twice: %v", err)
	}
	// Inverting a microphone gives the same timing in a different file.
	inverted := make([]float32, 2*rate)
	inverted[rate] = -.5
	opposite := m.keep(testcheck.Must(media.EncodeWAVPCM16(inverted, rate))(t), media.WAVMediaType)
	testcheck.NoError(t, m.edit(id, path, quoted(red), quoted(opposite)))
	if err := m.run(id, Filming); err == nil || !strings.Contains(err.Error(), "separate guides") || len(m.filmed) != 0 {
		t.Fatalf("inverted copy treated as another presenter: %v, %d draws", err, len(m.filmed))
	}
	testcheck.NoError(t, m.edit(id, path, quoted(opposite), quoted(save(2*rate, rate+2))))
	testcheck.NoError(t, m.run(id, Filming))
	after := testcheck.Must(m.State(ctx, id))(t)
	if len(m.filmed) != 1 || m.filmed[0].Pictures[0].Label != "blue" || after.Recorded[0].Raw != before.Raw || after.Recorded[0].TakeKey == before.TakeKey || after.Screens[0].Sound != mix || after.Screens[0].SoundOffset != rate/2 {
		t.Fatalf("guide edit should redraw only blue and keep the mix: %+v, %+v", m.filmed, after.Screens)
	}
}

func saveDetection(t *testing.T, m *served, wav []byte, other artifact.ID, spans artifact.Content) {
	t.Helper()
	ctx := t.Context()
	req := testcheck.Must(capabilityruntime.RequestContent("activity-detection", speechactivity.DetectionRequest{Audio: wav, MaximumSamples: speechactivity.PageSamples, MemoryBytes: speechactivity.PageMemoryBytes}))(t)
	recipe := testutil.ArtifactID(t, artifact.KindRecipe, "activity")
	run := testcheck.Must(runrecord.NewRunWithRequest(recipe, runrecord.OutcomeSucceeded, []artifact.ID{other, req.Descriptor.ID}, req.Descriptor.ID, []artifact.ID{spans.Descriptor.ID}, ""))(t)
	batch := testcheck.Must(run.Batch("recorded-activity-" + spans.Descriptor.ID.DigestHex()))(t)
	batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: recipe})
	batch.Contents = append(batch.Contents, req, spans)
	testcheck.Must(artifact.Publish(ctx, m.child.Store, batch))(t)
}

func TestSavedDetectionUsesOriginalSamples(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	intro := m.keep(testcheck.Must(media.EncodeWAVPCM16(make([]float32, 48000), 48000))(t), media.WAVMediaType)
	wav := testcheck.Must(media.EncodeWAVPCM16(make([]float32, 16000), 16000))(t)
	voice := m.keep(wav, media.WAVMediaType)
	// The carried detector request names the exact bytes. The run also cites
	// the other file, which must not receive a copy of the same detections.
	spans := testcheck.Must(speechactivity.SegmentsContent([]recipecontract.ActivitySegment{{Span: recipecontract.SampleSpan{Start: 4000, End: 12000}, Confidence: .9}}))(t)
	saveDetection(t, m, wav, intro, spans)
	events := speechactivity.EventSegments{"music": {{Span: recipecontract.SampleSpan{Start: 20, End: 180}, Confidence: .8}}, "singing": nil}
	saveDetection(t, m, wav, intro, testcheck.Must(events.Content())(t))
	f := river()
	f.Production = Production{Mode: followAudio, Recording: intro, Sources: []AudioSource{{"Intro", []artifact.ID{intro}}, {"Voice", []artifact.ID{voice}}}, Ranges: []AudioRange{{From: 64000, To: 72000}}}
	saved := m.film(m.create(f).ID)
	got := testcheck.Must(m.suggestTurns(ctx, saved))(t)
	want := []suggestedTurn{{60000, 64000, "Unknown voice"}, {72000, 84000, "Unknown voice"}}
	if !slices.Equal(got.Turns, want) {
		t.Fatalf("resampled suggestions %+v, want %+v", got.Turns, want)
	}
	target, transfer := portableStudio(t)
	var bundle bytes.Buffer
	testcheck.NoError(t, any(m.Studio).(filmTransfer).ExportBundle(ctx, saved.ID, &bundle))
	testcheck.Must(transfer.ImportBundle(ctx, testcheck.Must(zip.NewReader(bytes.NewReader(bundle.Bytes()), int64(bundle.Len())))(t)))(t)
	restored := testcheck.Must(target.Film(ctx, saved.ID))(t)
	if carried := testcheck.Must(speechactivity.SavedEvents(ctx, target.Store, wav))(t); !slices.Equal(carried["music"], events["music"]) {
		t.Fatalf("lost the original event timeline: %+v", carried)
	}
	if got := testcheck.Must(target.suggestTurns(ctx, restored))(t); !slices.Equal(got.Turns, want) {
		t.Fatalf("restored suggestions %+v, want %+v", got.Turns, want)
	}
}

func TestTakeSoundHonorsOverlappingMusic(t *testing.T) {
	t.Parallel()
	span := func(start, end uint64) []recipecontract.ActivitySegment {
		return []recipecontract.ActivitySegment{{Span: recipecontract.SampleSpan{Start: start, End: end}, Confidence: .9}}
	}
	music := span(10, 80)
	singing := span(40, 90)
	for _, tc := range []struct {
		intent  string
		events  speechactivity.EventSegments
		codes   []string
		checked []string
	}{
		{"music and singing", speechactivity.EventSegments{"music": music, "singing": singing}, nil, []string{"music", "singing"}},
		{"Singing without music", speechactivity.EventSegments{"music": music, "singing": singing}, []string{"unexpected_music"}, []string{"music", "singing"}},
		{"Soft music, no singing", speechactivity.EventSegments{"music": music, "singing": singing}, []string{"unexpected_singing"}, []string{"music", "singing"}},
		{"wind", speechactivity.EventSegments{"music": music, "singing": singing}, []string{"unexpected_music", "unexpected_singing"}, []string{"music", "singing"}},
		{"Music", speechactivity.EventSegments{"music": nil, "singing": nil}, []string{"missing_music"}, []string{"music", "singing"}},
		{"She sings", speechactivity.EventSegments{"singing": nil}, []string{"missing_singing"}, []string{"singing"}},
		{"silence", speechactivity.EventSegments{"music": nil, "singing": nil}, nil, []string{"music", "singing"}},
		{"music", nil, []string{"music_unknown"}, nil},
		{"music, no music", speechactivity.EventSegments{"music": music}, []string{"music_unknown"}, nil},
		{"music-free", speechactivity.EventSegments{"music": music}, []string{"unexpected_music"}, []string{"music"}},
		{"singing", speechactivity.EventSegments{"singing": append(slices.Clone(music), singing...)}, []string{"singing_unknown"}, nil},
		{"wind", speechactivity.EventSegments{"music": span(1, 101)}, []string{"music_unknown"}, nil},
	} {
		found, checked := (TakeSpeech{Samples: 100, Events: tc.events}).checkEvents(tc.intent)
		var codes []string
		for _, finding := range found {
			codes = append(codes, finding.Code)
		}
		if !slices.Equal(codes, tc.codes) || !slices.Equal(checked, tc.checked) || (&Take{Found: found}).faults() != 0 {
			t.Errorf("%q got %v checked %v", tc.intent, found, checked)
		}
	}
	m := newServed(t)
	ctx := t.Context()
	film := river()
	film.Models.Listen = "ears"
	scene := &film.Script.Scenes[0]
	scene.Shots[0].Sound = "Footsteps"
	id := m.keep(clip(t, 24, 1, 0), media.MP4MediaType)
	wav := testcheck.Must(m.sound(ctx, id, "-ar", strconv.Itoa(limitsNow().ListenedRate.count())))(t)
	events := speechactivity.EventSegments{"speech": span(1, 60), "music": music, "singing": nil}
	saveDetection(t, m, wav, id, testcheck.Must(events.Content())(t))
	m.heard = "Hello"
	found, checked, err := m.inspectTake(ctx, "sound", &film, scene, 0, id)
	testcheck.NoError(t, err)
	if !slices.Contains(checked, "music") || !slices.ContainsFunc(found, func(f Finding) bool { return f.Code == "unexpected_music" && strings.Contains(f.Detail, "10 to 80") }) || m.count("/v1/audio/transcriptions") != 1 {
		t.Fatal(checked, found)
	}
	if got := testcheck.Must(speechactivity.SavedEvents(ctx, m.Store, wav[:len(wav)-1]))(t); got != nil {
		t.Fatal("a different recording borrowed event spans")
	}
	events["music"] = nil
	saveDetection(t, m, wav, id, testcheck.Must(events.Content())(t))
	testcheck.NoError(t, m.Store.Refresh(ctx))
	if got := testcheck.Must(speechactivity.SavedEvents(ctx, m.Store, wav))(t); got != nil {
		t.Fatal("conflicting detections became a single timeline")
	}
	g := SummarizeTakes("", 0, []TakeObservation{{Checked: checked, Found: found}, {Checked: []string{"sound"}}}).Groups["size"]["unknown"]
	if g.Codes["unexpected_music"] != (faultCount{Checked: 1, Affected: 1, Findings: 1}) {
		t.Fatal(g.Codes)
	}

}
