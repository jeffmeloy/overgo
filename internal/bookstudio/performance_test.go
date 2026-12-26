package bookstudio

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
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
