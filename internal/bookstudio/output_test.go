package bookstudio

import (
	"errors"
	"fmt"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// Each "word" has its own frequency. Correlation across the decoded samples
// catches repeated, lost and displaced words even if the total length agrees.
func TestBookStudioAvatarChapterExport(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const rate = 44100
	const join = rate + 331
	const end = join + rate - 713
	original := make([]float32, end)
	for i := range original {
		freq := 220 + (i/(rate/8))*61
		original[i] = float32(.35 * math.Sin(2*math.Pi*float64(freq*i)/rate))
	}
	wav := func(x []float32) artifact.ID {
		return m.keep(testcheck.Must(media.EncodeWAVPCM16(x, rate))(t), media.WAVMediaType)
	}
	a, b := wav(original[:join]), wav(original[join:])
	dark := m.keep(clip(t, 48, 1, 48), media.MP4MediaType)
	light := m.keep(clip(t, 48, 55, 0), media.MP4MediaType)
	insert := m.keep(clip(t, 48, 55, 12), media.MP4MediaType)
	production := Production{Mode: followAudio, Avatar: "reader", Presenter: "River",
		Presenters: []Presenter{{ID: "River", Portrait: m.keep([]byte("portrait"), "image/png"), LikenessConsent: true, Layout: "full", Framing: "bust"}},
		Recording:  a, Sources: []AudioSource{{"One", []artifact.ID{a}}, {"Two", []artifact.ID{b}}},
		Stem:   []AudioSource{{"Guide", []artifact.ID{wav(make([]float32, end))}}},
		Ranges: []AudioRange{{To: join, Speaker: "River", Text: "First words."}, {From: join, To: end, Speaker: "River", Text: "Last words."}},
		Cuts:   []PictureCut{{Shot: "recording/0", From: rate / 4, To: rate * 3 / 4, Offset: rate / 2, Picture: insert, Inset: 50}},
	}
	id := m.create(Film{Script: Script{Title: "River"}, Production: production}).ID
	state := func() *State { return testcheck.Must(m.State(ctx, id))(t) }
	full := OutputRequest{Scope: "production", Quality: "final", Height: clipHeight, Captions: true}
	start := func(req OutputRequest) error {
		req.Revision = m.film(id).Revision
		_, err := m.do("make", askMake{Film: id, Output: &req})
		return err
	}
	wait := func() Progress {
		p := Progress{Running: true}
		var said []string
		for p.Running {
			p = testcheck.Must(m.Progress(ctx, id, p.Lines))(t)
			said = append(said, p.Said...)
		}
		p.Said = said
		return p
	}
	run := func(req OutputRequest) *Cut {
		testcheck.NoError(t, start(req))
		if p := wait(); p.Left != "" {
			t.Fatal(p.Left)
		}
		return m.film(id).Cut
	}
	shots := state().Recorded
	testcheck.Must(m.Change(ctx, id, func(f *Film) error {
		for i, s := range shots {
			key := fmt.Sprintf("recording/%d", s.From)
			f.Takes[key] = []Take{{Asked: strings.TrimPrefix(s.TakeKey, key+"/"), Clip: []artifact.ID{dark, light}[i], Frames: 48}}
		}
		return nil
	}))(t)
	if err := start(full); err == nil || !strings.Contains(err.Error(), "approve") {
		t.Fatalf("unapproved take: %v", err)
	}
	for _, s := range state().Recorded {
		testcheck.NoError(t, m.edit(id, []string{"keep", s.TakeKey}, "null", fmt.Sprintf("%q", s.Clip)))
	}
	before := state()
	home := filepath.Join(m.Folder, id)
	// Stop at the first published range, then reopen on a fresh Studio.
	m.Changed = func() {
		if p, _ := m.progress(id, 0); p.Running && p.Lines == 1 {
			testcheck.NoError(t, m.Stop(id, p.Job))
		}
	}
	testcheck.NoError(t, start(full))
	if p := wait(); p.Left != "it was stopped" {
		t.Fatalf("interrupted render: %+v", p)
	}
	m.Close()
	m.Studio = &Studio{Folder: m.Folder, Store: m.Store, Client: m.Client, Server: m.Server}
	unfinished := state()
	if unfinished.Pending == nil || unfinished.Cut != nil {
		t.Fatal("lost the pending render or published partial output")
	}
	files := testcheck.Must(filepath.Glob(filepath.Join(home, "range-*.mp4")))(t)
	if len(files) != 1 {
		t.Fatalf("checkpoints %v", files)
	}
	first := testcheck.Must(os.Stat(files[0]))(t)
	testcheck.NoError(t, start(*unfinished.Pending))
	progress := wait()
	if progress.Left != "" || !strings.HasPrefix(strings.Join(progress.Said, " "), "Reused picture 1") || !os.SameFile(first, testcheck.Must(os.Stat(files[0]))(t)) {
		t.Fatalf("resume: %+v", progress)
	}
	after := state()
	if after.Pending != nil || !reflect.DeepEqual(before.Keep, after.Keep) || !reflect.DeepEqual(before.Takes, after.Takes) {
		t.Fatal("resume changed approvals or takes")
	}
	check := func(cut *Cut, expected []float32, height int) func(frame, x, y int) uint8 {
		t.Helper()
		dir := filepath.Join(m.Folder, id)
		path := filepath.Join(dir, cut.Film)
		shape := testcheck.Must(media.DecodeMP4Shape(testcheck.Must(os.ReadFile(path))(t)))(t)
		if shape.Height != height || shape.FPS != 24 || shape.Frames != (len(expected)*shape.FPS+rate-1)/rate {
			t.Fatalf("clock or resolution: %+v for %d samples", shape, len(expected))
		}
		testcheck.Must(ffmpeg(ctx, dir, "-i", cut.Film, "-map", "0:a", "-ac", "1", "-ar", "44100", "-c:a", "pcm_f32le", "heard.wav"))(t)
		heard, _, err := media.DecodeAudio(ctx, testcheck.Must(os.ReadFile(filepath.Join(dir, "heard.wav")))(t), artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		if len(heard.Samples) < len(expected)-1 || len(heard.Samples)-len(expected) > rate/24 {
			t.Fatalf("got %d samples, want %d", len(heard.Samples), len(expected))
		}
		for from := 0; from < len(expected); from += rate / 24 {
			var energy, power, dot float64
			for i := from; i < min(from+rate/24, len(expected), len(heard.Samples)); i++ {
				x, y := float64(expected[i]), float64(heard.Samples[i])
				energy += x * x
				power += y * y
				dot += x * y
			}
			// Sum squared error on the decoded samples. The worst AAC frame
			// measured on these five cuts was 0.615, including encoder startup.
			// Require less than one full-scale sample of error per video frame.
			if energy+power-2*dot >= 1 {
				t.Fatalf("wrong sound at %d, energy %g, power %g correlation %g", from, energy, power, dot/math.Sqrt(energy*power))
			}
		}
		frames := testcheck.Must(media.DecodeVideoFileAt(ctx, path, "", 24, 100, 32, 18))(t)
		return func(n, x, y int) uint8 { return color.GrayModel.Convert(frames[n].At(x, y)).(color.Gray).Y }
	}
	visible := check(after.Cut, original, clipHeight)
	if visible(4, 4, 4) > 20 || visible(8, 4, 4) < 80 || visible(8, 26, 14) > 20 || visible(19, 4, 4) > 20 || visible(24, 4, 4) > 20 || visible(25, 4, 4) < 80 {
		t.Fatal("wrong cutaway offset, inset, return or chapter join")
	}
	chapter := run(OutputRequest{Scope: "chapter", Chapter: 2, Height: clipHeight, Quality: "final", Captions: true})
	check(chapter, original[join:], clipHeight)
	words := string(testcheck.Must(os.ReadFile(filepath.Join(home, chapter.Subtitles)))(t))
	if !strings.Contains(words, "00:00:00,000 --> 00:00:00,984\nLast words.") || strings.Contains(words, "First") {
		t.Fatalf("chapter captions %q", words)
	}
	preview := run(OutputRequest{Scope: "selection", From: rate/2 + 1, To: join + rate/4, Height: limitsNow().FirstHeight.count(), Quality: "draft"})
	if preview.Subtitles != "" || check(preview, original[rate/2+1:join+rate/4], limitsNow().FirstHeight.count())(0, 4, 4) < 80 {
		t.Fatal("selection did not start inside the insert or turn captions off")
	}

	// The editing archive must follow an accepted picture without replacing the recorded mix.
	testcheck.Must(m.Change(ctx, id, func(f *Film) error {
		f.Production.Alternates = []Alternate{{Shot: "recording/0", Source: dark, Picture: insert, Kind: "object", Name: "Card"}}
		return nil
	}))(t)
	list, _ := m.editArchive(id)
	if list.Video[0].Clips[0].File.ID != insert.DigestHex() || list.Video[0].Clips[1].File.ID != light.DigestHex() || list.Audio[0].Clips[0].File.ID != state().Soundtrack.Mix[0].File.DigestHex() {
		t.Fatal("the editing timeline lost the accepted picture or changed the next shot or mix")
	}

	// The appended rehearsal keeps its source trim when a selection begins
	// inside the take. Its picture changes after half a second.
	testcheck.Must(m.Change(ctx, id, func(f *Film) error {
		f.Production.Rehearsals = []Rehearsal{{ID: "extra", Mode: followAudio, Speaker: "River", Caption: "Extra words.", Sound: wav(original), Clip: insert, Rate: rate, From: rate / 2, To: rate}}
		return nil
	}))(t)
	rehearsal := run(OutputRequest{Scope: "selection", From: end + 101, To: end + rate/2, Height: clipHeight, Quality: "final"})
	if check(rehearsal, original[rate/2+101:rate], clipHeight)(0, 4, 4) < 80 {
		t.Fatal("rehearsal trim restarted the picture")
	}

	list, archive := m.editArchive(id)
	v, sound := list.Video[0].Clips[2], list.Audio[0].Clips[2]
	if v.In != 12 || sound.In != v.In || sound.Start != v.Start || v.End != list.Duration || sound.End != v.End || !strings.Contains(archive["subtitles.srt"], "Extra words.") {
		t.Fatalf("misplaced rehearsal: picture %+v, sound %+v", v, sound)
	}

	// Review across a real continuation boundary. The second clip's first
	// 22 frames repeat the previous dark picture, then turn light immediately.
	long := make([]float32, 16*rate)
	// 345 frames fall halfway between samples at 44.1 kHz. A separate
	// rounding of both pieces would make the joined sentence one frame too long.
	for i := range long {
		long[i] = original[i%len(original)]
	}
	quiet := (limitsNow().LongestClipFrames.count() - limitsNow().ClipFramesStep.count()) * rate / 24
	clear(long[quiet-rate/8 : quiet+rate/8])
	continued := production
	continued.Recording, continued.Sources, continued.Cuts, continued.Stem = wav(long), nil, nil, nil
	continued.Ranges = []AudioRange{{From: 0, To: len(long), Speaker: "River"}}
	id = m.create(Film{Script: Script{Title: "Continuation"}, Production: continued}).ID
	boundary := state().Recorded[0].To
	frames := (boundary*24 + rate - 1) / rate
	for i, take := range []Take{
		{Clip: m.keep(clip(t, frames, 1, frames), media.MP4MediaType), Frames: frames, Tail: m.keep([]byte("saved tail"), "application/octet-stream"), Drift: drift(1)},
		{Clip: m.keep(clip(t, 48, 55, 22), media.MP4MediaType), Frames: 48},
	} {
		s := state().Recorded[i]
		key := fmt.Sprintf("recording/%d", s.From)
		take.Asked = strings.TrimPrefix(s.TakeKey, key+"/")
		testcheck.Must(m.Change(ctx, id, func(f *Film) error {
			f.Takes[key], f.Keep[s.TakeKey] = []Take{take}, take.Clip.String()
			return nil
		}))(t)
	}
	cross := run(OutputRequest{Scope: "selection", From: boundary - rate/2, To: boundary + rate/2, Height: clipHeight, Quality: "final"})
	pixel := check(cross, long[boundary-rate/2:boundary+rate/2], clipHeight)
	if pixel(11, 4, 4) > 20 || pixel(12, 4, 4) < 80 {
		t.Fatal("the repeated opening appeared in the exported selection")
	}

	// The same two recordings now play as accepted readings, with a pause,
	// silent headings and an off-camera second passage.
	p := Production{Mode: readScript, Speech: "speech", Avatar: production.Avatar, Presenters: production.Presenters, Presenter: "River", Reading: "# One\nFirst words.\n# Two\nLast words."}
	lines := p.scriptLines()
	p.Directions = []LineDirection{{ID: lines[0].ID, Kind: "stage"}, {ID: lines[1].ID, Pause: 100}, {ID: lines[2].ID, Kind: "stage"}, {ID: lines[3].ID, Kind: "narration"}}
	f := Film{Script: Script{Title: "Reading"}, Production: p}
	f.fill()
	for i, line := range p.scriptLines() {
		if line.Kind == "stage" {
			continue
		}
		testcheck.NoError(t, f.prepareLine(&line))
		made := Made{File: a, Seconds: float64(join) / rate}
		if i == 3 {
			made = Made{File: b, Seconds: float64(end-join) / rate}
		}
		f.Made[line.audioKey], f.Keep[line.AudioKey] = made, made.File.String()
		testcheck.NoError(t, f.prepareLine(&line))
		if i == 1 {
			f.Takes[line.ID] = []Take{{Asked: line.asked, Clip: light, Frames: 48}}
		}
	}
	id = m.create(f).ID
	if err := start(full); err == nil {
		t.Fatal("used a script take before approval")
	}
	line := state().Lines[1]
	testcheck.NoError(t, m.edit(id, []string{"keep", line.TakeKey}, "null", fmt.Sprintf("%q", line.Clip)))
	if _, err := m.do("make", askMake{Film: id, Output: &full}); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale output: %v", err)
	}
	read := run(full)
	want := append(append(append([]float32{}, original[:join]...), make([]float32, rate/10)...), original[join:]...)
	check(read, want, clipHeight)
	if len(state().Output.Chapters) != 2 || len(m.asked) != 0 {
		t.Fatalf("chapters %v, unexpected generation %v", state().Output.Chapters, m.asked)
	}
	// One accepted sentence can exceed the model's duration, even though
	// the editor offers a single performance to approve.
	testcheck.Must(m.Change(ctx, id, func(now *Film) error {
		now.Made[line.audioKey] = Made{File: continued.Recording, Seconds: 16}
		now.Keep[line.AudioKey] = continued.Recording.String()
		now.Production.Directions[1].Performance.Cues = []PerformanceCue{{From: 14 * mixRate, To: 15*mixRate + mixRate/2, Gesture: "wave"}}
		return nil
	}))(t)
	testcheck.Must(m.do("make", askMake{Film: id, Shot: line.ID, Preview: state().Revision, Until: Filming}))(t)
	if progress := wait(); progress.Left != "" {
		t.Fatal(progress.Left)
	}
	line = state().Lines[1]
	if len(m.filmed) != 2 || !line.Clip.Valid() || line.Approved || line.Audio != continued.Recording || testcheck.Must(m.framesOf(ctx, line.Clip))(t) != 16*24 {
		t.Fatalf("long line after %d draws: %+v", len(m.filmed), line)
	}
	// The accepted script uses 48 kHz, but the repeated opening and the
	// cut both land on the 44.1 kHz clock of the audition.
	begin := boundary - limitsNow().HeldFrames.count()*rate/24
	if !strings.Contains(m.filmed[0].Prompt, fmt.Sprintf("From 14.000000 to %.6f seconds, gesture: wave.", float64(boundary)/rate)) ||
		!strings.Contains(m.filmed[1].Prompt, fmt.Sprintf("From %.6f to %.6f seconds, gesture: wave.", 14-float64(begin)/rate, 15.5-float64(begin)/rate)) {
		t.Fatal(m.filmed[0].Prompt, m.filmed[1].Prompt)
	}
}
