package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestStudioLongRecordingClock(t *testing.T) {
	t.Parallel()
	for _, rate := range []int{32000, 44100, 48000} {
		t.Run(fmt.Sprint(rate), func(t *testing.T) {
			// A fractional last frame, then an exact end after a fractional cut.
			testLongIndex(t, rate, 14*3600*rate+rate/24+1)
			testLongIndex(t, rate, (14*3600+10)*rate)
		})
	}
	t.Run("joins", testChapterJoins)
	t.Run("guided joins", testGuideJoins)
	t.Run("mix", testOriginalMix)
	t.Run("opening", testRecordingOpening)
}

func testRecordingOpening(t *testing.T) {
	const rate, onset = 44100, 55125 // 30 frames before the first word
	clip := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("speaker")))(t)
	mix := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("mix")))(t)
	insert := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("insert")))(t)
	var s State
	s.Production.Mode = followAudio
	s.Soundtrack = &Soundtrack{Rate: rate, Samples: 2 * rate, Mix: []AudioPiece{{To: 2 * rate, File: mix}}}
	s.Production.Ranges = []AudioRange{{From: onset, To: 2 * rate, Speaker: "reader"}}
	s.Recorded = []RecordedShot{{From: onset, To: 2 * rate, Approved: true, Clip: clip}}
	s.readerScreens()
	s.Output = s.outputTimeline()
	req := OutputRequest{Scope: "production", Quality: "final", Height: s.Output.Resolutions[0].Height}
	r := testcheck.Must(s.rendition(req))(t)
	if len(r.pictures) != 2 || r.pictures[0].frames != 30 || r.pictures[1].frames != 18 ||
		r.pictures[0].base != (layer{s.Screens[0].Shot, clip, 0, true}) || r.pictures[1].base.hold ||
		r.pictures[1].base.frame != 0 || len(r.sound) != 1 || &r.sound[0] != &s.Soundtrack.Mix[0] {
		t.Fatalf("expected the approved first frame until speech begins over the intact mix: %+v", r)
	}
	// A selection may contain only a gap. Include explicit holds and a
	// cutaway, then trim the take past the repeated continuation frames.
	s.includeGaps()
	s.Screens[0].Pictures = []PictureCut{{From: rate / 4, To: rate / 2, Picture: insert}}
	first := &s.Screens[1]
	first.guideSkip = 22 * rate / 24
	first.Offset = first.guideSkip + rate/4
	req.Scope, req.From, req.To = "selection", 1, rate
	pictures := func() []pictureRange { return testcheck.Must(s.rendition(req))(t).pictures }
	p := pictures()
	if len(p) != 3 || p[1].base.file != insert || p[0].base != (layer{first.Shot, clip, 28, true}) || p[0].base != p[2].base {
		t.Fatalf("wrong opening around insert: %+v", p)
	}
	first.approved = false
	if pictures()[0].base.file.Valid() {
		t.Fatal("unapproved opening visible before the take")
	}
}

func testGuideJoins(t *testing.T) {
	m := newServed(t)
	const rate, delay = 44100, 11025
	const end = 21 * rate
	// All five boundaries fit in two draws. Each voice pauses alone,
	// then both pause together at an earlier decoder boundary.
	at := func(frame int) int { return frame * rate / 24 }
	source := func(gaps ...int) []AudioSource {
		pcm := tone(21)
		for _, center := range gaps {
			clear(pcm[center-rate/10 : center+rate/10])
		}
		id := m.keep(testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t), media.WAVMediaType)
		return []AudioSource{{Parts: []artifact.ID{id}}}
	}
	mix := source(at(362))[0].Parts[0]
	f := river()
	f.Production = Production{Mode: followAudio, Avatar: "video", Presenters: dialogueCast(m),
		Recording: mix, Stem: source(at(345) - delay), GuideOffset: delay,
		Guides: []SpeakerGuide{{Speaker: "red", Sources: source(at(328), at(294))},
			{Speaker: "blue", Sources: source(at(311), at(294))}}}
	track := m.create(f).Soundtrack
	check := func(speaker, overlap string, want int) {
		t.Helper()
		r := AudioRange{Speaker: speaker, Overlap: overlap, To: end}
		to, last := track.takeEnd(r, 0)
		if to != at(want) || last != want {
			t.Fatalf("%s + %s cut at sample %d frame %d, want %d at frame %d", speaker, overlap, to, last, at(want), want)
		}
		if finish, _ := track.takeEnd(r, last-22); finish != end || track.Mix[0].File != mix {
			t.Fatal("extra draw or changed recording")
		}
	}
	check("red", "", 328)
	check("blue", "", 311)
	check("red", "blue", 294)
	check("blue", "red", 294)
	track.Guides["red"][0].Peaks = nil // previously saved, unmeasured guide
	check("red", "blue", 362)
	track.Guides = nil
	check("blue", "", 345)
	track.Guide[0].Peaks = nil
	check("blue", "", 362)
}

func testLongIndex(t *testing.T, rate, end int) {
	const fps = 24
	// Fourteen hours crosses the signed 32-bit sample boundary at 44.1 and 48 kHz.
	track := &Soundtrack{Rate: rate, Samples: end + rate}
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("clip")))(t)
	s := State{}
	s.Soundtrack = track
	s.Production.Mode = followAudio
	span := AudioRange{To: end, Speaker: "reader"}
	// Two explicit holds followed by a gap must all keep the same frame.
	s.Production.Ranges = []AudioRange{span, {From: end, To: end + rate/4}, {From: end + rate/4, To: end + rate/2}}
	for at := 0; at < track.Samples; at += 10*rate + 1 {
		track.Mix = append(track.Mix, AudioPiece{From: at, To: min(track.Samples, at+10*rate+1), File: id})
	}
	for at := 0; at < end; at += 60*rate + 17 {
		track.Chapters = append(track.Chapters, AudioChapter{At: at, Title: fmt.Sprint(at)})
	}
	for at, frame := 0, 0; at < end; {
		skip := min(frame, 22)
		to, last := track.takeEnd(span, frame-skip)
		if to <= at || to > end || to != end && to != last*rate/fps {
			t.Fatalf("draw at %d ended at %d for frame %d", at, to, last)
		}
		s.Recorded = append(s.Recorded, RecordedShot{From: at, To: to, Skip: skip * rate / fps, Approved: true, Clip: id})
		at, frame = to, last
	}
	s.readerScreens()
	s.Output = s.outputTimeline()
	req := OutputRequest{Scope: "production", Quality: "draft", Height: s.Output.Resolutions[0].Height}
	full := testcheck.Must(s.rendition(req))(t)
	at := 0
	for _, screen := range s.Screens {
		if screen.At != at || screen.Samples <= 0 || screen.SoundOffset != at%(10*rate+1) {
			t.Fatalf("screen at %d: %+v", at, screen)
		}
		at += screen.Samples
	}
	if at != end+rate/2 {
		t.Fatalf("screens stop at %d, want %d", at, end+rate/2)
	}
	frames := 0
	for _, picture := range full.pictures {
		frames += picture.frames
	}
	if frames != (end*fps+rate-1)/rate+fps {
		t.Fatalf("got %d frames", frames)
	}
	// Each chapter borrows only its intersecting source pieces. A minute
	// crosses at most seven file boundaries and five draw boundaries.
	// Allow three more cuts for the holds, and room for slice growth.
	const maxPictures = 1 + 7 + 5 + 3
	at, req.Scope = 0, "chapter"
	for i := range track.Chapters {
		req.Chapter = i + 1
		r := testcheck.Must(s.rendition(req))(t)
		first, last := at/(10*rate+1), (r.To-1)/(10*rate+1)
		if r.From != at || r.From != track.Chapters[i].At || len(r.sound) != last-first+1 || &r.sound[0] != &track.Mix[first] || cap(r.pictures) > 2*maxPictures {
			t.Fatalf("chapter %d at %d, %d pieces and space for %d pictures", i+1, r.From, len(r.sound), cap(r.pictures))
		}
		frames = 0
		for _, picture := range r.pictures {
			frames += picture.frames
		}
		if frames != 1+((r.To-r.From)*fps-1)/rate {
			t.Fatalf("chapter %d has %d frames for %d samples", i+1, frames, r.To-r.From)
		}
		at = r.To
	}
	if at != track.Samples {
		t.Fatalf("chapters end at %d, want %d", at, track.Samples)
	}
	req.Scope, req.From, req.To = "selection", end+rate/2, track.Samples
	r := testcheck.Must(s.rendition(req))(t)
	last := s.Recorded[len(s.Recorded)-1]
	want := 22 + (end*fps-1)/rate - (last.From*fps+rate-1)/rate
	if len(r.pictures) != 1 || !r.pictures[0].base.hold || r.pictures[0].base.frame != want || r.pictures[0].base != full.pictures[len(full.pictures)-1].base {
		t.Fatalf("hold after sample %d shows %+v, want frame %d", end, r.pictures, want)
	}
}

// A change of matrix or range in a concatenated MP4 can restart
// downstream filters even if all the frames have the same dimensions.
func TestRecordingPictureColor(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx, dir := t.Context(), t.TempDir()
	img := image.NewRGBA(image.Rect(0, 0, 64, 64))
	draw.Draw(img, img.Bounds(), image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	portrait := m.keep(testcheck.Must(pngPicture(img))(t), media.PNGMediaType)
	// The color source uses limited-range BT.601 for the same red.
	testcheck.Must(ffmpeg(ctx, dir, "-f", "lavfi", "-i", "color=red:s=64x64:r=24", "-frames:v", "2",
		"-c:v", "libx264", "-colorspace", "smpte170m", "source.mp4"))(t)
	clip := m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, "source.mp4")))(t), media.MP4MediaType)
	var list strings.Builder
	r := rendition{Resolution: Resolution{64, 64}}
	for _, file := range []artifact.ID{portrait, clip, {}} {
		name, _, err := m.picture(ctx, dir, &r, pictureRange{base: layer{file: file}, frames: 2})
		testcheck.NoError(t, err)
		fmt.Fprintln(&list, "file", name)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "ranges"), []byte(list.String()), 0600))
	testcheck.Must(ffmpeg(ctx, dir, "-f", "concat", "-i", "ranges", "-c", "copy", "joined.mp4"))(t)
	tags := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Dir: dir, Path: "ffprobe", Args: []string{
		"-v", "error", "-show_entries", "frame=color_range,color_space,color_transfer,color_primaries", "-of", "csv=p=0", "joined.mp4",
	}}))(t)
	if strings.Count(string(tags), "tv,bt709,bt709,bt709") != 6 {
		t.Errorf("color changed at a cut: %s", tags)
	}
	// Check the actual luma as well as the tags. Limited-range red
	// rounds to 16 + 219*0.2126 = 63 in BT.709, versus 81 in BT.601.
	testcheck.Must(ffmpeg(ctx, dir, "-i", "joined.mp4", "-vf", "extractplanes=y", "-f", "rawvideo", "luma"))(t)
	y := testcheck.Must(os.ReadFile(filepath.Join(dir, "luma")))(t)
	if len(y) != 6*64*64 {
		t.Fatal("lost frames at the cut", len(y))
	}
	for i, want := range []int{63, 63, 63, 63, 16, 16} {
		if got := int(y[i*64*64+32*64+32]); got < want-2 || got > want+2 {
			t.Errorf("frame %d luma %d want %d", i, got, want)
		}
	}
}

func testChapterJoins(t *testing.T) {
	m := newServed(t)
	ctx, dir := t.Context(), t.TempDir()
	const frames = 24
	const samples = frames * mixRate / 24
	p := part{titles: []string{"Clock"}}
	p.runs = limitsNow().transition(0, frames, "", true)
	for i, extra := range []int{64, 1024, 0} {
		// Each take has a pulse at the midpoint and excess PCM at the end.
		source := fmt.Sprintf("aevalsrc='eq(n,24000)+gte(n,48000)':s=48000,atrim=end_sample=%d", samples+extra)
		testcheck.Must(ffmpeg(ctx, dir, "-f", "lavfi", "-i", "color=black:s=32x18:r=24:d=1",
			"-f", "lavfi", "-i", source, "-c:v", "libx264", "-c:a", "pcm_s16le", "input.mov"))(t)
		id := m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, "input.mov")))(t), media.MP4MediaType)
		shot := &Shot{}
		if i == 1 {
			shot.Opens = ByDissolve
		}
		over := -limitsNow().transition(frames, frames, shot.Opens, false)
		p.shots = append(p.shots, placed{shot: shot, clip: id, at: p.runs - over, runs: frames, over: over})
		p.runs += frames - over
	}
	file := filepath.Join(dir, "output.mov")
	testcheck.NoError(t, m.assemble(ctx, p, file))
	testcheck.Must(ffmpeg(ctx, dir, "-i", file, "-map", "0:a", "-ac", "1", "-f", "f32le", "sound"))(t)
	pcm := testcheck.Must(media.DecodeFloat32LE(testcheck.Must(os.ReadFile(filepath.Join(dir, "sound")))(t)))(t)
	if len(pcm) != p.runs*2000 {
		t.Errorf("joined %d samples, want %d", len(pcm), p.runs*2000)
	}
	var pulses, want []int
	for i, x := range pcm {
		if x != 0 {
			pulses = append(pulses, i)
		}
	}
	for _, s := range p.shots {
		want = append(want, s.at*2000+samples/2)
	}
	if !slices.Equal(pulses, want) {
		t.Errorf("%d pulses starting at %v, want %v", len(pulses), pulses[:min(len(pulses), 4)], want)
	}
	// The final muxer joins independently saved chapters using container
	// durations. A millisecond-rounded duration moves the next chapter.
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "chapters"), []byte("file output.mov\nfile output.mov\n"), 0600))
	data := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Dir: dir, Path: "ffprobe", Args: []string{
		"-v", "error", "-show_entries", "stream=time_base:frame=stream_index,pts,nb_samples", "-of", "json", "-f", "concat", "chapters",
	}}))(t)
	var probe struct {
		Streams []struct {
			TimeBase string `json:"time_base"`
		}
		Frames []struct {
			Stream  int `json:"stream_index"`
			PTS     int
			Samples int `json:"nb_samples"`
		}
	}
	testcheck.NoError(t, json.Unmarshal(data, &probe))
	var ticks int
	if len(probe.Streams) != 2 || probe.Streams[1].TimeBase != "1/48000" {
		t.Fatalf("unexpected tracks %+v", probe.Streams)
	}
	_, err := fmt.Sscanf(probe.Streams[0].TimeBase, "1/%d", &ticks)
	testcheck.NoError(t, err)
	next, pictures := 0, 0
	for _, f := range probe.Frames {
		if f.Stream == 0 {
			if f.PTS*24 != pictures*ticks {
				t.Fatalf("picture %d at %d/%d", pictures, f.PTS, ticks)
			}
			pictures++
			continue
		}
		if f.PTS != next {
			t.Fatalf("audio timestamp %d after %d samples", f.PTS, next)
		}
		next += f.Samples
	}
	if next != 2*len(pcm) || pictures != 2*p.runs {
		t.Fatalf("timestamps cover %d samples and %d frames, want %d and %d", next, pictures, 2*len(pcm), 2*p.runs)
	}
}

// Each stereo sample identifies its original position, including the first
// and last. The two repeated openings must be removed before AAC encoding.
func testOriginalMix(t *testing.T) {
	m := newServed(t)
	ctx, dir := t.Context(), t.TempDir()
	const rate = 44100
	film := Film{Script: Script{Title: "Clock"}, Production: Production{Mode: followAudio}}
	total := 0
	for i, skip := range []int{0, 64, 1024} {
		size := rate/4 + i
		expr := fmt.Sprintf("(n+%d)/65536", total-skip)
		source := fmt.Sprintf("aevalsrc='%s|-%s':s=44100,atrim=end_sample=%d", expr, expr, size+skip)
		testcheck.Must(ffmpeg(ctx, dir, "-f", "lavfi", "-i", source, "-c:a", "pcm_f32le", "piece.wav"))(t)
		file := m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, "piece.wav")))(t), media.WAVMediaType)
		total += size
		if i == 0 {
			film.Production.Recording = file
			continue
		}
		video := m.keep(clip(t, 7, i, 0), media.MP4MediaType)
		film.Production.Rehearsals = append(film.Production.Rehearsals, Rehearsal{
			ID: fmt.Sprint(i), Speaker: "reader", Mode: followAudio, Clip: video, Sound: file, Rate: rate, From: skip, To: size + skip,
		})
	}
	id := m.create(film).ID
	s := testcheck.Must(m.State(ctx, id))(t)
	req := OutputRequest{Revision: s.Revision, Scope: "selection", From: 1, To: total, Quality: "draft", Height: s.Output.Resolutions[0].Height}
	r := testcheck.Must(s.rendition(req))(t)
	if r.pictures[0].base.file.Valid() {
		t.Fatal("an appended rehearsal leaked into the unassigned recording")
	}
	// Resume from the saved sample bounds after the first picture checkpoint.
	work, cancel := context.WithCancel(ctx)
	defer cancel()
	if err := m.render(work, s, r, func(string) { cancel() }); !errors.Is(err, context.Canceled) {
		t.Fatalf("interrupt: %v", err)
	}
	s = testcheck.Must(m.State(ctx, id))(t)
	if s.Pending == nil || *s.Pending != req {
		t.Fatalf("lost pending selection: %+v", s.Pending)
	}
	s.Pending.Revision = s.Revision
	resumed := testcheck.Must(s.rendition(*s.Pending))(t)
	if !slices.Equal(resumed.pictures, r.pictures) {
		t.Fatal("resuming changed picture ranges")
	}
	_, reused, err := m.picture(ctx, filepath.Join(m.Folder, id), resumed, resumed.pictures[0])
	testcheck.NoError(t, err)
	if !reused {
		t.Fatal("lost checkpoint")
	}
	testcheck.NoError(t, m.soundtrackFile(ctx, dir, resumed))
	pcm := testcheck.Must(media.DecodeFloat32LE(testcheck.Must(os.ReadFile(filepath.Join(dir, "mix.f32")))(t)))(t)
	if len(pcm) != 2*(r.To-r.From) {
		t.Fatalf("got %d samples per channel", len(pcm)/2)
	}
	for i := range len(pcm) / 2 {
		want := float32(i+r.From) / 65536
		if pcm[2*i] != want || pcm[2*i+1] != -want {
			t.Fatalf("sample %d: got %v, want ±%g", i, pcm[2*i:2*i+2], want)
		}
	}
}
