package bookstudio

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"sort"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

// AudioSource is one original file, in upload order. A book can be larger than
// an attachment or even a store document. Only its individual parts need fit.
type AudioSource struct {
	Title string        `json:"title"`
	Parts []artifact.ID `json:"parts"`
}

// Every position counts sample frames from the start of the complete mix.
// Ranges are half-open. Gaps hold the picture while the mix keeps playing.
type AudioRange struct {
	Performance Performance `json:"performance,omitzero"`
	From        int         `json:"from"`
	To          int         `json:"to"`
	Speaker     string      `json:"speaker,omitzero" says:"Presenter ID, empty for a hold."`
	Text        string      `json:"text,omitzero"`
}

type AudioChapter struct {
	At    int    `json:"at"`
	Title string `json:"title"`
}

type AudioPiece struct {
	// Native source frame n lies at SourceStart + n * Rate / SourceRate on the project clock.
	SourceStart int         `json:"source_start,omitzero"`
	SourceRate  int         `json:"source_rate,omitzero"`
	Channels    int         `json:"channels,omitzero"`
	Offset      int         `json:"offset,omitzero"` // first source sample after conversion to the output rate
	File        artifact.ID `json:"file"`
	From        int         `json:"from"`
	To          int         `json:"to"`
	Peaks       []int       `json:"peaks,omitzero"`
}

// Soundtrack is measured on import, never supplied by an edit. Decoded pieces
// keep each seek bounded. Only the mix is heard, including during a hold.
type Soundtrack struct {
	Rate     int            `json:"rate"`
	Samples  int            `json:"samples"`
	Mix      []AudioPiece   `json:"mix"`
	Guide    []AudioPiece   `json:"guide,omitzero"`
	Chapters []AudioChapter `json:"chapters"`
}

func (st *Studio) checkRecording(ctx context.Context, f *Film, before Production) error {
	p := &f.Production
	if !p.Recording.Valid() && len(p.Sources) == 0 {
		f.Soundtrack = nil
		if len(p.Stem)+len(p.Ranges) != 0 || p.GuideOffset != 0 {
			return errors.New("choose a recording before adding a speech stem or ranges")
		}
		return nil
	}
	if f.Soundtrack == nil || p.Recording != before.Recording || !reflect.DeepEqual(p.Sources, before.Sources) {
		sources := p.Sources
		if len(sources) == 0 {
			sources = []AudioSource{{Title: "Recording", Parts: []artifact.ID{p.Recording}}}
		} else if len(sources[0].Parts) == 0 || p.Recording != sources[0].Parts[0] {
			return errors.New("the recording must start with the first source")
		}
		mix, err := st.soundtrack(ctx, sources, 0)
		if err != nil {
			return fmt.Errorf("recording: %w", err)
		}
		f.Soundtrack = mix
	}
	track := f.Soundtrack
	if p.GuideOffset != 0 && (len(p.Stem) == 0 || p.GuideOffset <= -track.Samples || p.GuideOffset >= track.Samples) {
		return errors.New("choose a speech stem and a guide offset shorter than the recording")
	}
	if len(p.Stem) == 0 {
		track.Guide = nil
	} else if track.Guide == nil || !reflect.DeepEqual(p.Stem, before.Stem) {
		guide, err := st.soundtrack(ctx, p.Stem, track.Rate)
		if err != nil {
			return fmt.Errorf("speech stem: %w", err)
		}
		if guide.Rate != track.Rate || guide.Samples != track.Samples {
			return fmt.Errorf("the speech stem must match the mix (%d samples at %d Hz)", track.Samples, track.Rate)
		}
		track.Guide = guide.Mix
	}
	// Move only the guide index. Recompute from its current origin on every
	// edit so repeated offsets, undo and a fresh import are equivalent.
	if len(track.Guide) > 0 {
		shift := p.GuideOffset - track.Guide[0].From
		for i := range track.Guide {
			track.Guide[i].SourceStart += shift
			track.Guide[i].From += shift
			track.Guide[i].To += shift
		}
	}
	slices.SortStableFunc(p.Ranges, func(a, b AudioRange) int { return cmp.Compare(a.From, b.From) })
	end := 0
	for _, r := range p.Ranges {
		if r.From < end || r.From >= r.To || r.To > track.Samples {
			return fmt.Errorf("choose non-overlapping ranges within the recording's %d samples", track.Samples)
		}
		if r.Speaker != "" && p.presenter(r.Speaker) == nil {
			return fmt.Errorf("choose a saved presenter for speaker %q", r.Speaker)
		}
		if r.Speaker == "" && (r.Performance.Listener != "" || len(r.Performance.Cues) != 0) {
			return errors.New("choose a speaker before directing a range")
		}
		if err := p.checkPerformance(r.Performance, r.Speaker, r.To-r.From); err != nil {
			return err
		}
		end = r.To
	}
	return nil
}

// Probe the ordered files before converting any of them. A native recording
// keeps its clock and mixed rates use the highest rate so none is decimated.
// The guide follows the already chosen clock of the mix.
func (st *Studio) soundtrack(ctx context.Context, sources []AudioSource, rate int) (*Soundtrack, error) {
	track := &Soundtrack{Rate: rate}
	waveform := rate == 0
	if waveform && len(sources) == 1 && len(sources[0].Parts) == 1 {
		id := sources[0].Parts[0]
		info, found, err := st.Store.Artifact(ctx, id)
		if err != nil {
			return nil, err
		}
		if !found {
			return nil, fmt.Errorf("the store has no recording %s", id)
		}
		if info.MediaType == media.WAVMediaType {
			data, _, err := st.file(ctx, id)
			if err != nil {
				return nil, err
			}
			track.Chapters = []AudioChapter{{0, cmp.Or(sources[0].Title, "Recording")}}
			return track, st.appendWAV(ctx, track, id, data, waveform)
		}
	}
	err := st.stored(ctx, nil, func(dir string) error {
		inputs := make([]recordingInput, len(sources))
		for i, source := range sources {
			in := &inputs[i]
			in.dir = filepath.Join(dir, strconv.Itoa(i))
			if err := source.prepare(ctx, st, in); err != nil {
				return fmt.Errorf("file %d: %w", i+1, err)
			}
			if waveform {
				track.Rate = max(track.Rate, in.Streams[0].Rate)
			}
		}
		for i, in := range inputs {
			track.Chapters = append(track.Chapters, AudioChapter{track.Samples, cmp.Or(sources[i].Title, "Recording")})
			if err := st.importAudio(ctx, in, track, waveform); err != nil {
				return fmt.Errorf("file %d: %w", i+1, err)
			}
			if err := os.RemoveAll(in.dir); err != nil {
				return err
			}
		}
		return nil
	})
	return track, err
}

func (st *Studio) appendWAV(ctx context.Context, track *Soundtrack, file artifact.ID, data []byte, waveform bool) error {
	audio, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
	if err != nil {
		return err
	}
	rate, channels := int(audio.Format.SampleRate), int(audio.Format.Channels)
	if track.Rate != 0 && track.Rate != rate {
		return fmt.Errorf("decoded recording has %d Hz, expected %d Hz", rate, track.Rate)
	}
	track.Rate = rate
	n := len(audio.Samples) / channels
	if n == 0 {
		return errors.New("the recording is empty")
	}
	piece := AudioPiece{SourceRate: rate, SourceStart: track.Samples, Channels: channels, File: file, From: track.Samples, To: track.Samples + n}
	if waveform {
		// One peak per output pixel, across channels so opposite phases never cancel.
		piece.Peaks = make([]int, min(n, limitsNow().Width.count()))
	}
	for i, x := range audio.Samples {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return errors.New("the recording contains a non-finite sample")
		}
		if waveform {
			bin := i / channels * len(piece.Peaks) / n
			piece.Peaks[bin] = max(piece.Peaks[bin], int(math.Round(100*min(1, math.Abs(float64(x))))))
		}
	}
	// Published speech is an output. The video client needs a file even
	// for a complete selection. Production keeps the original output ID.
	if file.Kind() != artifact.KindFile {
		piece.File, err = st.keepFile(ctx, data, media.WAVMediaType)
		if err != nil {
			return err
		}
	}
	track.Mix = append(track.Mix, piece)
	track.Samples = piece.To
	return nil
}

type recordingInput struct {
	dir     string
	wav     artifact.ID
	Streams []struct {
		Rate     int `json:"sample_rate,string"`
		Channels int
		Start    float64 `json:"start_time,string"`
		Duration float64 `json:"duration,string"`
		Codec    string  `json:"codec_name"`
	}
	Format struct {
		Start float64 `json:"start_time,string"`
	}
	Chapters []struct {
		Start float64 `json:"start_time,string"`
		Tags  struct{ Title string }
	}
}

// Only local media containers, never playlists or external references.
func recordingOptions() []string {
	return []string{"-protocol_whitelist", "file", "-format_whitelist", "mov,mp3,flac,wav,matroska,ogg", "-i", "source"}
}

func (source AudioSource) prepare(ctx context.Context, st *Studio, in *recordingInput) error {
	if len(source.Parts) == 0 {
		return errors.New("an audio file has no parts")
	}
	if err := os.Mkdir(in.dir, folderMode); err != nil {
		return err
	}
	input, err := os.Create(filepath.Join(in.dir, "source"))
	if err != nil {
		return err
	}
	var kind string
	for _, id := range source.Parts {
		data, typ, err := st.file(ctx, id)
		if err != nil {
			return errors.Join(err, input.Close())
		}
		mediaFile := strings.HasPrefix(typ, "audio/") || typ == media.MP4MediaType || typ == media.WebMMediaType
		if !mediaFile || kind != "" && kind != typ {
			return errors.Join(errors.New("choose one audio or video file per source"), input.Close())
		}
		kind = typ
		if _, err := input.Write(data); err != nil {
			return errors.Join(err, input.Close())
		}
	}
	if err := input.Close(); err != nil {
		return err
	}
	if kind == media.WAVMediaType && len(source.Parts) == 1 {
		in.wav = source.Parts[0]
	}
	args := []string{"-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels,start_time,duration,codec_name:format=start_time:chapter=start_time:chapter_tags=title", "-of", "json"}
	info, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Dir: in.dir, Path: "ffprobe", Args: append(args, recordingOptions()...)})
	if err != nil {
		return fmt.Errorf("read audio stream: %w: %s", err, info)
	}
	if err := json.Unmarshal(info, in); err != nil {
		return err
	}
	if len(in.Streams) == 0 || in.Streams[0].Rate <= 0 || in.Streams[0].Channels <= 0 {
		return errors.New("no audio stream")
	}
	return nil
}

func (st *Studio) importAudio(ctx context.Context, in recordingInput, track *Soundtrack, waveform bool) error {
	start, stream := track.Samples, in.Streams[0]
	if in.wav.Valid() && stream.Rate == track.Rate {
		data, err := artifact.ReadContentFile(filepath.Join(in.dir, "source"))
		if err != nil {
			return err
		}
		return st.appendWAV(ctx, track, in.wav, data, waveform)
	}
	// First PTS is relative to the container, so delayed audio in a clip
	// gains silence but a standalone MP3's encoder delay is not replayed.
	delay := int(math.Round((stream.Start - in.Format.Start) * float64(track.Rate)))
	filter := fmt.Sprintf("aresample=%d:first_pts=0", track.Rate)
	pcm := strings.HasPrefix(stream.Codec, "pcm_")
	if stream.Duration > 0 && (pcm || stream.Codec == "aac" || stream.Codec == "alac" || stream.Codec == "flac") {
		// Recover the native frame count before changing clocks. Trim AAC
		// packet padding and flush even PCM shorter than the resampler.
		frames := math.Round(stream.Duration * float64(stream.Rate))
		end := delay + int(math.Round(frames*float64(track.Rate)/float64(stream.Rate)))
		if pcm && stream.Rate != track.Rate {
			filter = "apad," + filter
		}
		filter += fmt.Sprintf(",atrim=end_sample=%d", end)
	}
	// Reserve a packet and the header by targeting half a document.
	seconds := artifact.MaxContentBytes / 2 / 4 / stream.Channels / track.Rate
	if seconds == 0 {
		return errors.New("audio packet exceeds the storage limit")
	}
	args := append([]string{"-xerror"}, recordingOptions()...)
	if _, err := ffmpeg(ctx, in.dir, append(args, "-map", "0:a:0", "-af", filter, "-c:a", "pcm_f32le", "-f", "segment", "-segment_time", strconv.Itoa(seconds), "%09d.wav")...); err != nil {
		return err
	}
	pieces, err := filepath.Glob(filepath.Join(in.dir, "*.wav"))
	if err != nil {
		return err
	}
	if len(pieces) == 0 {
		return errors.New("no decoded audio")
	}
	for _, path := range pieces {
		data, err := artifact.ReadContentFile(path)
		if err != nil {
			return err
		}
		if err := st.appendWAV(ctx, track, artifact.ID{}, data, waveform); err != nil {
			return err
		}
		piece := &track.Mix[len(track.Mix)-1]
		piece.SourceRate, piece.SourceStart = stream.Rate, start+delay
	}
	for i, c := range in.Chapters {
		at := start + int(math.Round(c.Start*float64(track.Rate)))
		if at < start || at >= track.Samples {
			continue
		}
		title := cmp.Or(c.Tags.Title, fmt.Sprintf("Chapter %d", i+1))
		if last := &track.Chapters[len(track.Chapters)-1]; last.At == at {
			last.Title = title
		} else if last.At < at {
			track.Chapters = append(track.Chapters, AudioChapter{at, title})
		}
	}
	return nil
}

func (track *Soundtrack) pieces(from, to int, guide bool) []AudioPiece {
	files := track.Mix
	if guide && len(track.Guide) > 0 {
		files = track.Guide
	}
	begin := sort.Search(len(files), func(i int) bool { return files[i].To > from })
	end := sort.Search(len(files), func(i int) bool { return files[i].From >= to })
	return files[begin:end]
}

// Select by native sample index, across file boundaries if needed. A complete
// piece already has the exact identity accepted by the video client.
func (st *Studio) selection(ctx context.Context, track *Soundtrack, from, to int, guide bool) (Made, error) {
	if from < 0 || to <= from || to > track.Samples || float64(to-from) > limitsNow().room(false)*float64(track.Rate) {
		return Made{}, fmt.Errorf("select a range within the recording up to %.2f seconds", limitsNow().room(false))
	}
	pieces := track.pieces(from, to, guide)
	made := Made{Seconds: float64(to-from) / float64(track.Rate)}
	if len(pieces) == 1 && pieces[0].From == from && pieces[0].To == to {
		made.File = pieces[0].File
		return made, nil
	}
	if len(pieces) == 0 {
		wav, err := media.EncodeWAVPCM16(make([]float32, to-from), track.Rate)
		if err != nil {
			return Made{}, err
		}
		made.File, err = st.keepFile(ctx, wav, media.WAVMediaType)
		return made, err
	}
	if len(pieces) == 1 && from >= pieces[0].From && to <= pieces[0].To {
		piece := pieces[0]
		data, _, err := st.file(ctx, piece.File)
		if err != nil {
			return Made{}, err
		}
		audio, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
		if err != nil {
			return Made{}, err
		}
		if audio.Format.Channels == 1 {
			part := audio.Samples[from-piece.From : to-piece.From]
			if !slices.ContainsFunc(part, func(x float32) bool { return float32(int16(x*32768)) != x*32768 }) {
				wav, err := media.EncodeWAVPCM16(part, track.Rate)
				if err != nil {
					return Made{}, err
				}
				made.File, err = st.keepFile(ctx, wav, media.WAVMediaType)
				return made, err
			}
		}
	}
	var files []artifact.ID
	var args, filters, labels []string
	// concat otherwise adopts the first input's layout, even when a later
	// stereo clip follows a mono reading.
	channels := 0
	for _, p := range pieces {
		channels = max(channels, p.Channels)
	}
	for i, p := range pieces {
		files = append(files, p.File)
		args = append(args, "-i", p.File.DigestHex())
		labels = append(labels, fmt.Sprintf("[a%d]", i))
		layout := ""
		if p.Channels < channels {
			layout = fmt.Sprintf(",aformat=channel_layouts=%dc", channels)
		}
		filters = append(filters, fmt.Sprintf("[%d:a]atrim=start_sample=%d:end_sample=%d,asetpts=PTS-STARTPTS%s%s", i, max(0, from-p.From), min(to, p.To)-p.From, layout, labels[i]))
	}
	// A shifted guide can begin or end inside this interval. Pad it on
	// the project sample clock without moving or extending the mix.
	padding := ""
	if delay := pieces[0].From - from; delay > 0 {
		padding = fmt.Sprintf(",adelay=%dS:all=1", delay)
	}
	if pieces[len(pieces)-1].To < to {
		padding += fmt.Sprintf(",apad=whole_len=%d", to-from)
	}
	filters = append(filters, fmt.Sprintf("%sconcat=n=%d:v=0:a=1%s[out]", strings.Join(labels, ""), len(labels), padding))
	err := st.stored(ctx, files, func(dir string) error {
		if _, err := ffmpeg(ctx, dir, append(args, "-filter_complex", strings.Join(filters, ";"), "-map", "[out]", "-c:a", "pcm_f32le", "selection.wav")...); err != nil {
			return err
		}
		data, err := artifact.ReadContentFile(filepath.Join(dir, "selection.wav"))
		if err != nil {
			return err
		}
		made.File, err = st.keepFile(ctx, data, media.WAVMediaType)
		return err
	})
	return made, err
}

// RecordedShot points into the mix, including when a separate stem drives
// the lips. Editing the caption or moving another range cannot invalidate it.
type RecordedShot struct {
	TakeKey  string      `json:"take_key,omitzero"`
	Approved bool        `json:"approved"`
	From     int         `json:"from"`
	To       int         `json:"to"`
	Raw      artifact.ID `json:"raw,omitzero"`
	Clip     artifact.ID `json:"clip,omitzero"`
	Skip     int         `json:"skip,omitzero"` // samples repeated at the front of this clip
}

// framesCovering locates the first frame at or after a sample boundary.
func framesCovering(samples, rate, fps int) int {
	return (samples*fps + rate - 1) / rate
}

// End every non-final take on an exact decoder boundary. Of the
// boundaries that need the same number of remaining draws, prefer the
// quietest point in the mix. All offsets count samples in the source.
// Return the last sample boundary and the frame limit of the draw.
func (track *Soundtrack) takeEnd(r AudioRange, start int) (int, int) {
	l := limitsNow()
	fps := l.FramesPerSecond.count()
	clock := media.AvatarClock{FPS: fps, SampleRate: track.Rate, Samples: r.To - r.From}
	clock.VisibleFrames = framesCovering(clock.Samples, track.Rate, fps)
	last := start + l.LongestClipFrames.count()
	if last >= clock.VisibleFrames {
		return r.To, last
	}
	advance := l.LongestClipFrames.count() - l.HeldFrames.count()
	draws := (clock.VisibleFrames - last + advance - 1) / advance
	first := max(start+l.ShortestClipFrames.count(), clock.VisibleFrames-draws*advance)
	best, level := last, math.MaxInt
	for frame := last; frame >= first; frame -= l.ClipFramesStep.count() {
		at := r.From + clock.SampleAt(frame)
		pieces := track.pieces(at, at+1, false)
		if len(pieces) == 0 || len(pieces[0].Peaks) == 0 {
			continue
		}
		p := pieces[0]
		if peak := p.Peaks[(at-p.From)*len(p.Peaks)/(p.To-p.From)]; peak < level {
			best, level = frame, peak
		}
	}
	return r.From + clock.SampleAt(best), best
}

func (f *Film) recorded() ([]RecordedShot, []Step, error) {
	track := f.Soundtrack
	var shots []RecordedShot
	var steps []Step
	for _, r := range f.Production.Ranges {
		if r.Speaker == "" {
			continue
		}
		p := f.Production.presenter(r.Speaker)
		if p == nil {
			return nil, nil, fmt.Errorf("no presenter %q", r.Speaker)
		}
		portrait, _, _, err := f.presenterPicture(p)
		if err != nil || !portrait.Valid() || f.Production.Avatar == "" {
			steps = append(steps, Step{Stage: Filming, Name: r.Speaker, Waits: "Choose a portrait and an avatar video recipe for " + r.Speaker + "."})
			continue
		}
		other, err := f.listener(p, r.Performance.Listener)
		if err != nil {
			steps = append(steps, Step{Stage: Filming, Name: r.Speaker, Waits: err.Error()})
			continue
		}
		var previous *Take
		for next, frame := r.From, 0; next < r.To; {
			from := next
			request := f.presenterRequest(p, portrait, artifact.ID{})
			if previous != nil {
				if !previous.Tail.Valid() || previous.Drift == nil {
					return nil, nil, errors.New("the previous shot did not save its continuation")
				}
				request.Mode, request.Overlap, request.Tail, request.Drift = "continue", limitsNow().HeldFrames.count(), previous.Tail, previous.Drift
			}
			start := frame - request.Overlap
			to, last := track.takeEnd(r, start)
			// Both ends are on the range clock. Where fractional samples
			// straddle a draw, shorten only the repeated guide by one
			// sample so the decoder never rounds up to an extra frame.
			skip := min(request.Overlap*track.Rate/request.FPS, (last-start)*track.Rate/request.FPS-(to-from))
			begin := from - skip
			frame = last
			request.Prompt = r.Performance.Prompt(p.Framing, begin-r.From, to-r.From, track.Rate)
			next = to
			request.SaveTail = to < r.To
			var files []artifact.ID
			pieces := track.pieces(begin, to, true)
			for _, piece := range pieces {
				files = append(files, piece.File)
			}
			offset := track.Rate // a fully silent guide needs only the rate and length
			if len(pieces) > 0 {
				offset = begin - pieces[0].From
			}
			rawKey, err := digest(files, offset, to-begin, request)
			if err != nil {
				return nil, nil, err
			}
			key := fmt.Sprintf("recording/%d", from)
			shot := RecordedShot{From: from, To: to, Skip: skip}
			asked := rawKey
			raw := find(f.Takes[key], func(t *Take) bool { return t.Asked == rawKey })
			if raw != nil {
				shot.Raw = raw.Clip
				asked, err = p.placement(rawKey, other)
				if err != nil {
					return nil, nil, err
				}
				if placed := find(f.Takes[key], func(t *Take) bool { return t.Asked == asked }); placed != nil {
					shot.Clip = placed.Clip
				}
			}
			shot.TakeKey = key + "/" + asked
			shot.Approved = shot.Clip.Valid() && f.Keep[shot.TakeKey] == shot.Clip.String()
			shots = append(shots, shot)
			if !shot.Clip.Valid() {
				step := Step{Stage: Filming, Name: fmt.Sprintf("%s · samples %d–%d", r.Speaker, from, to), key: key + asked}
				if raw == nil {
					step.visual = request.work(framesCovering(to-begin, track.Rate, request.FPS))
				}
				step.do = func(ctx context.Context, st *Studio, film *Film, _ func(string)) (func(*Film) error, error) {
					var take Take
					var err error
					if raw != nil {
						take, err = st.PlacePresenter(ctx, *raw, p, other)
					} else {
						audio, e := st.selection(ctx, track, begin, to, true)
						if e != nil {
							return nil, e
						}
						request.DrivingAudio = audio.File
						take, err = st.film(ctx, request)
					}
					if err != nil {
						return nil, err
					}
					take.Asked = asked
					return func(now *Film) error {
						now.Takes[key] = append(now.Takes[key], take)
						return nil
					}, nil
				}
				steps = append(steps, step)
			}
			if raw == nil {
				break
			} // the next shot's key includes this take's actual tail
			previous = raw
		}
	}
	if len(shots) == 0 && len(steps) == 0 {
		steps = append(steps, Step{Stage: Filming, Name: f.Script.Title, Waits: "Assign a speaker to a range to animate the recording."})
	}
	return shots, steps, nil
}

// longLine uses the accepted audition as a recording. Keep each completed
// draw in the film so interruption or a layout change costs no redraw.
// Only the joined performance gets a background and an approval.
func (st *Studio) longLine(ctx context.Context, f *Film, p Presenter, audio artifact.ID, cues []PerformanceCue, say func(string)) (Take, error) {
	data, _, err := st.file(ctx, audio)
	if err != nil {
		return Take{}, err
	}
	track := new(Soundtrack)
	if err := st.appendWAV(ctx, track, audio, data, true); err != nil {
		return Take{}, err
	}
	line := *f
	line.Soundtrack = track
	p.Layout, p.Background = "full", artifact.ID{}
	line.Production.Presenters = []Presenter{p}
	// Script directions count 48 kHz samples. Convert once before the
	// recording planner clips cues against each draw and its held opening.
	r := AudioRange{Speaker: p.ID, To: track.Samples}
	for _, c := range cues {
		c.From = (c.From*track.Rate + mixRate/2) / mixRate
		c.To = (c.To*track.Rate + mixRate/2) / mixRate
		r.Performance.Cues = append(r.Performance.Cues, c)
	}
	line.Production.Ranges = []AudioRange{r}
	for {
		shots, steps, err := line.recorded()
		if err != nil {
			return Take{}, err
		}
		if len(steps) == 0 {
			return st.joinLine(ctx, audio, shots, track)
		}
		step := steps[0]
		if step.Waits != "" {
			return Take{}, errors.New(step.Waits)
		}
		say(step.Name)
		save, err := step.do(ctx, st, &line, say)
		if err != nil {
			return Take{}, err
		}
		saved, err := st.change(ctx, f.ID, func(now *Film) error {
			if now.Revision != f.Revision {
				return ErrChanged
			}
			return save(now)
		}, (*Film).follows)
		if err != nil {
			return Take{}, err
		}
		line.Takes, f.Revision = saved.Takes, saved.Revision
	}
}

func (st *Studio) joinLine(ctx context.Context, audio artifact.ID, shots []RecordedShot, track *Soundtrack) (Take, error) {
	files := []artifact.ID{audio}
	args := []string{"-i", audio.DigestHex()}
	var graph, inputs strings.Builder
	fps := limitsNow().FramesPerSecond.count()
	for i, shot := range shots {
		files = append(files, shot.Clip)
		args = append(args, "-i", shot.Clip.DigestHex())
		first := framesCovering(shot.Skip, track.Rate, fps)
		fmt.Fprintf(&graph, "[%d:v]trim=start_frame=%d,setpts=PTS-STARTPTS[v%d];", i+1, first, i)
		fmt.Fprintf(&inputs, "[v%d]", i)
	}
	// Round once on the original clock. A decoder boundary between two
	// samples can make separately rounded clips one frame too long.
	take := Take{Frames: framesCovering(track.Samples, track.Rate, fps)}
	fmt.Fprintf(&graph, "%sconcat=n=%d:v=1:a=0,trim=end_frame=%d[v]", inputs.String(), len(shots), take.Frames)
	args = append(args, "-filter_complex", graph.String(), "-map", "[v]", "-map", "0:a:0", "-c:a", "aac")
	args = append(args, strings.Fields(encode)...)
	err := st.stored(ctx, files, func(dir string) error {
		if _, err := ffmpeg(ctx, dir, append(args, "line.mp4")...); err != nil {
			return err
		}
		data, err := os.ReadFile(filepath.Join(dir, "line.mp4"))
		if err != nil {
			return err
		}
		shape, err := media.DecodeMP4Shape(data)
		if err != nil {
			return err
		}
		if shape.Frames != take.Frames {
			return fmt.Errorf("continued line has %d frames, want %d", shape.Frames, take.Frames)
		}
		take.Clip, err = st.keepFile(ctx, data, media.MP4MediaType)
		return err
	})
	return take, err
}
