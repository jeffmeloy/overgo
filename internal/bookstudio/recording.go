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
	"overgo/internal/recipecontract"
)

// AudioSource is one original file, in upload order. A book can be larger than
// an attachment or even a store document. Only its individual parts need fit.
type AudioSource struct {
	Title string        `json:"title"`
	Parts []artifact.ID `json:"parts"`
}

type SpeakerGuide struct {
	Speaker          string                     `json:"speaker"`
	Sources          []AudioSource              `json:"sources,omitzero"`
	Channel          int                        `json:"channel,omitzero" says:"One-based microphone channel from the original mix instead of separate guide files."`
	StereoDifference bool                       `json:"stereo_difference,omitzero" says:"Subtract right from left with equal weights unless a background interval sets the balance."`
	Background       *recipecontract.SampleSpan `json:"background,omitzero" says:"An interval of stereo backing without this presenter, in project samples."`
}

// Every position counts sample frames from the start of the complete mix.
// Ranges are half-open. Gaps hold the picture while the mix keeps playing.
type AudioRange struct {
	Performance Performance `json:"performance,omitzero"`
	From        int         `json:"from"`
	To          int         `json:"to"`
	Speaker     string      `json:"speaker,omitzero" says:"Presenter ID, empty for a hold."`
	Overlap     string      `json:"overlap,omitzero" says:"A second presenter speaking simultaneously, with a separate guide."`
	Text        string      `json:"text,omitzero"`
	Words       []WordCue   `json:"words,omitzero" says:"Word subtitles on the original recording clock, instead of one caption for the whole range."`
}

type WordCue struct {
	From int    `json:"from"`
	To   int    `json:"to"`
	Text string `json:"text"`
}

type AudioChapter struct {
	At    int    `json:"at"`
	Title string `json:"title"`
}

// Sections mark the mix independently of speaker changes, even across files.
// A repeat has its own bounds. Beat offsets travel with the section.
type AudioSection struct {
	Title string `json:"title"`
	From  int    `json:"from"`
	To    int    `json:"to"`
	Beats []int  `json:"beats,omitzero" says:"Increasing sample offsets from the start of the section."`
}

type AudioPiece struct {
	// Native source frame n lies at SourceStart + n * Rate / SourceRate on the project clock.
	Native      artifact.ID `json:"native,omitzero"` // single-file source before decoding or resampling
	SourceStart int         `json:"source_start,omitzero"`
	SourceRate  int         `json:"source_rate,omitzero"`
	Channels    int         `json:"channels,omitzero"`
	Offset      int         `json:"offset,omitzero"` // first source sample after conversion to the output rate
	File        artifact.ID `json:"file"`
	MonoSignal  string      `json:"mono_signal,omitzero" says:"Digest of mono samples with the first nonzero sample made positive for polarity-independent guide comparison."`
	Silent      bool        `json:"silent,omitzero" says:"Every sample of this mono piece rounds to zero in PCM16."`
	From        int         `json:"from"`
	To          int         `json:"to"`
	Peaks       []int       `json:"peaks,omitzero"`
}

// Soundtrack is measured on import, never supplied by an edit. Decoded pieces
// keep each seek bounded. Only the mix is heard, including during a hold.
type Soundtrack struct {
	Rate     int                     `json:"rate"`
	Samples  int                     `json:"samples"`
	Mix      []AudioPiece            `json:"mix"`
	Guide    []AudioPiece            `json:"guide,omitzero"`
	Guides   map[string][]AudioPiece `json:"guides,omitzero"`
	Chapters []AudioChapter          `json:"chapters"`
}

func (st *Studio) checkRecording(ctx context.Context, f *Film, before Production) error {
	p := &f.Production
	if !p.Recording.Valid() && len(p.Sources) == 0 {
		f.Soundtrack = nil
		if len(p.Stem)+len(p.Ranges)+len(p.Guides)+len(p.Sections) != 0 || p.GuideOffset != 0 {
			return errors.New("choose a recording before adding a speech stem, ranges or sections")
		}
		return nil
	}
	if f.Soundtrack == nil || p.Recording != before.Recording || !reflect.DeepEqual(p.Sources, before.Sources) {
		// Titles can change without moving a word. A replacement or
		// reorder can have exactly the same duration as the old mix.
		if before.Recording.Valid() && slices.ContainsFunc(p.Ranges, func(r AudioRange) bool { return len(r.Words) > 0 }) &&
			(p.Recording != before.Recording || !slices.EqualFunc(p.Sources, before.Sources, func(a, b AudioSource) bool { return slices.Equal(a.Parts, b.Parts) })) {
			return errors.New("remove timed ranges before replacing the recording")
		}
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
	slices.SortStableFunc(p.Sections, func(a, b AudioSection) int { return cmp.Compare(a.From, b.From) })
	previous := 0
	for _, section := range p.Sections {
		if strings.TrimSpace(section.Title) == "" || section.From < previous || section.From >= section.To || section.To > track.Samples {
			return errors.New("choose named, non-overlapping sections within the recording")
		}
		last := -1
		for _, beat := range section.Beats {
			if beat <= last || beat >= section.To-section.From {
				return fmt.Errorf("place beats in increasing order inside %q", section.Title)
			}
			last = beat
		}
		previous = section.To
	}
	if p.GuideOffset != 0 && (len(p.Stem) == 0 || p.GuideOffset <= -track.Samples || p.GuideOffset >= track.Samples) {
		return errors.New("choose a speech stem and a guide offset shorter than the recording")
	}
	aligned := func(name string, sources []AudioSource) ([]AudioPiece, error) {
		guide, err := st.soundtrack(ctx, sources, track.Rate)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if guide.Rate != track.Rate || guide.Samples != track.Samples {
			return nil, fmt.Errorf("the %s must match the mix (%d samples at %d Hz)", name, track.Samples, track.Rate)
		}
		return guide.Mix, nil
	}
	if len(p.Stem) == 0 {
		track.Guide = nil
	} else if track.Guide == nil || !reflect.DeepEqual(p.Stem, before.Stem) {
		guide, err := aligned("speech stem", p.Stem)
		if err != nil {
			return err
		}
		track.Guide = guide
	}
	var guides map[string][]AudioPiece
	if len(p.Guides) != 0 {
		guides = make(map[string][]AudioPiece, len(p.Guides))
	}
	for _, g := range p.Guides {
		if g.Background != nil && !g.StereoDifference {
			return errors.New("select stereo subtraction to match a background")
		}
		fromMix := g.Channel != 0 || g.StereoDifference
		if p.presenter(g.Speaker) == nil || g.Speaker == "" || guides[g.Speaker] != nil || (len(g.Sources) > 0) == fromMix || g.Channel != 0 && g.StereoDifference {
			return errors.New("choose one guide source per saved presenter")
		}
		old := find(before.Guides, func(old *SpeakerGuide) bool { return old.Speaker == g.Speaker })
		pieces := track.Guides[g.Speaker]
		if pieces == nil || old == nil || !reflect.DeepEqual(g, *old) {
			var err error
			if fromMix {
				pieces, err = st.channelGuide(ctx, track, g)
			} else {
				pieces, err = aligned("guide for "+g.Speaker, g.Sources)
			}
			if err != nil {
				return err
			}
		}
		guides[g.Speaker] = pieces
	}
	track.Guides = guides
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
		last := r.From
		for _, w := range r.Words {
			if r.Text != "" || w.From < last || w.From >= w.To || w.To > r.To || len(strings.Fields(w.Text)) != 1 || w.Text != strings.TrimSpace(w.Text) {
				return errors.New("use one word per ordered, non-overlapping subtitle inside the range or one range transcript")
			}
			last = w.To
		}
		if r.Speaker != "" && p.presenter(r.Speaker) == nil {
			return fmt.Errorf("choose a saved presenter for speaker %q", r.Speaker)
		}
		if r.Overlap != "" && (r.Speaker == "" || r.Speaker == r.Overlap || p.presenter(r.Overlap) == nil || r.Performance.Listener != "") {
			return errors.New("choose two different speaking presenters without a silent listener for an overlap")
		}
		if r.Speaker == "" && (r.Performance.Listener != "" || r.Performance.NeutralPrompt || len(r.Performance.Cues) != 0) {
			return errors.New("choose a speaker before directing a range")
		}
		if err := p.checkPerformance(r.Performance, r.Speaker, r.To-r.From); err != nil {
			return err
		}
		end = r.To
	}
	if p.Mode == followAudio && len(p.Sections) != 0 && len(p.Cuts) != 0 && len(f.Sequences[followAudio]) == 0 &&
		slices.Equal(p.Cuts, before.Cuts) && !reflect.DeepEqual(p.Ranges, before.Ranges) {
		view := State{Film: *f}
		var err error
		view.Recorded, _, err = f.recorded()
		if err != nil {
			return err
		}
		view.readerScreens()
		view.includeGaps()
		p.Cuts = view.recordingCuts()
	}
	return nil
}

// Adding a line can divide a single instrumental hold into three screens.
// Before any sequence edits, recording shot IDs identify absolute samples.
// Keep each part of an existing insert on those same samples of both sources.
func (s *State) recordingCuts() []PictureCut {
	var result []PictureCut
	for _, cut := range s.Production.Cuts {
		key, recording := strings.CutPrefix(cut.Shot, "recording/")
		at, err := strconv.Atoi(key)
		if !recording || err != nil || at < 0 || at >= s.Soundtrack.Samples || cut.To > s.Soundtrack.Samples-at {
			result = append(result, cut)
			continue
		}
		from, to := at+cut.From, at+cut.To
		i := sort.Search(len(s.Screens), func(i int) bool { return s.Screens[i].At+s.Screens[i].Samples > from })
		for _, screen := range s.Screens[i:] {
			if screen.At >= to {
				break
			}
			part := cut
			part.Shot = screen.Shot
			part.From, part.To = max(0, from-screen.At), min(screen.Samples, to-screen.At)
			part.Offset += max(0, screen.At-from)
			result = append(result, part)
		}
	}
	slices.SortStableFunc(result, func(a, b PictureCut) int { return cmp.Compare(a.From, b.From) })
	return result
}

// Probe the ordered files before converting any of them. A native recording
// keeps its clock and mixed rates use the highest rate so none is decimated.
// The guide follows the already chosen clock of the mix.
func (st *Studio) soundtrack(ctx context.Context, sources []AudioSource, rate int) (*Soundtrack, error) {
	track := &Soundtrack{Rate: rate}
	isMix := rate == 0
	if isMix && len(sources) == 1 && len(sources[0].Parts) == 1 {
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
			return track, st.appendWAV(ctx, track, id, data)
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
			if isMix {
				track.Rate = max(track.Rate, in.Streams[0].Rate)
			}
		}
		for i, in := range inputs {
			track.Chapters = append(track.Chapters, AudioChapter{track.Samples, cmp.Or(sources[i].Title, "Recording")})
			first := len(track.Mix)
			if err := st.importAudio(ctx, in, track); err != nil {
				return fmt.Errorf("file %d: %w", i+1, err)
			}
			if parts := sources[i].Parts; isMix && len(parts) == 1 && parts[0] != track.Mix[first].File && (in.wav.Valid() || in.Streams[0].Codec == "flac") {
				for j := first; j < len(track.Mix); j++ {
					track.Mix[j].Native = parts[0]
				}
			}
			if err := os.RemoveAll(in.dir); err != nil {
				return err
			}
		}
		return nil
	})
	return track, err
}

func (st *Studio) appendWAV(ctx context.Context, track *Soundtrack, file artifact.ID, data []byte) error {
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
	// One peak per output pixel, across channels so opposite phases never cancel.
	piece.Peaks = make([]int, min(n, limitsNow().Width.count()))
	var polarity float32
	// A fitted stereo difference may leave only float rounding noise.
	// Require a sample that survives the editor's PCM16 conversion.
	// Keep both the guide and its identity at their original precision.
	piece.Silent = channels == 1
	for i, x := range audio.Samples {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return errors.New("the recording contains a non-finite sample")
		}
		bin := i / channels * len(piece.Peaks) / n
		piece.Peaks[bin] = max(piece.Peaks[bin], int(math.Round(100*min(1, math.Abs(float64(x))))))
		// The decoded slice is private. Change only this comparison copy,
		// preserving relative signs and treating either signed zero alike.
		if channels == 1 {
			if x == 0 {
				audio.Samples[i] = 0
				continue
			}
			if polarity == 0 {
				polarity = float32(math.Copysign(1, float64(x)))
			}
			if piece.Silent && media.StoredPCM16(x) != 0 {
				piece.Silent = false
			}
			audio.Samples[i] = x * polarity
		}
	}
	if channels == 1 {
		piece.MonoSignal = media.SamplesSHA256(audio.Samples)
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

func (st *Studio) importAudio(ctx context.Context, in recordingInput, track *Soundtrack) error {
	start, stream := track.Samples, in.Streams[0]
	if in.wav.Valid() && stream.Rate == track.Rate {
		data, err := artifact.ReadContentFile(filepath.Join(in.dir, "source"))
		if err != nil {
			return err
		}
		return st.appendWAV(ctx, track, in.wav, data)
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
	first := len(track.Mix)
	if err := st.audioPieces(ctx, track, in.dir, stream.Channels, recordingOptions(), filter); err != nil {
		return err
	}
	for i := first; i < len(track.Mix); i++ {
		track.Mix[i].SourceRate, track.Mix[i].SourceStart = stream.Rate, start+delay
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

// Learn one relative level from a pause, never from the words to preserve.
// Each half must predict the other better than equal subtraction or keeping
// the quieter channel. This checks the pause, not the rest of the recording.
func (st *Studio) backgroundBalance(ctx context.Context, track *Soundtrack, span recipecontract.SampleSpan) (float64, error) {
	if span.Validate() != nil || span.End > uint64(track.Samples) {
		return 0, errors.New("select a background interval within the recording")
	}
	start, end := int(span.Start), int(span.End)
	mid := start + (end-start)/2
	type power struct{ left, right, cross float64 }
	var halves [2]power
	for _, p := range track.pieces(start, end, false) {
		data, _, err := st.file(ctx, p.File)
		if err != nil {
			return 0, err
		}
		audio, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
		if err != nil {
			return 0, err
		}
		if audio.Format.Channels != 2 || len(audio.Samples)/2 != p.To-p.From {
			return 0, errors.New("background no longer matches the stereo recording")
		}
		for i := max(start, p.From); i < min(end, p.To); i++ {
			j := 2 * (i - p.From)
			l, r := float64(audio.Samples[j]), float64(audio.Samples[j+1])
			h := &halves[0]
			if i >= mid {
				h = &halves[1]
			}
			h.left += l * l
			h.right += r * r
			h.cross += l * r
		}
	}
	leftLouder := halves[0].left > halves[0].right
	if leftLouder {
		for i := range halves {
			h := &halves[i]
			h.left, h.right = h.right, h.left
		}
	}
	var loud, cross float64
	for i, h := range halves {
		other := halves[1-i]
		if h.left == 0 || h.right == 0 {
			return 0, errors.New("select backing audible on both channels throughout the pause")
		}
		// Fit left = gain * right by least squares after putting the
		// louder channel on the right. Preserve the original polarity.
		gain := h.cross / h.right
		residual := other.left - 2*gain*other.cross + gain*gain*other.right
		if !(gain > 0 && gain < 1 && residual < min(other.left, other.left+other.right-2*other.cross)) {
			return 0, errors.New("select steady backing at different levels on both sides or use plain stereo difference")
		}
		cross += h.cross
		loud += h.right
	}
	// The absolute weights sum to one, even on opposite full-scale inputs.
	if leftLouder {
		return cross / (loud + cross), nil
	}
	return loud / (loud + cross), nil
}

// Extract a mono guide from each decoded piece. These are already on
// the project clock, including container delay and resampling.
func (st *Studio) channelGuide(ctx context.Context, track *Soundtrack, source SpeakerGuide) ([]AudioPiece, error) {
	var filter string
	if source.StereoDifference {
		if slices.ContainsFunc(track.Mix, func(p AudioPiece) bool { return p.Channels != 2 }) {
			return nil, errors.New("stereo difference needs two channels throughout the recording")
		}
		left := 0.5
		if source.Background != nil {
			var err error
			left, err = st.backgroundBalance(ctx, track, *source.Background)
			if err != nil {
				return nil, err
			}
		}
		filter = fmt.Sprintf("pan=mono|c0=%.17f*c0-%.17f*c1", left, 1-left)
	} else {
		if source.Channel < 1 || slices.ContainsFunc(track.Mix, func(p AudioPiece) bool { return p.Channels < max(2, source.Channel) }) {
			return nil, errors.New("choose a channel present throughout the multichannel recording")
		}
		filter = fmt.Sprintf("pan=mono|c0=c%d", source.Channel-1)
	}
	guide := &Soundtrack{Rate: track.Rate}
	for _, piece := range track.Mix {
		err := st.stored(ctx, []artifact.ID{piece.File}, func(dir string) error {
			return st.audioPieces(ctx, guide, dir, 1, []string{"-i", piece.File.DigestHex()}, filter)
		})
		if err != nil {
			return nil, err
		}
		if guide.Samples != piece.To {
			return nil, errors.New("channel guide changed the recording length")
		}
	}
	if source.StereoDifference && !slices.ContainsFunc(guide.Mix, func(p AudioPiece) bool { return !p.Silent }) {
		return nil, errors.New("the stereo channels cancel to silence at 16-bit precision. Choose one channel or upload a guide")
	}
	return guide.Mix, nil
}

func (st *Studio) audioPieces(ctx context.Context, track *Soundtrack, dir string, channels int, input []string, filter string) error {
	// Reserve a packet and the header by targeting half a document.
	seconds := artifact.MaxContentBytes / 2 / 4 / channels / track.Rate
	if seconds == 0 {
		return errors.New("audio packet exceeds the storage limit")
	}
	args := append([]string{"-xerror"}, input...)
	if _, err := ffmpeg(ctx, dir, append(args, "-map", "0:a:0", "-af", filter, "-c:a", "pcm_f32le", "-f", "segment", "-segment_time", strconv.Itoa(seconds), "%09d.wav")...); err != nil {
		return err
	}
	pieces, err := filepath.Glob(filepath.Join(dir, "*.wav"))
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
		if err := st.appendWAV(ctx, track, artifact.ID{}, data); err != nil {
			return err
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
	Overlap  artifact.ID `json:"overlap,omitzero"`
	Clip     artifact.ID `json:"clip,omitzero"`
	Skip     int         `json:"skip,omitzero"` // samples repeated at the front of this clip
}

// framesCovering locates the first frame at or after a sample boundary.
func framesCovering(samples, rate, fps int) int {
	return (samples*fps + rate - 1) / rate
}

// End every non-final take on an exact decoder boundary. Of the
// boundaries that need the same number of remaining draws, prefer the
// quietest point in the driving audio. All offsets count source samples.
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
	// Older imports have no guide peaks. Keep their original mix cuts,
	// including when only one side of an overlap has measurements.
	voices := make([]Soundtrack, 0, 2)
	for _, who := range []string{r.Speaker, r.Overlap} {
		if who == "" {
			break
		}
		voice := track.forSpeaker(who)
		if len(voice.Guide) == 0 || len(voice.Guide[0].Peaks) == 0 {
			voices = nil
			break
		}
		voices = append(voices, voice)
	}
	best, level := last, math.MaxInt
	for frame := last; frame >= first; frame -= l.ClipFramesStep.count() {
		at := r.From + clock.SampleAt(frame)
		peak := 0
		if len(voices) == 0 {
			peak = track.peakAt(at, false)
		}
		for i := range voices {
			peak = max(peak, voices[i].peakAt(at, true))
		}
		if peak < level {
			best, level = frame, peak
		}
	}
	return r.From + clock.SampleAt(best), best
}

func (t *Soundtrack) peakAt(at int, guide bool) int {
	pieces := t.pieces(at, at+1, guide)
	if len(pieces) == 0 {
		return 0 // silence padded outside a shifted stem
	}
	p := pieces[0]
	if len(p.Peaks) == 0 {
		return math.MaxInt
	}
	return p.Peaks[(at-p.From)*len(p.Peaks)/(p.To-p.From)]
}

// A personal guide overrides the shared stem for this performer only.
func (t Soundtrack) forSpeaker(id string) Soundtrack {
	if guide := t.Guides[id]; len(guide) > 0 {
		t.Guide = guide
	}
	return t
}

// Bind just the selected audio. Waveform columns and unrelated files
// outside the interval don't affect the request.
func (t *Soundtrack) selectionKey(begin, to int, guide bool, request any) (string, error) {
	var files []artifact.ID
	pieces := t.pieces(begin, to, guide)
	for _, piece := range pieces {
		files = append(files, piece.File)
	}
	offset := t.Rate // a fully silent guide needs only the rate and length
	if len(pieces) > 0 {
		offset = begin - pieces[0].From
	}
	return digest(files, offset, to-begin, request)
}

// Each performer has an independent continuation. Both use the same mix
// boundaries, even when one guide is silent at the join.
type recordingLayer struct {
	presenter   *Presenter
	portrait    artifact.ID
	track       Soundtrack
	performance Performance
	raw         *Take
}

func (f *Film) recordingLayers(r AudioRange) ([]recordingLayer, error) {
	t := f.Soundtrack
	if r.Overlap != "" {
		a, b := t.Guides[r.Speaker], t.Guides[r.Overlap]
		if len(a) == 0 || len(b) == 0 || slices.EqualFunc(a, b, func(a, b AudioPiece) bool {
			return a.File == b.File || a.MonoSignal != "" && a.MonoSignal == b.MonoSignal
		}) {
			return nil, fmt.Errorf("save separate guides for %s and %s before animating their overlap", r.Speaker, r.Overlap)
		}
	}
	var layers []recordingLayer
	for _, who := range []string{r.Speaker, r.Overlap} {
		if who == "" {
			continue
		}
		p := f.Production.presenter(who)
		if p == nil {
			return nil, fmt.Errorf("no presenter %q", who)
		}
		portrait, _, _, err := f.presenterPicture(p)
		if err != nil {
			return nil, fmt.Errorf("portrait for %s: %w", who, err)
		}
		if !portrait.Valid() || f.Production.Avatar == "" {
			return nil, fmt.Errorf("choose a portrait and an avatar video recipe for %s", who)
		}
		layer := recordingLayer{presenter: p, portrait: portrait, track: t.forSpeaker(who)}
		if who == r.Speaker {
			layer.performance = r.Performance
		}
		layers = append(layers, layer)
	}
	return layers, nil
}

func (f *Film) recorded() ([]RecordedShot, []Step, error) {
	track := f.Soundtrack
	var shots []RecordedShot
	var steps []Step
	for _, r := range f.Production.Ranges {
		if r.Speaker == "" {
			continue
		}
		layers, err := f.recordingLayers(r)
		var other *Presenter
		if err == nil {
			other, err = f.listener(layers[0].presenter, r.Performance.Listener)
		}
		if err != nil {
			steps = append(steps, Step{Stage: Filming, Name: r.Speaker, Waits: err.Error()})
			continue
		}
		for next, frame := r.From, 0; next < r.To; {
			from := next
			overlap := 0
			if frame > 0 {
				overlap = limitsNow().HeldFrames.count()
			}
			start := frame - overlap
			to, last := track.takeEnd(r, start)
			// Both ends are on the range clock. Where fractional samples
			// straddle a draw, shorten only the repeated guide by one
			// sample so the decoder never rounds up to an extra frame.
			fps := limitsNow().FramesPerSecond.count()
			skip := min(overlap*track.Rate/fps, (last-start)*track.Rate/fps-(to-from))
			begin := from - skip
			frame, next = last, to
			key := fmt.Sprintf("recording/%d", from)
			shot := RecordedShot{From: from, To: to, Skip: skip}
			stepFor := func(name, asked string, draw func(context.Context, *Studio) (Take, error)) Step {
				step := Step{Stage: Filming, Name: fmt.Sprintf("%s · samples %d–%d", name, from, to), key: key + asked}
				step.do = func(ctx context.Context, st *Studio, _ *Film, _ func(string)) (func(*Film) error, error) {
					take, err := draw(ctx, st)
					if err != nil {
						return nil, err
					}
					take.Asked = asked
					return func(now *Film) error { now.Takes[key] = append(now.Takes[key], take); return nil }, nil
				}
				return step
			}
			for i, layer := range layers {
				request := f.presenterRequest(layer.presenter, layer.portrait, artifact.ID{})
				if previous := layer.raw; previous != nil {
					if !previous.Tail.Valid() || previous.Drift == nil {
						return nil, nil, errors.New("the previous shot did not save its continuation")
					}
					request.Mode, request.Overlap, request.Tail, request.Drift = "continue", overlap, previous.Tail, previous.Drift
				}
				request.Prompt = layer.performance.Prompt(layer.presenter.Framing, begin-r.From, to-r.From, track.Rate)
				request.SaveTail = to < r.To
				rawKey, err := layer.track.selectionKey(begin, to, true, request)
				if err != nil {
					return nil, nil, err
				}
				raw := f.previewTake(key, rawKey)
				layers[i].raw = raw
				if raw == nil {
					shot.TakeKey = key + "/" + rawKey
					step := stepFor(layer.presenter.ID, rawKey, func(ctx context.Context, st *Studio) (Take, error) {
						audio, err := st.selection(ctx, &layer.track, begin, to, true)
						if err != nil {
							return Take{}, err
						}
						request.DrivingAudio = audio.File
						return st.film(ctx, request)
					})
					step.visual = request.work(framesCovering(to-begin, track.Rate, request.FPS))
					steps = append(steps, step)
					break
				}
				if i == 0 {
					shot.Raw = raw.Clip
				} else {
					shot.Overlap = raw.Clip
				}
			}
			if shot.TakeKey != "" {
				shots = append(shots, shot)
				break // the next shot's key includes both actual tails
			}
			p, raw := layers[0].presenter, layers[0].raw
			var asked string
			if len(layers) == 2 {
				other = layers[1].presenter
				asked, err = digest(raw.Asked, raw.Clip, layers[1].raw.Asked, shot.Overlap, other.ID < p.ID, p.Background.String())
			} else {
				asked, err = p.placement(raw.Asked, other)
			}
			personal := len(track.Guides[p.ID]) > 0
			if err == nil && personal {
				asked, err = track.selectionKey(begin, to, false, asked)
			}
			if err != nil {
				return nil, nil, err
			}
			if len(layers) == 2 && raw.Frames != layers[1].raw.Frames {
				steps = append(steps, Step{Stage: Filming, Name: r.Speaker, Waits: "The overlapping takes have different frame counts. Check the presenter guides."})
			} else if placed := f.previewTake(key, asked); placed != nil {
				shot.Clip = placed.Clip
			} else {
				steps = append(steps, stepFor(r.Speaker, asked, func(ctx context.Context, st *Studio) (Take, error) {
					if !personal {
						return st.PlacePresenter(ctx, *raw, p, other)
					}
					mix, err := st.selection(ctx, track, begin, to, false)
					if err != nil {
						return Take{}, err
					}
					if other == nil && p.Layout != "pip" && !p.Background.Valid() {
						take := *raw
						err := st.restoreMix(ctx, &take, mix.File)
						return take, err
					}
					return st.placePresenter(ctx, *raw, p, other, shot.Overlap, mix.File)
				}))
			}
			shot.TakeKey = key + "/" + asked
			shot.Approved = shot.Clip.Valid() && f.Keep[shot.TakeKey] == shot.Clip.String()
			shots = append(shots, shot)
		}
	}
	if len(shots) == 0 && len(steps) == 0 {
		steps = append(steps, Step{Stage: Filming, Name: f.Script.Title, Waits: "Use sound cues on the timeline for cutaways, or assign a speaker to animate a voice."})
	}
	return shots, steps, nil
}

// longLine uses the accepted audition as a recording. Keep each completed
// draw in the film so interruption or a layout change costs no redraw.
// Only the joined performance gets a background and an approval.
func (st *Studio) longLine(ctx context.Context, f *Film, p Presenter, audio artifact.ID, performance Performance, say func(string)) (Take, error) {
	data, _, err := st.file(ctx, audio)
	if err != nil {
		return Take{}, err
	}
	track := new(Soundtrack)
	if err := st.appendWAV(ctx, track, audio, data); err != nil {
		return Take{}, err
	}
	line := *f
	line.Soundtrack = track
	p.Layout, p.Background = "full", artifact.ID{}
	line.Production.Presenters = []Presenter{p}
	// Script directions count 48 kHz samples. Convert once before the
	// recording planner clips cues against each draw and its held opening.
	// The listener is composed once after joining the speaker's takes.
	r := AudioRange{Speaker: p.ID, To: track.Samples, Performance: Performance{NeutralPrompt: performance.NeutralPrompt}}
	for _, c := range performance.Cues {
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
