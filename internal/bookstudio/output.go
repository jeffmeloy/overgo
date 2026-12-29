package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

// OutputRequest selects a half-open interval on the original sample clock.
// The resolved bounds stay with both the unfinished render and the final cut.
type OutputRequest struct {
	Finish   *OutputFinish `json:"finish,omitzero" says:"Optional picture effects on approved takes before assembly."`
	Revision int           `json:"revision"`
	Scope    string        `json:"scope" says:"selection, chapter or production"`
	Chapter  int           `json:"chapter,omitzero" says:"Chapter number starting at 1."`
	From     int           `json:"from,omitzero"`
	To       int           `json:"to,omitzero"`
	Quality  string        `json:"quality" says:"draft or final"`
	Height   int           `json:"height" says:"Output height from the project's resolutions."`
	Captions bool          `json:"captions"`
}

type Resolution struct {
	Width  int `json:"width"`
	Height int `json:"height"`
}

type OutputTimeline struct {
	FPS          int            `json:"fps"`
	FrameSamples int            `json:"frame_samples,omitzero"`
	Blocked      string         `json:"blocked,omitzero"`
	Review       []outputReview `json:"review,omitzero"`
	Rate         int            `json:"rate"`
	Samples      int            `json:"samples"`
	Chapters     []AudioChapter `json:"chapters,omitzero"`
	Resolutions  []Resolution   `json:"resolutions"`
	Complete     bool           `json:"complete"`
}

type outputReview struct {
	From int    `json:"from"`
	To   int    `json:"to"`
	Shot string `json:"shot"`
}

// A script has a known duration up to the first missing reading. Earlier
// chapters and selections can be reviewed while later lines are being cast.
func (s *State) outputTimeline() *OutputTimeline {
	l := limitsNow()
	o := &OutputTimeline{FPS: l.FramesPerSecond.count(), Rate: mixRate, Complete: true, Resolutions: []Resolution{
		{l.FirstWidth.count(), l.FirstHeight.count()}, {l.Width.count(), l.Height.count()},
	}}
	if s.Production.Mode == movie {
		o.FrameSamples = frameSamples()
		o.Blocked = s.SequenceError
		// A missing source has no clock. Never silently close its gap by
		// exporting the remaining screens as the complete movie.
		for _, scene := range s.Script.Scenes {
			for _, shot := range scene.Shots {
				shown := s.Shown[shot.ID]
				if !shown.Clip.Valid() || shown.Waits != "" {
					o.Blocked = fmt.Sprintf("Review shot %s first. %s", shot.ID, shown.Waits)
					if !shown.Clip.Valid() && len(s.Takes[shot.ID]) > 0 {
						o.Blocked = fmt.Sprintf("Approve shot %s with Keep this take first.", shot.ID)
					}
					return o
				}
			}
		}
		for i, screen := range s.Screens {
			if i == 0 || screen.Chapter != s.Screens[i-1].Chapter {
				// The title belongs to the following chapter.
				o.Chapters = append(o.Chapters, AudioChapter{o.Samples, s.Script.chapterTitle(screen.Chapter)})
			}
			o.Samples = screen.At + screen.Samples
			source := cmp.Or(screen.Source, screen.Shot)
			if s.Keep[source] != screen.Sound.String() {
				o.Review = append(o.Review, outputReview{screen.At, o.Samples, source})
			}
		}
		return o
	}
	if s.Production.Mode == followAudio {
		t := s.Soundtrack
		o.Rate, o.Samples, o.Chapters = t.Rate, t.Samples, t.Chapters
		return o
	}
	for _, line := range s.Lines {
		if len(o.Chapters) == 0 || line.chapter != o.Chapters[len(o.Chapters)-1].Title {
			o.Chapters = append(o.Chapters, AudioChapter{o.Samples, line.chapter})
		}
		if line.Kind != "stage" && !line.Accepted {
			o.Complete = false
			break
		}
		o.Samples = int(*line.Start+line.Samples) + line.Pause*(mixRate/1000)
	}
	return o
}

func (s *Script) chapterTitle(number string) string {
	if n, _ := strconv.Atoi(number); n > 0 && n <= len(s.Chapters) && s.Chapters[n-1] != "" {
		return s.Chapters[n-1]
	}
	return "Chapter " + number
}

// The chapter containing the in point opens at zero. A marker exactly
// at the out point belongs to the next selection.
func (o *OutputTimeline) markers(from, to int) []AudioChapter {
	var out []AudioChapter
	for _, chapter := range o.Chapters {
		if chapter.At >= to {
			break
		}
		if chapter.At <= from {
			out = out[:0]
		}
		chapter.At = max(0, chapter.At-from)
		out = append(out, chapter)
	}
	return out
}

type rendition struct {
	OutputRequest
	Resolution Resolution
	markers    []AudioChapter
	rate       int
	sound      []AudioPiece
	music      []musicSpan
	words      string
	pictures   []pictureRange
	chapters   []part
}

func (s *State) rendition(req OutputRequest) (*rendition, error) {
	o := s.Output
	if s.SequenceError != "" {
		return nil, errors.New(s.SequenceError)
	}
	if o == nil || req.Quality != "draft" && req.Quality != "final" {
		return nil, errors.New("choose draft or final quality for a project with a timeline")
	}
	if req.Revision != s.Revision {
		return nil, ErrChanged
	}
	if req.Finish != nil {
		if err := req.Finish.check(s.Screens); err != nil {
			return nil, err
		}
	}
	if o.Blocked != "" {
		return nil, errors.New(o.Blocked)
	}
	size := find(o.Resolutions, func(r *Resolution) bool { return r.Height == req.Height })
	if size == nil {
		return nil, errors.New("choose an available resolution")
	}
	switch req.Scope {
	case "selection":
	case "chapter":
		if req.Chapter < 1 || req.Chapter > len(o.Chapters) {
			return nil, errors.New("choose a chapter")
		}
		req.From, req.To = o.Chapters[req.Chapter-1].At, o.Samples
		if req.Chapter < len(o.Chapters) {
			req.To = o.Chapters[req.Chapter].At
		} else if !o.Complete {
			return nil, errors.New("accept the remaining lines in this chapter")
		}
	case "production":
		if !o.Complete {
			return nil, errors.New("accept every spoken line before exporting the production")
		}
		req.From, req.To = 0, o.Samples
	default:
		return nil, errors.New("choose a selection, chapter or complete production")
	}
	if req.From < 0 || req.To <= req.From || req.To > o.Samples {
		return nil, fmt.Errorf("select a nonempty interval within the first %d samples", o.Samples)
	}
	r := &rendition{OutputRequest: req, Resolution: *size, rate: o.Rate, markers: o.markers(req.From, req.To)}
	if s.Production.Mode == movie {
		if req.From%o.FrameSamples != 0 || req.To%o.FrameSamples != 0 {
			return nil, errors.New("choose whole frames for the movie range")
		}
		for _, v := range o.Review {
			if v.From < req.To && v.To > req.From {
				return nil, fmt.Errorf("approve shot %s with Keep this take first", v.Shot)
			}
		}
		parts, err := s.timeline()
		if err != nil {
			return nil, err
		}
		start := 0
		for _, p := range parts {
			p.from = max(0, r.From/o.FrameSamples-start)
			p.to = min(p.runs, r.To/o.FrameSamples-start)
			if p.from < p.to {
				p.size, p.draft = *size, req.Quality == "draft"
				r.chapters = append(r.chapters, p)
			}
			start += p.runs
		}
		if r.Captions {
			var shown []cue
			for _, c := range cues(parts) {
				shown = r.caption(shown, int(math.Round(c.from*mixRate)), int(math.Round(c.to*mixRate)), c.text)
			}
			r.words = subtitles(shown)
		}
		return r, nil
	}
	r.music = s.Production.musicSpans(s.Screens, o.Samples)
	originalMix := s.Production.Mode == followAudio && len(s.order) == 0
	if originalMix {
		r.sound = s.Soundtrack.pieces(r.From, r.To, false)
	}
	screens := r.place(s.Screens)
	for _, screen := range screens {
		if !screen.approved && (screen.Speaker != "" || screen.Clip.Valid() || s.Production.Mode == readScript) {
			return nil, fmt.Errorf("render and approve %s at sample %d first", screen.Shot, screen.At)
		}
		if originalMix && !strings.HasPrefix(screen.Shot, "rehearsal/") {
			continue
		}
		end := screen.At + screen.Samples
		// Adjacent splits of the same recording need only one decode.
		if n := len(r.sound); n != 0 {
			last := &r.sound[n-1]
			if last.File == screen.Sound && last.To == screen.At && last.Offset+last.To-last.From == screen.SoundOffset {
				last.To = end
				continue
			}
		}
		r.sound = append(r.sound, AudioPiece{From: screen.At, To: end, File: screen.Sound, Offset: screen.SoundOffset})
	}
	if r.Captions {
		r.words = subtitles(r.readerCues(s, screens))
	}
	return r, nil
}

func (r *rendition) caption(shown []cue, from, to int, text string) []cue {
	from, to = max(from, r.From), min(to, r.To)
	if from < to && strings.TrimSpace(text) != "" {
		shown = append(shown, cue{float64(from-r.From) / float64(r.rate), float64(to-r.From) / float64(r.rate), strings.Join(strings.Fields(text), " ")})
	}
	return shown
}

// Render and editing archives share the same projection. An uncut mix
// can cross several picture boundaries during a single spoken word.
func (r *rendition) readerCues(s *State, screens []Screen) []cue {
	var shown []cue
	original := s.Production.Mode == followAudio && len(s.order) == 0
	if original {
		lines := s.Production.Ranges
		start := sort.Search(len(lines), func(i int) bool { return lines[i].To > r.From })
		for _, line := range lines[start:] {
			if line.From >= r.To {
				break
			}
			shown = r.caption(shown, line.From, line.To, line.Text)
			for _, w := range line.Words {
				shown = r.caption(shown, w.From, w.To, w.Text)
			}
		}
	}
	var previous *WordCue
	var shift int
	for _, screen := range screens {
		if original && !strings.HasPrefix(screen.Shot, "rehearsal/") {
			continue
		}
		end := screen.At + screen.Samples
		if len(screen.Words) == 0 {
			previous = nil
			shown = r.caption(shown, screen.At, end, screen.Caption)
			continue
		}
		offset := screen.At - screen.SourceAt
		for i := range screen.Words {
			w := &screen.Words[i]
			from, to := max(screen.At, w.From+offset), min(end, w.To+offset)
			if from >= r.To || to <= r.From {
				continue
			}
			if previous == w && shift == offset {
				shown[len(shown)-1].to = float64(min(to, r.To)-r.From) / float64(r.rate)
			} else {
				shown = r.caption(shown, from, to, w.Text)
			}
			previous, shift = w, offset
		}
	}
	return shown
}

func (st *Studio) startOutput(ctx context.Context, ask askMake) error {
	if ask.Shot != "" || ask.Until != "" || ask.Preview != 0 {
		return errors.New("render an output separately from making takes")
	}
	s, err := st.State(ctx, ask.Film)
	if err != nil {
		return err
	}
	r, err := s.rendition(*ask.Output)
	if err != nil {
		return err
	}
	return st.start(ctx, ask, s.Revision, func(ctx context.Context, say func(string)) error {
		if err := st.prepareRender(ctx, RenderWork{}); err != nil {
			return err
		}
		return st.render(ctx, s, r, say)
	})
}
