package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"sort"
	"strings"
)

// OutputRequest selects a half-open interval on the original sample clock.
// The resolved bounds stay with both the unfinished render and the final cut.
type OutputRequest struct {
	Revision int    `json:"revision"`
	Scope    string `json:"scope" says:"selection, chapter or production"`
	Chapter  int    `json:"chapter,omitzero" says:"Chapter number starting at 1."`
	From     int    `json:"from,omitzero"`
	To       int    `json:"to,omitzero"`
	Quality  string `json:"quality" says:"draft or final"`
	Height   int    `json:"height" says:"Output height from the project's resolutions."`
	Captions bool   `json:"captions"`
}

type Resolution struct {
	Width  int `json:"width"`
	Height int `json:"height"`
}

type OutputTimeline struct {
	Rate        int            `json:"rate"`
	Samples     int            `json:"samples"`
	Chapters    []AudioChapter `json:"chapters,omitzero"`
	Resolutions []Resolution   `json:"resolutions"`
	Complete    bool           `json:"complete"`
}

// A script has a known duration up to the first missing reading. Earlier
// chapters and selections can be reviewed while later lines are being cast.
func (s *State) outputTimeline() *OutputTimeline {
	l := limitsNow()
	o := &OutputTimeline{Rate: mixRate, Complete: true, Resolutions: []Resolution{
		{l.FirstWidth.count(), l.FirstHeight.count()}, {l.Width.count(), l.Height.count()},
	}}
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

type rendition struct {
	OutputRequest
	Resolution Resolution
	rate       int
	sound      []AudioPiece
	words      string
	pictures   []pictureRange
}

func (s *State) rendition(req OutputRequest) (*rendition, error) {
	o := s.Output
	if o == nil || req.Quality != "draft" && req.Quality != "final" {
		return nil, errors.New("choose draft or final quality for a reader project")
	}
	if req.Revision != s.Revision {
		return nil, ErrChanged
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
	r := &rendition{OutputRequest: req, Resolution: *size, rate: o.Rate}
	var shown []cue
	caption := func(from, to int, words string) {
		from, to = max(from, r.From), min(to, r.To)
		if r.Captions && from < to && strings.TrimSpace(words) != "" {
			shown = append(shown, cue{float64(from-r.From) / float64(r.rate), float64(to-r.From) / float64(r.rate), strings.Join(strings.Fields(words), " ")})
		}
	}
	if s.Production.Mode == followAudio {
		r.sound = s.Soundtrack.pieces(r.From, r.To, false)
		if r.Captions {
			lines := s.Production.Ranges
			start := sort.Search(len(lines), func(i int) bool { return lines[i].To > r.From })
			for _, line := range lines[start:] {
				if line.From >= r.To {
					break
				}
				caption(line.From, line.To, line.Text)
			}
		}
		start := sort.Search(len(s.Recorded), func(i int) bool { return s.Recorded[i].To > r.From })
		for _, shot := range s.Recorded[start:] {
			if shot.From >= r.To {
				break
			}
			if !shot.Approved {
				return nil, fmt.Errorf("render and approve the take at sample %d first", shot.From)
			}
		}
	} else {
		for i, line := range s.Lines {
			if line.Start == nil || line.Kind == "stage" {
				continue
			}
			from, to := int(*line.Start), int(*line.Start+line.Samples)
			if from >= r.To || to <= r.From {
				continue
			}
			if !line.Accepted || line.Kind != "narration" && !line.Approved {
				return nil, fmt.Errorf("approve line %d before rendering it", i+1)
			}
			r.sound = append(r.sound, AudioPiece{From: from, To: to, File: line.Audio})
			caption(from, to, cmp.Or(line.Text, line.Source))
		}
	}
	for _, screen := range r.place(s.Screens) {
		if s.Production.Mode == followAudio && screen.Speaker != "" && !screen.Clip.Valid() {
			return nil, fmt.Errorf("animate %s at sample %d first", screen.Speaker, screen.At)
		}
		end := screen.At + screen.Samples
		if strings.HasPrefix(screen.Shot, "rehearsal/") {
			r.sound = append(r.sound, AudioPiece{From: screen.At, To: end, File: screen.Sound, Offset: screen.SoundOffset})
			caption(screen.At, end, screen.Caption)
		}
	}
	r.words = subtitles(shown)
	return r, nil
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
