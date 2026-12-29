package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/strictjson"
)

// Segment names an occurrence separately from the performance it uses.
// Bounds are samples in the unedited screen. Nothing is written to a take.
type Segment struct {
	ID      string  `json:"id"`
	Source  string  `json:"source"`
	From    int     `json:"from"`
	To      int     `json:"to"`
	Chapter string  `json:"chapter"`
	Pause   int     `json:"pause,omitzero"`
	Caption *string `json:"caption,omitzero"`
}

type TrackLocks struct {
	Picture  bool `json:"picture,omitzero"`
	Sound    bool `json:"sound,omitzero"`
	Captions bool `json:"captions,omitzero"`
}

var errLinkedTracks = errors.New("unlock the linked tracks before changing the performance")
var errSequenceSource = errors.New("restore the missing or shortened source or reset the sequence before rendering")

func (p Production) checkLocks(next Production) error {
	l := p.Locks
	if l == (TrackLocks{}) {
		return nil
	}
	if l.Picture && (!slices.Equal(p.Cuts, next.Cuts) || !reflect.DeepEqual(p.Alternates, next.Alternates)) {
		return errors.New("unlock the picture track first")
	}
	if l.Sound && (!slices.Equal(p.Music, next.Music) || p.GuideOffset != next.GuideOffset || !reflect.DeepEqual(p.Stem, next.Stem) || !reflect.DeepEqual(p.Guides, next.Guides)) {
		return errLinkedTracks
	}
	if !slices.Equal(p.Rehearsals, next.Rehearsals) || !reflect.DeepEqual(p.Ranges, next.Ranges) || !reflect.DeepEqual(p.Directions, next.Directions) || p.Reading != next.Reading || p.Recording != next.Recording || !reflect.DeepEqual(p.Sources, next.Sources) {
		return errLinkedTracks
	}
	return nil
}

// Include the unassigned parts of a recording in the first edit. Those
// samples belong to the mix even when no presenter was assigned to them.
func (s *State) includeGaps() {
	if s.Production.Mode != followAudio || len(s.Production.Ranges) == 0 {
		return
	}
	var ranges []AudioRange
	end := 0
	for _, r := range s.Production.Ranges {
		if end < r.From {
			ranges = append(ranges, AudioRange{From: end, To: r.From})
		}
		ranges = append(ranges, r)
		end = r.To
	}
	if end < s.Soundtrack.Samples {
		ranges = append(ranges, AudioRange{From: end, To: s.Soundtrack.Samples})
	}
	if len(ranges) == len(s.Production.Ranges) {
		return
	}
	source := State{Film: s.Film, Recorded: s.Recorded}
	source.Production.Ranges = ranges
	source.readerScreens()
	source.Output = source.outputTimeline()
	source.rehearsalScreens()
	s.Screens = source.Screens
}

// New takes and rehearsals can become available after the first edit.
// Existing occurrences keep their order and new sources join at the end.
func (s *State) sequence() []Segment {
	s.includeGaps()
	order := s.Sequences[s.Production.Mode]
	seen := make(map[string]bool, len(order))
	for _, part := range order {
		seen[part.Source] = true
	}
	for i, r := range s.Screens {
		s.Screens[i].sourceSamples = r.Samples
		if seen[r.Shot] {
			continue
		}
		part := Segment{ID: r.Shot, Source: r.Shot, To: r.Samples, Chapter: r.Chapter}
		if s.Production.Mode == readScript {
			end := s.Output.Samples
			if i+1 < len(s.Screens) {
				end = s.Screens[i+1].At
			}
			part.Pause = end - r.At - r.Samples
		}
		order = append(order, part)
	}
	return order
}

// Project both preview and export from the same source intervals. A later
// change of the sources can invalidate an edit. Keep it recoverable by undo
// and refuse output until the sources or the sequence have been restored.
func (s *State) arrange() error {
	mode := s.Production.Mode
	if len(s.Sequences[mode]) == 0 {
		if mode == followAudio {
			// Instrumental passages can take picture cuts before anyone is
			// cast. Keep those inserts even if the last marker is removed.
			if len(s.Production.Sections) > 0 {
				s.includeGaps()
			} else if len(s.Production.Cuts) > 0 {
				assigned := make(map[string]bool, len(s.Screens))
				for _, screen := range s.Screens {
					assigned[screen.Shot] = true
				}
				for _, cut := range s.Production.Cuts {
					if strings.HasPrefix(cut.Shot, "recording/") && !assigned[cut.Shot] {
						s.includeGaps()
						break
					}
				}
			}
		}
		return nil
	}
	order := s.sequence()
	sources := make(map[string]Screen, len(s.Screens))
	for _, screen := range s.Screens {
		sources[screen.Shot] = screen
	}
	var result State
	result.Titles = s.Titles
	var chapters []AudioChapter
	var at, held int
	if mode == readScript && len(s.Screens) > 0 {
		at = s.Screens[0].At
	}
	for _, part := range order {
		screen, ok := sources[part.Source]
		if !ok || part.From < 0 || part.To <= part.From || part.To > screen.Samples {
			return fmt.Errorf("%s: %w", part.Source, errSequenceSource)
		}
		screen.Source, screen.SourceAt = part.Source, screen.At+part.From
		screen.Shot, screen.Chapter, screen.Samples = part.ID, part.Chapter, part.To-part.From
		screen.Offset += part.From
		screen.SoundOffset += part.From
		if part.Caption != nil {
			screen.Caption, screen.caption = *part.Caption, part.Caption
			screen.Words = nil
		} else {
			screen.wordCaption(screen.Words, screen.SourceAt)
		}
		screen.At = at
		if mode == movie {
			if part.From > 0 {
				screen.opens = ByCut
			}
			result.appendMovie(screen)
			continue
		}
		if len(chapters) == 0 || chapters[len(chapters)-1].Title != screen.Chapter {
			chapters = append(chapters, AudioChapter{at, screen.Chapter})
		}
		if screen.Speaker == "" && !screen.Clip.Valid() {
			held++
		} else {
			held = 0
		}
		screen.holdBack = held
		result.Screens = append(result.Screens, screen)
		at += screen.Samples + part.Pause
	}
	s.Screens = result.Screens
	s.order = order
	if s.Output != nil {
		s.Output.Samples, s.Output.Chapters = at, chapters
	}
	return nil
}

type sequenceEdit struct {
	Action  string `json:"action"`
	From    int    `json:"from"`
	To      int    `json:"to"`
	Offset  int    `json:"offset"`
	Before  string `json:"before"`
	Caption string `json:"caption"`
}

// Sequence edits span cuts, captions and placement. Compare the revision of
// the entire preview, then publish a single change through the film history.
func (st *Studio) editSequence(ctx context.Context, edit Edit) (*Film, error) {
	var revision int
	var request sequenceEdit
	if err := errors.Join(strictjson.DecodeBytes(edit.Was, &revision), strictjson.DecodeBytes(edit.To, &request)); err != nil {
		return nil, err
	}
	s, err := st.State(ctx, edit.Film)
	if err != nil {
		return nil, err
	}
	if s.Revision != revision {
		return nil, ErrChanged
	}
	return st.Change(ctx, edit.Film, func(f *Film) error {
		if revision != f.Revision {
			return ErrChanged
		}
		mode := f.Production.Mode
		locks := f.Production.Locks
		if request.Action == "caption" {
			if locks.Captions {
				return errors.New("unlock the captions track first")
			}
		} else if locks != (TrackLocks{}) {
			return errLinkedTracks
		}
		if request.Action == "reset" {
			delete(f.Sequences, mode)
			return nil
		}
		if s.SequenceError != "" {
			return errors.New(s.SequenceError)
		}
		order := s.order
		if len(order) == 0 {
			order = s.sequence()
		}
		index := slices.IndexFunc(order, func(p Segment) bool { return p.ID == edit.At[1] })
		if index < 0 {
			return errors.New("select a timeline shot")
		}
		order, err = request.apply(f, s.Screens, order, index)
		if err != nil {
			return err
		}
		if err := keepLockedCues(f.Production.Cuts, s.Production.Cuts); err != nil {
			return err
		}
		if f.Sequences == nil {
			f.Sequences = make(map[string][]Segment)
		}
		f.Sequences[mode] = order
		return nil
	})
}

func (e sequenceEdit) apply(f *Film, screens []Screen, order []Segment, i int) ([]Segment, error) {
	part := order[i]
	source := screens[i]
	n := source.Samples
	next := part
	next.ID = fmt.Sprintf("edit/%d", f.Revision)
	if e.Action == "insert" || e.Action == "split" {
		for _, a := range f.Production.Alternates {
			if a.Shot == part.ID {
				a.Shot = next.ID
				f.Production.Alternates = append(f.Production.Alternates, a)
			}
		}
	}
	// Rebase only the retained part of each overlay. Its movie must not
	// restart on the second side of a split or at the new in point.
	portion := func(id string, start, end int) []PictureCut {
		var kept []PictureCut
		for _, cut := range f.Production.Cuts {
			if cut.Shot != part.ID || cut.To <= start || cut.From >= end {
				continue
			}
			cut.Shot = id
			cut.Offset += max(0, start-cut.From)
			cut.From, cut.To = max(0, cut.From-start), min(end, cut.To)-start
			kept = append(kept, cut)
		}
		return kept
	}
	aligned := func(at int) bool { return f.Production.Mode != movie || at%frameSamples() == 0 }
	switch e.Action {
	case "caption":
		part.Caption = new(strings.Join(strings.Fields(e.Caption), " "))
		order[i] = part
	case "slip":
		if e.Offset < -part.From || e.Offset > source.sourceSamples-part.To || !aligned(e.Offset) {
			return nil, errors.New("slip within the original take on its frame or sample clock")
		}
		part.From += e.Offset
		part.To += e.Offset
		order[i] = part
	case "merge":
		if f.Production.Mode != movie || i+1 >= len(order) {
			return nil, errors.New("select a split with a following shot")
		}
		right := order[i+1]
		if part.Source != right.Source || part.Chapter != right.Chapter || part.To != right.From || part.Pause != 0 || !reflect.DeepEqual(part.Caption, right.Caption) || source.Clip != screens[i+1].Clip {
			return nil, errors.New("merge adjacent portions of the same take with matching picture and captions")
		}
		// Joining must not silently replace or discard a picture edit.
		byUse := f.Production.picturesByUse()
		for key, id := range byUse {
			if key.shot == part.ID && byUse[pictureUse{right.ID, key.source}] != id || key.shot == right.ID && byUse[pictureUse{part.ID, key.source}] != id {
				return nil, errors.New("match picture edits before merging the shots")
			}
		}
		part.To, part.Pause = right.To, right.Pause
		order[i] = part
		for j := range f.Production.Cuts {
			c := &f.Production.Cuts[j]
			if c.Shot == right.ID {
				c.Shot = part.ID
				c.From += n
				c.To += n
			}
		}
		f.Production.Alternates = slices.DeleteFunc(f.Production.Alternates, func(a Alternate) bool { return a.Shot == right.ID })
		order = slices.Delete(order, i+1, i+2)
	case "trim", "split":
		if e.Action == "split" {
			e.To = n
		}
		if e.From < 0 || e.From >= e.To || e.To > n || e.Action == "split" && e.From == 0 || !aligned(e.From) || !aligned(e.To) {
			return nil, errors.New("choose a nonempty range inside the shot, aligned to frames for movies")
		}
		var cuts []PictureCut
		if e.Action == "split" {
			cuts = append(portion(part.ID, 0, e.From), portion(next.ID, e.From, n)...)
			next.From += e.From
			part.To, part.Pause = next.From, 0
			order = slices.Insert(order, i+1, next)
		} else {
			cuts = portion(part.ID, e.From, e.To)
			part.From, part.To = part.From+e.From, part.From+e.To
		}
		order[i] = part
		f.Production.Cuts = append(slices.DeleteFunc(f.Production.Cuts, func(c PictureCut) bool { return c.Shot == part.ID }), cuts...)
	case "move", "scene", "insert":
		dest := len(order)
		if e.Before != "" {
			dest = slices.IndexFunc(order, func(p Segment) bool { return p.ID == e.Before })
			if dest < 0 {
				return nil, errors.New("choose a destination shot")
			}
		}
		chapter := order[min(dest, len(order)-1)].Chapter
		if e.Action == "insert" {
			next.Chapter = chapter
			f.Production.Cuts = append(f.Production.Cuts, portion(next.ID, 0, n)...)
			return slices.Insert(order, dest, next), nil
		}
		var kept, moved []Segment
		at := 0
		for j, p := range order {
			if i == j || e.Action == "scene" && source.Scene != "" && screens[j].Scene == source.Scene {
				if j == dest {
					return nil, errors.New("choose a destination outside the selection")
				}
				p.Chapter = chapter
				moved = append(moved, p)
			} else {
				if j < dest {
					at++
				}
				kept = append(kept, p)
			}
		}
		return slices.Insert(kept, at, moved...), nil
	default:
		return nil, errors.New("choose a timeline edit")
	}
	return order, nil
}
