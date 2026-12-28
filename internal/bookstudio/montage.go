package bookstudio

import (
	"cmp"
	"context"
	"errors"
	"slices"
	"sort"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// PictureCut replaces only the picture. Bounds are sample offsets in the
// original take, so moving a sentence leaves its inserts on the same words.
type PictureCut struct {
	Shot      string      `json:"shot"`
	From      int         `json:"from"`
	To        int         `json:"to"`
	Offset    int         `json:"offset,omitzero"`
	Picture   artifact.ID `json:"picture"`
	Original  artifact.ID `json:"original,omitzero"`
	Inset     int         `json:"inset,omitzero" says:"Width of the original speaker over the new picture, as a percentage. Zero hides the speaker."`
	Intensity int         `json:"intensity,omitzero" says:"For a sound cue, cutaway brightness from 1 to 100 percent."`
	Locked    bool        `json:"locked,omitzero" says:"Unlock a sound cue before changing or removing it."`
}

func keepLockedCues(cuts, before []PictureCut) error {
	locked := map[PictureCut]bool{}
	for _, c := range before {
		if c.Locked {
			c.Locked = false
			locked[c] = true
		}
	}
	if len(locked) == 0 {
		return nil
	}
	for _, c := range cuts {
		c.Locked = false
		delete(locked, c)
	}
	if len(locked) != 0 {
		return errors.New("unlock the sound cue before changing its cutaway")
	}
	return nil
}

func (st *Studio) checkCuts(ctx context.Context, cuts, before []PictureCut) error {
	if slices.Equal(cuts, before) {
		return nil
	}
	if err := keepLockedCues(cuts, before); err != nil {
		return err
	}
	ends := make(map[string]int)
	seen := make(map[artifact.ID]bool)
	for _, old := range before {
		seen[old.Picture] = true
	}
	for _, c := range cuts {
		if c.Intensity < 0 || c.Intensity > 100 || c.Locked && c.Intensity == 0 || c.Intensity != 0 && c.Inset != 0 {
			return errors.New("choose a full cutaway and a sound cue intensity from 1 to 100 percent")
		}
		if c.Shot == "" || c.Offset < 0 || c.From < ends[c.Shot] || c.To <= c.From || c.Inset < 0 || c.Inset > 100 {
			return errors.New("choose ordered, non-overlapping picture ranges and an inset width from 0 to 100 percent")
		}
		ends[c.Shot] = c.To
		if seen[c.Picture] {
			continue
		}
		info, found, err := st.Store.Artifact(ctx, c.Picture)
		if err != nil {
			return err
		}
		if !found || !(strings.HasPrefix(info.MediaType, "image/") || info.MediaType == media.MP4MediaType) {
			return errors.New("choose an image or an MP4 for the picture cut")
		}
		seen[c.Picture] = true
	}
	return nil
}

// Screen is a performance on the sample clock. It keeps a single soundtrack
// regardless of the number of visual edits. Each cut seeks within the
// performance instead of starting the speaker over at the return.
type Screen struct {
	Source        string `json:"source,omitzero"`
	SourceAt      int    `json:"source_at,omitzero"`
	Scene         string `json:"scene,omitzero"`
	opens         string
	sourceSamples int
	caption       *string
	holdBack      int          // consecutive hold screens ending here
	takeStart     int          // first retained sample of this take within its performance
	guideSkip     int          // source samples representing the repeated opening frames
	approved      bool         // a hold may extend this picture beyond its own interval
	Shot          string       `json:"shot"`
	Chapter       string       `json:"chapter,omitzero"`
	Speaker       string       `json:"speaker,omitzero"`
	Caption       string       `json:"caption,omitzero"`
	Words         []WordCue    `json:"words,omitzero"` // retained words, still on the recording clock
	At            int          `json:"at"`
	Samples       int          `json:"samples"`
	Rate          int          `json:"rate"`
	Clip          artifact.ID  `json:"clip,omitzero"`
	OriginalClip  artifact.ID  `json:"original_clip,omitzero"`
	Offset        int          `json:"offset,omitzero"`
	Sound         artifact.ID  `json:"sound,omitzero"`
	SoundOffset   int          `json:"sound_offset,omitzero"`
	Pictures      []PictureCut `json:"pictures,omitzero"`
}

// Keep the source bounds intact so an edit through a word can be undone
// or slipped, and adjacent screens can share a single subtitle.
func (s *Screen) wordCaption(words []WordCue, start int) {
	if len(words) == 0 {
		return
	}
	first := sort.Search(len(words), func(i int) bool { return words[i].To > start })
	last := sort.Search(len(words), func(i int) bool { return words[i].From >= start+s.Samples })
	if first == last {
		s.Words, s.Caption = nil, ""
		return
	}
	s.Words = words[first:last]
	var text []string
	for _, w := range s.Words {
		text = append(text, w.Text)
	}
	s.Caption = strings.Join(text, " ")
}

// attachPictures is linear in takes and cuts. Unavailable takes keep their
// edits on the project, including across a mode switch or an undo.
func attachPictures(screens []Screen, cuts []PictureCut) {
	if len(cuts) == 0 {
		return
	}
	byShot := make(map[string]*Screen, len(cuts))
	for _, cut := range cuts {
		byShot[cut.Shot] = nil
	}
	for i := range screens {
		if _, ok := byShot[screens[i].Shot]; ok {
			byShot[screens[i].Shot] = &screens[i]
		}
	}
	for _, cut := range cuts {
		if s := byShot[cut.Shot]; s != nil && cut.From < s.Samples {
			cut.To = min(cut.To, s.Samples)
			s.Pictures = append(s.Pictures, cut)
		}
	}
}

const mixRate = 48000

func (s *State) movieScreen(scene *Scene, p placed) {
	var speakers, lines []string
	for _, b := range p.shot.Beats {
		if b.Line == "" {
			continue
		}
		speakers = append(speakers, cmp.Or(b.Who, b.Voice))
		lines = append(lines, b.Line)
	}
	s.appendMovie(Screen{Shot: p.shot.ID, Scene: scene.ID, Chapter: strconv.Itoa(scene.Chapter), opens: p.shot.Opens, Speaker: strings.Join(speakers, ", "), Caption: strings.Join(lines, " "), Samples: p.runs * frameSamples(), Rate: mixRate, Clip: p.clip, Offset: p.from * frameSamples(), Sound: p.clip, SoundOffset: p.from * frameSamples()})
}

func frameSamples() int { return mixRate / limitsNow().FramesPerSecond.count() }

func (s *State) appendMovie(screen Screen) {
	var previous int
	if n := len(s.Screens); n != 0 {
		last := s.Screens[n-1]
		screen.At = last.At + last.Samples
		if last.Chapter == screen.Chapter {
			previous = last.Samples / frameSamples()
		}
	}
	screen.At += frameSamples() * limitsNow().transition(previous, screen.Samples/frameSamples(), screen.opens, s.Titles)
	s.Screens = append(s.Screens, screen)
}

func (s *State) readerScreens() {
	add := func(screen Screen) {
		if screen.Speaker == "" && !screen.Clip.Valid() {
			screen.holdBack = 1
			if n := len(s.Screens); n > 0 {
				screen.holdBack += s.Screens[n-1].holdBack
			}
		}
		s.Screens = append(s.Screens, screen)
	}
	for _, l := range s.Lines {
		if l.Start == nil || l.Samples == 0 {
			continue
		}
		// Keep the source label on the line. The screen identifies the
		// presenter actually drawn, even with a separate voice or group cast.
		speaker := cmp.Or(l.Speaker, l.Presenter, s.Production.Presenter)
		if l.Kind != "narration" && l.presenter != nil {
			speaker = l.presenter.ID
		}
		add(Screen{approved: l.Accepted && (l.Approved || l.Kind == "narration"), Shot: l.ID, Scene: l.Group, Chapter: l.chapter, Speaker: speaker, Caption: cmp.Or(l.Text, l.Source), At: int(*l.Start), Samples: int(l.Samples), Rate: mixRate, Clip: l.Clip, Sound: l.Audio})
	}
	track := s.Soundtrack
	if track == nil || s.Production.Mode != followAudio {
		return
	}
	chapter, piece, shot := 0, 0, 0
	ranges := s.Production.Ranges
	if len(ranges) == 0 {
		// A recording without any assignment is a hold. Let the director
		// work on its picture without first creating a speaker or caption.
		ranges = []AudioRange{{To: track.Samples}}
	}
	for _, r := range ranges {
		for at := r.From; at < r.To; {
			for piece < len(track.Mix) && at >= track.Mix[piece].To {
				piece++
			}
			if piece >= len(track.Mix) {
				return
			}
			part := track.Mix[piece]
			for chapter+1 < len(track.Chapters) && at >= track.Chapters[chapter+1].At {
				chapter++
			}
			end := min(part.To, r.To)
			if chapter+1 < len(track.Chapters) {
				end = min(end, track.Chapters[chapter+1].At)
			}
			screen := Screen{Scene: "recording/" + strconv.Itoa(r.From), Shot: "recording/" + strconv.Itoa(at), Speaker: r.Speaker, Caption: r.Text, At: at, Rate: track.Rate, Sound: part.File, SoundOffset: at - part.From}
			if r.Overlap != "" {
				screen.Speaker += " + " + r.Overlap
			}
			if len(track.Chapters) > 0 {
				screen.Chapter = track.Chapters[chapter].Title
			}
			for shot < len(s.Recorded) && at >= s.Recorded[shot].To {
				shot++
			}
			if shot < len(s.Recorded) && at >= s.Recorded[shot].From {
				take := s.Recorded[shot]
				screen.approved = take.Approved
				screen.takeStart = take.From - r.From
				screen.guideSkip = take.Skip
				screen.Clip, screen.Offset = take.Clip, at-take.From+take.Skip
				end = min(end, take.To)
			}
			screen.Samples = end - at
			screen.wordCaption(r.Words, at)
			add(screen)
			at = end
		}
	}
}
