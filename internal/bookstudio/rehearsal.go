package bookstudio

import (
	"context"
	"errors"
	"math"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/media"
)

// Rehearsal keeps the original sound and the silent pictures made from it.
// Trims are half-open sample intervals in that sound, before any resampling.
type Rehearsal struct {
	ID      string      `json:"id"`
	Mode    string      `json:"mode"`
	Speaker string      `json:"speaker"`
	Caption string      `json:"caption,omitzero"`
	Clip    artifact.ID `json:"clip"`
	Sound   artifact.ID `json:"sound"`
	Rate    int         `json:"rate"`
	From    int         `json:"from"`
	To      int         `json:"to"`
}

func (st *Studio) checkRehearsals(ctx context.Context, film *Film, before []Rehearsal) error {
	known := make(map[string]Rehearsal, len(before))
	for _, old := range before {
		known[old.ID] = old
	}
	seen := make(map[string]bool)
	for _, t := range film.Production.Rehearsals {
		if t.ID == "" || seen[t.ID] || t.Mode != readScript && t.Mode != followAudio || strings.TrimSpace(t.Speaker) == "" {
			return errors.New("choose a distinct rehearsal and a presenter in a reader project")
		}
		seen[t.ID] = true
		rate := mixRate
		if t.Mode == followAudio && film.Soundtrack != nil {
			rate = film.Soundtrack.Rate
		}
		if from, to := t.bounds(rate); to <= from {
			return errors.New("trim must include at least one project sample")
		}
		if known[t.ID] == t {
			continue
		}
		sound, kind, err := st.file(ctx, t.Sound)
		if err != nil {
			return err
		}
		if !strings.HasPrefix(kind, "audio/") {
			return errors.New("a rehearsal needs the original audio")
		}
		audio, _, err := media.DecodeAudio(ctx, sound, artifact.MaxContentBytes)
		if err != nil {
			return err
		}
		n := len(audio.Samples) / int(audio.Format.Channels)
		if t.Rate != int(audio.Format.SampleRate) || t.From < 0 || t.To <= t.From || t.To > n {
			return errors.New("trim within the original rehearsal samples")
		}
		video, kind, err := st.file(ctx, t.Clip)
		if err != nil {
			return err
		}
		shape, err := media.DecodeMP4Shape(video)
		if err != nil {
			return err
		}
		if kind != media.MP4MediaType || shape.FPS != limitsNow().FramesPerSecond.count() || shape.Frames != 1+(n*shape.FPS-1)/t.Rate {
			return errors.New("rehearsal pictures and speech have different durations")
		}
	}
	return nil
}

func (t Rehearsal) bounds(rate int) (int, int) {
	if t.Rate <= 0 {
		return 0, 0
	}
	scale := func(n int) int { return int(math.Round(float64(n) * float64(rate) / float64(t.Rate))) }
	return scale(t.From), scale(t.To)
}

// Keep native trim points on the take. Place the selected interval on
// the same clock used by picture edits, range selection and final export.
func (s *State) rehearsalScreens() {
	o := s.Output
	for _, t := range s.Production.Rehearsals {
		if t.Mode != s.Production.Mode {
			continue
		}
		from, to := t.bounds(o.Rate)
		s.Screens = append(s.Screens, Screen{Shot: "rehearsal/" + t.ID, Speaker: t.Speaker, Caption: t.Caption,
			At: o.Samples, Samples: to - from, Rate: o.Rate, approved: true,
			Clip: t.Clip, Sound: t.Sound, Offset: from, SoundOffset: from})
		o.Samples += to - from
	}
}
