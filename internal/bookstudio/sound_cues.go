package bookstudio

import (
	"context"
	"errors"
	"math"

	"overgo/internal/artifact"
	"overgo/internal/audiodsp"
	"overgo/internal/media"
)

type cueRequest struct {
	Revision int    `json:"revision"`
	Shot     string `json:"shot"`
}

type soundCue struct {
	From      int `json:"from"`
	To        int `json:"to"`
	Intensity int `json:"intensity"`
}

// Measure only the selected occurrence of the mix, never the speech guide.
// A suggestion is read-only. Saving it is a normal picture edit.
func (st *Studio) soundCues(ctx context.Context, s *State, req cueRequest) ([]soundCue, error) {
	if s.Revision != req.Revision {
		return nil, ErrChanged
	}
	screen := find(s.Screens, func(r *Screen) bool { return r.Shot == req.Shot })
	if s.SequenceError != "" || s.Production.Mode != followAudio || screen == nil || screen.Speaker != "" || screen.Clip.Valid() {
		return nil, errors.New("select a recording hold without a presenter")
	}
	data, _, err := st.file(ctx, screen.Sound)
	if err != nil {
		return nil, err
	}
	audio, _, err := media.DecodeAudio(ctx, data, artifact.MaxContentBytes)
	if err != nil {
		return nil, err
	}
	channels := int(audio.Format.Channels)
	start, end := screen.SoundOffset, screen.SoundOffset+screen.Samples
	if int(audio.Format.SampleRate) != screen.Rate || start < 0 || end > len(audio.Samples)/channels {
		return nil, errors.New("the recording does not cover the selected shot")
	}
	hits, err := audiodsp.Transients(ctx, audio.Samples[start*channels:end*channels], channels, screen.Rate, limitsNow().FramesPerSecond.count())
	if err != nil {
		return nil, err
	}
	// Give each accent a quarter second on screen. Keep nearby attacks
	// together and never displace a person's existing insert.
	result := []soundCue{}
	occupied, next := screen.Pictures, 0
	for _, hit := range hits {
		if hit.At < next {
			continue
		}
		for len(occupied) > 0 && occupied[0].To <= hit.At {
			occupied = occupied[1:]
		}
		next = min(screen.Samples, hit.At+screen.Rate/4)
		if len(occupied) > 0 && occupied[0].From < next {
			continue
		}
		result = append(result, soundCue{hit.At, next, int(math.Round(100 * min(1, hit.Peak)))})
	}
	return result, nil
}
