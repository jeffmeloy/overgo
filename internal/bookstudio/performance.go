package bookstudio

import (
	"errors"
	"fmt"
	"strings"

	"overgo/internal/bookstudio/director"
)

// Performance directs only the picture. The speaker and audio come from the
// containing range or accepted line. A listener is a held portrait, never
// another subject driven by the speaker's track.
type Performance struct {
	NeutralPrompt bool             `json:"neutral_prompt,omitzero" says:"Direct the presenter to look at the camera without asking for continuous speech."`
	Listener      string           `json:"listener,omitzero" says:"A different presenter to hold beside the speaker."`
	Cues          []PerformanceCue `json:"cues,omitzero" says:"Ordered visual prompts in samples relative to the range (source rate) or line (48000 Hz)."`
}

type PerformanceCue struct {
	From       int    `json:"from"`
	To         int    `json:"to" says:"Exclusive end."`
	Expression string `json:"expression,omitzero"`
	Gaze       string `json:"gaze,omitzero"`
	Gesture    string `json:"gesture,omitzero"`
}

func (p Production) checkPerformance(v Performance, speaker string, samples int) error {
	if v.Listener != "" && (v.Listener == speaker || p.presenter(v.Listener) == nil) {
		return errors.New("choose a different saved presenter to listen")
	}
	end := 0
	for _, c := range v.Cues {
		if c.From < end || c.To <= c.From || samples >= 0 && c.To > samples {
			return errors.New("choose ordered, non-overlapping cues within the performance")
		}
		words := c.Expression + c.Gaze + c.Gesture
		if strings.TrimSpace(words) == "" || strings.ContainsAny(words, "\r\n") {
			return errors.New("describe an expression, gaze or gesture without line breaks")
		}
		if err := director.Check(words, 1, 0); err != nil {
			return err
		}
		end = c.To
	}
	return nil
}

// Prompt describes just the part drawn in this request. On a continuation,
// from includes the repeated opening so its local clock starts at frame zero.
func (v Performance) Prompt(framing string, from, to, rate int) string {
	var cues strings.Builder
	for i, c := range v.Cues {
		start, end := max(from, c.From), min(to, c.To)
		if start >= end {
			continue
		}
		fmt.Fprintf(&cues, " From %.6f to %.6f seconds,", float64(start-from)/float64(rate), float64(end-from)/float64(rate))
		for _, field := range []struct{ name, value string }{{"expression", c.Expression}, {"gaze", c.Gaze}, {"gesture", c.Gesture}} {
			if text := strings.TrimSpace(field.value); text != "" {
				fmt.Fprintf(&cues, " %s: %s.", field.name, strings.TrimSuffix(text, "."))
			}
		}
		// Otherwise the actor may carry the gesture into the next cue.
		gesture := strings.TrimSpace(c.Gesture)
		continues := i+1 < len(v.Cues) && v.Cues[i+1].From == end && strings.TrimSpace(v.Cues[i+1].Gesture) == gesture
		if gesture != "" && end < to && !continues {
			fmt.Fprintf(&cues, " At %.6f seconds the person finishes the gesture and returns to a relaxed resting pose.", float64(end-from)/float64(rate))
		}
	}
	opening := "Steady front-facing " + framing + " of the person in <Picture 1>"
	if v.NeutralPrompt {
		return opening + " looking directly at the camera." + cues.String()
	}
	if cues.Len() == 0 {
		return opening + " speaking directly to camera."
	}
	return opening + " speaking in time with the recording." + cues.String()
}

// The same two cast IDs always occupy the same sides, even on a reverse
// turn or after the cast list is reordered. Only placement needs the listener.
func (f *Film) listener(speaker *Presenter, id string) (*Presenter, error) {
	if id == "" {
		return nil, nil
	}
	p := f.Production.presenter(id)
	if p == nil || p.ID == speaker.ID {
		return nil, errors.New("choose a different saved presenter to listen")
	}
	portrait, _, _, err := f.presenterPicture(p)
	if err != nil {
		return nil, fmt.Errorf("listener %q: %w", id, err)
	}
	if !portrait.Valid() {
		return nil, fmt.Errorf("choose a portrait for listener %q", id)
	}
	return &Presenter{ID: id, Portrait: portrait}, nil
}
