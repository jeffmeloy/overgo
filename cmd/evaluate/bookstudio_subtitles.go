package main

import (
	_ "embed"
	"fmt"
	"math"
	"strings"

	"overgo/internal/artifact"
)

//go:embed bookstudio_subtitles.json
var subtitleProfile []byte

type subtitleTiming struct {
	OpeningSeconds, ActSeconds                               float64
	BlackFadeSeconds, DissolveSeconds, MinCrossfadeSeconds   float64
	MaxFadeFraction, MinFadeSeconds                          float64
	DialogGapSeconds, TurnMarginSeconds, MinAvailableSeconds float64
	TurnGapSeconds, MinTurnSeconds                           float64
}

type bookSubtitles struct {
	Cards, Match    bool
	Cues, OverlapMS int
	SHA256          string
}

// Reconstruct BookStudio e0f7f5d2d cinema cues independently of the SRT.
// Drive cuts from the audit frame grid. A fade can overlap dialogue even
// when the subtitle bytes agree, so report that time separately.
func (r *bookReplay) subtitles(p bookProject, cards bool, reference string, timing subtitleTiming) (bookSubtitles, string) {
	result := bookSubtitles{Cards: cards}
	names := map[string]string{}
	for _, c := range p.Characters {
		names[c.ID] = strings.TrimSpace(c.Name)
	}
	var text strings.Builder
	stamp := func(ms int) string {
		return fmt.Sprintf("%02d:%02d:%02d,%03d", ms/3600000, ms/60000%60, ms/1000%60, ms%1000)
	}
	last := 0
	cue := func(start, end float64, line string) {
		from, to := int(math.Round(start*1000)), int(math.Round(end*1000))
		result.Cues++
		result.OverlapMS += max(0, min(last, to)-from)
		last = max(last, to)
		fmt.Fprintf(&text, "%d\n%s --> %s\n%s\n\n", result.Cues, stamp(from), stamp(to), line)
	}
	var cursor, previous float64
	if cards {
		cursor = timing.OpeningSeconds // opening title
	}
	i := 0
	for _, chapter := range p.Chapters {
		act := cards
		for _, scene := range chapter.Scenes {
			for _, shot := range scene.Shots {
				clip := r.Clips[i]
				i++
				duration := float64(clip.Frames-clip.StartFrame-shot.NLE.Out) / float64(r.FPS)
				if act {
					cursor += timing.ActSeconds // act intertitle
					act = false
				} else {
					fade := 0.0
					switch strings.ToLower(strings.TrimSpace(shot.Transition)) {
					case "fade", "fade_black":
						fade = timing.BlackFadeSeconds
					case "dissolve":
						fade = p.Config.Crossfade
						if fade < timing.MinCrossfadeSeconds {
							fade = timing.DissolveSeconds
						}
					}
					if limit := min(previous, duration) * timing.MaxFadeFraction; limit >= timing.MinFadeSeconds {
						cursor -= math.Round(min(limit, fade)*100) / 100
					}
				}
				shot.emit(timing, cursor, duration, names, cue)
				cursor += duration
				previous = duration
			}
		}
	}
	result.SHA256 = artifact.SHA256Hex([]byte(text.String()))
	result.Match = result.SHA256 == reference
	return result, text.String()
}

type bookDialogue struct {
	Dialog string `json:"dialog_text"`
	Turns  []struct {
		Speaker string `json:"speaker_id"`
		Line    string
	} `json:"dialogue_turns"`
}

func (d bookDialogue) emit(timing subtitleTiming, start, duration float64, names map[string]string, cue func(float64, float64, string)) {
	if len(d.Turns) == 0 {
		if line := strings.TrimSpace(d.Dialog); line != "" {
			end := start + duration
			if duration > timing.DialogGapSeconds {
				end -= timing.DialogGapSeconds
			}
			cue(start, end, line)
		}
		return
	}
	words, turns := 0, 0
	for _, turn := range d.Turns {
		if n := len(strings.Fields(turn.Line)); n > 0 {
			words += n
			turns++
		}
	}
	// Reserve a quarter second on either side of spoken turns
	// if that leaves at least 800 ms. Split by spoken word count.
	if duration-2*timing.TurnMarginSeconds >= timing.MinAvailableSeconds {
		start += timing.TurnMarginSeconds
		duration -= 2 * timing.TurnMarginSeconds
	}
	for _, turn := range d.Turns {
		line := strings.TrimSpace(turn.Line)
		if line == "" {
			continue
		}
		span := duration * (float64(len(strings.Fields(line))) / float64(words))
		end := start + span
		if end-timing.TurnGapSeconds > start+timing.MinTurnSeconds {
			end -= timing.TurnGapSeconds
		}
		if name := names[turn.Speaker]; turns > 1 && name != "" {
			line = name + ": " + line
		}
		cue(start, end, line)
		start += span
	}
}
