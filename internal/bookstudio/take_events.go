package bookstudio

import (
	"fmt"
	"strings"

	"overgo/internal/speechactivity"
)

var eventChecks = map[string]string{
	"unexpected_music": "music", "missing_music": "music", "music_unknown": "music",
	"unexpected_singing": "singing", "missing_singing": "singing", "singing_unknown": "singing",
}

// Only sound named in this shot belongs in the raw take. A later
// soundtrack, a line of dialogue or a narrator saying "music" does not.
// Explicit negatives apply to the sound that follows them in the clause.
func eventIntent(sound, class string) (wanted, forbidden bool) {
	sound = strings.ReplaceAll(strings.ToLower(sound), "music-free", "no music")
	for clause := range strings.FieldsFuncSeq(sound, func(r rune) bool { return strings.ContainsRune(",.;!?\n", r) }) {
		negative := false
		for word := range strings.FieldsSeq(clause) {
			switch word {
			case "without", "no", "never", "not":
				negative = true
			case "but", "with":
				negative = false
			case "sing", "sings", "singing":
				word = "singing"
			case "music", "accompaniment", "instrumental", "soundtrack":
				word = "music"
			default:
				continue
			}
			if word == class {
				wanted = wanted || !negative
				forbidden = forbidden || negative
			}
		}
	}
	return wanted, forbidden
}

// Measure the two independent detector columns separately. An absent
// class is unmeasured, whereas an empty column is a measured absence.
func (s TakeSpeech) checkEvents(sound string) (found []Finding, measured []string) {
	for _, class := range []string{"music", "singing"} {
		spans, known := s.Events[class]
		want, forbidden := eventIntent(sound, class)
		if !known && !want && !forbidden {
			continue
		}
		report := func(code, detail string) {
			found = append(found, Finding{Code: code, Detail: detail, Fix: "Listen to the original take before choosing it."})
		}
		if !known || want && forbidden || len(spans) > 0 && spans[len(spans)-1].Span.End > s.Samples {
			report(class+"_unknown", "Could not verify "+class+" against the requested sound")
			continue
		}
		if err := speechactivity.ValidateTimeline(spans); err != nil {
			report(class+"_unknown", fmt.Sprintf("Invalid %s timeline: %v", class, err))
			continue
		}
		measured = append(measured, class)
		if want && len(spans) == 0 {
			report("missing_"+class, "No "+class+" was detected in this take")
		} else if !want {
			for _, event := range spans {
				report("unexpected_"+class, fmt.Sprintf("Unrequested %s at samples %d to %d", class, event.Span.Start, event.Span.End))
			}
		}
	}
	return found, measured
}
