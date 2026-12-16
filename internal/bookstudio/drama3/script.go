package drama3

import (
	"fmt"
	"strings"
)

// SpeakerTurn describes one dramatic line in a multi-character scene.
type SpeakerTurn struct {
	SpeakerSlot int    `json:"speaker_slot"` // 0-based speaker slot mapped from CharacterCard.SlotIndex
	SpeakerName string `json:"speaker_name"`
	Direction   string `json:"direction,omitempty"` // e.g. "whispering", "laughs", "tense, low voice"
	Text        string `json:"text"`
}

// FormatScenePrompt formats ordered BookStudio dialog turns into Drama 3's
// multi-speaker dramatic markup (<|speaker:N|> with optional inline performance tags)
// so an entire scene can be synthesized coherently with consistent speaker identities.
func FormatScenePrompt(turns []SpeakerTurn) string {
	var b strings.Builder
	for _, t := range turns {
		text := strings.TrimSpace(t.Text)
		if text == "" {
			continue
		}
		slot := t.SpeakerSlot
		if slot < 0 {
			slot = 0
		}
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "<|speaker:%d|>", slot)
		if tag := normalizeDirectionTag(t.Direction); tag != "" {
			b.WriteByte(' ')
			b.WriteString(tag)
		}
		b.WriteByte(' ')
		b.WriteString(text)
	}
	return b.String()
}

func normalizeDirectionTag(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	if strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]") {
		return s
	}
	// Strip outer punctuation and wrap rich natural-language vocal/emotional acting
	// direction in inline brackets (Drama 3 supports full descriptive stage directions
	// such as "[warm gravelly British baritone, chuckling ruefully, animated cadence]").
	s = strings.Trim(s, "()[]\"' ")
	if s == "" {
		return ""
	}
	if len(s) > 180 {
		s = strings.TrimSpace(s[:180])
	}
	return "[" + s + "]"
}
