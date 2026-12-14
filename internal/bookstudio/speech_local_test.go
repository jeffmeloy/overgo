package bookstudio

import (
	"strings"
	"testing"
)

func TestWordMatchScoreAndCondenseSpokenLine(t *testing.T) {
	if got := WordMatchScore("Hark at the wind!", "hark at the wind"); got != 1.0 {
		t.Fatalf("exact match score=%v, want 1.0", got)
	}
	if got := WordMatchScore("It had a spell put on it by an old fakir.", "it had a spell put on it by an old fakir"); got != 1.0 {
		t.Fatalf("punctuation-normalized match score=%v, want 1.0", got)
	}
	if got := WordMatchScore("Sounds like the Arabian Nights.", "completely different unrelated words here"); got > 0.25 {
		t.Fatalf("mismatch score=%v, want <=0.25", got)
	}

	cleaned := cleanSpokenScript("Sounds like the _Arabian Nights_,")
	if cleaned != "Sounds like the Arabian Nights." {
		t.Fatalf("CleanSpokenScript=%q", cleaned)
	}

	longProse := "Without, the night was cold and wet, but in the small parlour of Laburnam Villa the blinds were drawn and the fire burned brightly. Father and son were at chess, the former putting his king into sharp perils. ‘That is the worst of living so far out, pathway is a bog and the road is a torrent,’ bawled Mr. White, while his wife knitted placidly by the glowing hearth and watched them both with amusement."
	condensed := CondenseSpokenLine(longProse)
	if len(strings.Fields(condensed)) > 36 || !strings.Contains(condensed, "worst of living so far out") {
		t.Fatalf("CondenseSpokenLine=%q", condensed)
	}
}
