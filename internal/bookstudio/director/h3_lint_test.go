package director

import (
	"strings"
	"testing"
)

func TestLintH3NegativeWording(t *testing.T) {
	// Forbidden visual negatives outside <d> must be caught.
	bad := "A dark parlour. No photographs appear anywhere on the walls. He sits without a hat. <d>[English] No, never open that door!</d>"
	got := LintH3NegativeWording(bad)
	if len(got) != 2 {
		t.Fatalf("expected 2 negative-wording hits outside <d>, got %v", got)
	}
	for _, h := range got {
		if strings.Contains(h, "open") {
			t.Fatalf("dialogue inside <d> should never be flagged: %v", got)
		}
	}

	// MiniMax-tested house silence/anti-text lines must be exempted.
	okPrompt := "Candlelit parlour. No one speaks. There is no writing anywhere in the picture."
	if hits := LintH3NegativeWording(okPrompt); len(hits) != 0 {
		t.Fatalf("expected house negative lines to pass cleanly, got %v", hits)
	}
}

func TestStripDiffusionFiller(t *testing.T) {
	in := "Masterpiece, 8k, ultra-detailed Victorian parlour. <Subject 1> (S1) says: <d>[English] What a masterpiece!</d>"
	clean, removed := StripDiffusionFiller(in)
	if len(removed) < 3 {
		t.Fatalf("expected at least 3 filler terms removed, got %v", removed)
	}
	if strings.Contains(strings.ToLower(clean), "8k") || strings.Contains(strings.ToLower(clean), "ultra-detailed") {
		t.Fatalf("expected filler stripped outside dialogue, got %q", clean)
	}
	if !strings.Contains(clean, "<d>[English] What a masterpiece!</d>") {
		t.Fatalf("dialogue inside <d> must remain untouched, got %q", clean)
	}
}

func TestSanitizeSilentShotPrompt(t *testing.T) {
	silent := "<Subject 1> is Mrs. White from <Picture 1> using <Audio 1> speaking in this scene.\nEmpty misty doorway."
	got := SanitizeSilentShotPrompt(silent)
	if strings.Contains(got, "<Audio 1>") || strings.Contains(got, "speaking in this scene") {
		t.Fatalf("expected silent shot audio ref & speaking text stripped, got %q", got)
	}
	if !strings.Contains(got, "does not speak") {
		t.Fatalf("expected explicit silent phrasing, got %q", got)
	}

	speaking := "<Subject 1> is Mrs. White using <Audio 1> speaking in this scene. <d>[English] Open the door!</d>"
	if unchanged := SanitizeSilentShotPrompt(speaking); unchanged != speaking {
		t.Fatalf("speaking shot must remain untouched, got %q", unchanged)
	}
}
