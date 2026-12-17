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

func TestLintH3CleanFrameFX(t *testing.T) {
	bad := "35mm cinema shot with subtle film grain, crackling hearth fire and flickering lamp. <d>[English] Listen to that crackling fire!</d>"
	got := LintH3CleanFrameFX(bad)
	if len(got) < 4 {
		t.Fatalf("expected 4 CFG=1 FX hits outside <d>, got %v", got)
	}
	clean := "Realistic live-action period cinema style with warm steady hearth firelight and low fire whisper. <d>[English] Listen to that crackling 35mm film!</d>"
	if hits := LintH3CleanFrameFX(clean); len(hits) != 0 {
		t.Fatalf("expected clean wording (and dialogue inside <d>) to pass cleanly, got %v", hits)
	}
}

func TestRepairPromptStructuredBeatsAndTwoPanelCard(t *testing.T) {
	req := DirectRequest{
		SceneMood: "warm steady hearth glow",
		Bindings: []ReferenceBinding{
			{Picture: 1, Subject: 1, Audio: 1, Role: RoleCharacter, Label: "Mr. White", ImagePath: "/tmp/char-1_card.png", RequiredInShot: true},
			{Picture: 2, Subject: 2, Role: RoleEnvironment, Label: "Parlour", ImagePath: "/tmp/loc-1.png", RequiredInShot: true},
		},
		ActorPositions: []StageActorPosition{
			{SubjectIndex: 1, CharacterName: "Mr. White", Position: "seated left of the chess table", Posture: "leaning forward"},
		},
		PerformanceBeats: []StagePerformanceBeat{
			{SubjectIndex: 1, AudioIndex: 1, CharacterName: "Mr. White", PhysicalAction: "sets a wooden pawn down", Emotion: "sheepish", Dialog: "Hark at the wind.", VocalTone: "gruff"},
		},
		Dialogue: []DialogueLine{
			{SubjectIndex: 1, SpeakerTag: "S1", CharacterName: "Mr. White", Text: "Hark at the wind."},
		},
	}
	sec, rep := RepairPrompt("", req, defaultSceneAnalysis(req))
	if !strings.Contains(sec.SubjectDefinitions, "<Subject 1> is Mr. White from <Picture 1>") {
		t.Fatalf("expected clean <Picture 1> citation in subject_definitions, got:\n%s", sec.SubjectDefinitions)
	}
	if strings.Contains(sec.SubjectDefinitions, "portrait on the left") {
		t.Fatalf("subject_definitions must not include spatial layout text that causes duplicate characters, got:\n%s", sec.SubjectDefinitions)
	}
	if !strings.Contains(sec.SubjectDefinitions, "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)") {
		t.Fatalf("expected dedicated <Audio 1> line in subject_definitions, got:\n%s", sec.SubjectDefinitions)
	}
	if !strings.Contains(sec.DetailedDescription, "closes their lips.") {
		t.Fatalf("expected explicit mouth-closing instruction after </d>, got:\n%s", sec.DetailedDescription)
	}
	if sec.NonDiegeticMusic != "N/A" {
		t.Fatalf("expected non_diegetic_music=N/A on dialogue clip, got %q", sec.NonDiegeticMusic)
	}
	if fx := LintH3CleanFrameFX(sec.Render()); len(fx) != 0 {
		t.Fatalf("repaired structured prompt should have zero CFG=1 FX poison terms, got %v\n%s", fx, sec.Render())
	}
	if rep.Status == ValidationFail {
		t.Fatalf("expected passing validation, got errors=%v warnings=%v", rep.Errors, rep.Warnings)
	}
}
