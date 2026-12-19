package director

import (
	"context"
	"strings"
	"testing"
)

func TestTwoPassDirectorValidatesAndRepairsH3Contracts(t *testing.T) {
	req := DirectRequest{
		ShotID:         "ch1-sc1-sh01",
		SceneTitle:     "Laburnam Villa Parlor",
		SceneMood:      "gothic warm firelight",
		BeatPrompt:     "Mr. White studies the chess board nervously while storm wind batters the window.",
		CameraHint:     "medium push-in, 35mm anamorphic",
		BlockingNote:   "Actor 1 seated left of fireplace facing Actor 2 across chess table; camera pushes 1.2m toward Actor 1",
		DurationSec:    4.5,
		FlavourSkillID: "gothic_suspense",
		Bindings: []ReferenceBinding{
			{Picture: 1, Subject: 1, Role: RoleCharacter, Label: "Mr. White", IdentityPrompt: "elderly Victorian gentleman with silver beard and tweed jacket", RequiredInShot: true},
			{Picture: 2, Subject: 2, Role: RoleEnvironment, Label: "Laburnam Villa Parlor", IdentityPrompt: "rainy Victorian parlor with glowing coal hearth", RequiredInShot: true},
			{Picture: 3, Subject: 0, Role: RoleStoryboard, Label: "3D Action Blocking Guide", RequiredInShot: true},
		},
		Dialogue: []DialogueLine{
			{SpeakerTag: "S1", SubjectIndex: 1, CharacterName: "Mr. White", VocalCue: "tense, gruff", Text: "Hark at the wind!"},
		},
		Continuity: ContinuityContext{Mode: "new_clip"},
	}

	// Simulate an LLM Pass 2 that drops <Picture 1>, hallucinates <Subject 9>, and paraphrases dialogue.
	callCount := 0
	mockChat := func(ctx context.Context, sys, user string) (string, error) {
		callCount++
		if callCount == 1 {
			return `{"participating_subjects":[1,2],"blocking_summary":"Mr. White leans over chess board near hearth","camera_plan":"slow 35mm dolly push-in","lighting_continuity":"warm orange hearth glow against cold blue storm glass","action_beats":["studies chess board","glances toward window","speaks tensely"],"facial_performance":"furrowed brow, clear lip sync","soundscape_cue":"crackling fire and lashing rain","music_cue":"low solo cello drone"}`, nil
		}
		return `subject_definitions:
<Subject 1> is Mr. White.

summary:
[dolly push-in] Mr. White plays chess.

retention_analysis:
Keep lighting warm.

detailed_description:
<Subject 9> walks across the room while Mr. White mutters about the storm.

overall_soundscape:
Rain and fire.

non_diegetic_music:
Quiet cello.`, nil
	}

	res, err := TwoPassDirect(context.Background(), mockChat, req)
	if err != nil {
		t.Fatalf("TwoPassDirect: %v", err)
	}
	if res.PassCount != 2 {
		t.Fatalf("PassCount=%d, want 2", res.PassCount)
	}
	if !res.Validation.AutoRepaired || res.Validation.Status != ValidationPass {
		t.Fatalf("expected auto-repaired PASS, got %+v\nprompt:\n%s", res.Validation, res.PromptText)
	}
	for _, want := range []string{
		"<Subject 1> is Mr. White from <Picture 1>",
		"<Subject 2> is Laburnam Villa Parlor from <Picture 2>",
		"<Picture 3>",
		"[Shot 1]",
		"fully_preserved",
		"<Subject 1> (S1), tense, gruff, says: <d>[English] Hark at the wind!</d>",
	} {
		if !strings.Contains(res.PromptText, want) {
			t.Fatalf("repaired prompt missing %q:\n%s", want, res.PromptText)
		}
	}
	if strings.Contains(res.PromptText, "<Subject 9>") {
		t.Fatalf("hallucinated <Subject 9> was not stripped:\n%s", res.PromptText)
	}
}

func TestSanitizeH3DialogueRemovesEllipsesAndRepeatedMarks(t *testing.T) {
	if got := SanitizeH3Dialogue("Wait... what happened?!?"); got != "Wait, what happened?" {
		t.Fatalf("SanitizeH3Dialogue = %q, want %q", got, "Wait, what happened?")
	}
	if got := SanitizeH3Dialogue("Hark at the wind"); got != "Hark at the wind." {
		t.Fatalf("SanitizeH3Dialogue = %q, want %q", got, "Hark at the wind.")
	}
}

func TestRepairPromptSplitsMergedMultiSpeakerDialogueAndStripsStubs(t *testing.T) {
	req := DirectRequest{
		ShotID: "ch1-sc1-sh01",
		Bindings: []ReferenceBinding{
			{Picture: 1, Subject: 1, Role: RoleCharacter, Label: "Mr. White", RequiredInShot: true},
			{Picture: 2, Subject: 2, Role: RoleCharacter, Label: "Herbert White", RequiredInShot: true},
		},
		Dialogue: []DialogueLine{
			{SpeakerTag: "S1", SubjectIndex: 1, CharacterName: "Mr. White", VocalCue: "gruff British baritone", Text: "Hark at the wind!"},
			{SpeakerTag: "S2", SubjectIndex: 2, CharacterName: "Herbert White", VocalCue: "bright British tenor", Text: "Mate! Look at the board, Father!"},
		},
	}
	mergedPrompt := `subject_definitions:
<Subject 1> is Mr. White from <Picture 1>.
<Subject 2> is Herbert White from <Picture 2>.

summary:
[push-in] Chess match by the hearth.

retention_analysis:
<Picture 1>: fully_preserved. <Picture 2>: fully_preserved.

detailed_description:
[Shot 1] <Subject 1> (S1), gruff British baritone, says: <d>[English] Hark at the wind! Mate! Look at the board, Father!</d> overall_s

overall_soundscape:
Low hearth whisper and steady rain against the glass.

non_diegetic_music:
N/A`

	sec, rep := RepairPrompt(mergedPrompt, req, SceneAnalysis{})
	if rep.Status != ValidationPass {
		t.Fatalf("expected PASS after multi-speaker split, got %+v\ndesc=%s", rep, sec.DetailedDescription)
	}
	if strings.Contains(sec.DetailedDescription, "overall_s") {
		t.Fatalf("expected truncated overall_s stub stripped: %s", sec.DetailedDescription)
	}
	if !strings.Contains(sec.DetailedDescription, "<d>[English] Hark at the wind!</d> <Subject 2> (S2), bright British tenor, says: <d>[English] Mate! Look at the board, Father!</d>") {
		t.Fatalf("expected merged dialogue split into explicit (S1)/(S2) turns, got:\n%s", sec.DetailedDescription)
	}
}

func TestOffscreenVoiceDetachesFromOnscreenSubjectAndLocksClosedLips(t *testing.T) {
	req := DirectRequest{
		ShotID:         "ch1-sc3-sh01",
		FlavourSkillID: "stylized_cartoon",
		Bindings: []ReferenceBinding{
			{Picture: 1, Subject: 1, Role: RoleCharacter, Label: "Hero", RequiredInShot: true},
			{Picture: 2, Subject: 2, Role: RoleEnvironment, Label: "Void", RequiredInShot: true},
		},
		PerformanceBeats: []StagePerformanceBeat{
			{
				SubjectIndex:   1,
				CharacterName:  "Hero",
				PhysicalAction: "freezes wide-eyed staring at glowing floating text",
				Emotion:        "stunned bewilderment",
				Dialog:         "Surviving humans take note.",
				VocalTone:      "booming synthetic robotic male announcer",
				Offscreen:      true,
				OffscreenLabel: "disembodied synthetic robotic AI voice",
			},
			{
				SubjectIndex:   1,
				CharacterName:  "Hero",
				PhysicalAction: "shouts upward waving his hand",
				Emotion:        "frantic panic",
				Dialog:         "Who is there?",
				VocalTone:      "shouting bewildered American baritone",
			},
		},
	}
	desc := composeFallbackDescription(req, SceneAnalysis{})
	if strings.Contains(desc, "<Subject 1> (S1)") {
		t.Fatalf("off-screen AI voice must NEVER attach <Subject 1> to (S1):\n%s", desc)
	}
	if !strings.Contains(desc, "keeping their lips completely closed listening silently") {
		t.Fatalf("expected explicit closed-lip listener lock on <Subject 1>:\n%s", desc)
	}
	if !strings.Contains(desc, "An off-screen disembodied synthetic robotic AI voice (S1)") {
		t.Fatalf("expected detached off-screen (S1) voiceover:\n%s", desc)
	}
	if !strings.Contains(desc, "<Subject 1> (S2)") {
		t.Fatalf("expected on-screen Hero reply to receive distinct speaker tag (S2):\n%s", desc)
	}
}
