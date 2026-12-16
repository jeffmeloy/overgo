package bookstudio

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBuildScreenPlanChunkSchemaEnforcesExactBeatKeys(t *testing.T) {
	rf := BuildScreenPlanChunkSchema(4)
	if rf["type"] != "json_schema" {
		t.Fatalf("expected response_format type json_schema, got %v", rf["type"])
	}
	js := rf["json_schema"].(map[string]any)
	schema := js["schema"].(map[string]any)
	props := schema["properties"].(map[string]any)
	beatsObj := props["beats"].(map[string]any)
	req := beatsObj["required"].([]string)
	if len(req) != 4 || req[0] != "beat_1" || req[3] != "beat_4" {
		t.Fatalf("expected required keys beat_1..beat_4, got %v", req)
	}
	if beatsObj["additionalProperties"] != false {
		t.Fatalf("expected additionalProperties=false on beats object")
	}
	bible := BuildStoryBibleSchema()
	if bible["type"] != "json_schema" {
		t.Fatalf("expected story bible json_schema, got %v", bible["type"])
	}
}

func TestParseChunkPlanResponseSplitsScenesAndEnforcesContinuousLatent(t *testing.T) {
	fill := ScaffoldChunkFill{
		Summary: "Act III climax from cemetery to bedroom to front door",
		NewLocations: []AssetCard{
			{ID: "loc-cem", Kind: "location", Name: "Huge new cemetery"},
			{ID: "loc-bed", Kind: "location", Name: "Upstairs bedroom"},
			{ID: "loc-paw", Kind: "prop", Name: "The monkey's paw"},
			{ID: "loc-door", Kind: "location", Name: "Front passage and door"},
		},
		Beats: map[string]ScaffoldBeatFill{
			"beat_1": {
				LocationID:   "loc-cem",
				SceneTitle:   "Cemetery Burial",
				VisualPrompt: "Two elderly figures stand by a fresh grave in winter dusk.",
				CharacterIDs: []string{"char-1", "char-3"},
			},
			"beat_2": {
				LocationID:   "loc-bed",
				SceneTitle:   "Midnight Bedroom",
				VisualPrompt: "Mrs. White weeps at the dark bedroom window.",
				CharacterIDs: []string{"char-1", "char-3"},
				DialogueTurns: []DialogueTurn{
					{SpeakerID: "char-1", Line: "Come back. You will be cold.", VocalDirection: "quiet weary plea"},
					{SpeakerID: "char-3", Line: "It is colder for my son.", VocalDirection: "hollow whisper"},
				},
			},
			"beat_3": {
				// Even if the LLM accidentally puts a prop ID here, Go must keep it in loc-bed
				// and enforce transition_in="continuous_latent" inside the same room.
				LocationID:   "loc-paw",
				SceneTitle:   "Midnight Bedroom",
				VisualPrompt: "Mr. White holds the shrivelled paw in the candlelight.",
				CharacterIDs: []string{"char-1", "char-3"},
				PropIDs:      []string{"loc-paw"},
				DialogueTurns: []DialogueTurn{
					{SpeakerID: "char-3", Line: "The paw! The monkey's paw!", VocalDirection: "frantic cry"},
				},
			},
			"beat_4": {
				LocationID:   "loc-door",
				SceneTitle:   "Empty Street",
				VisualPrompt: "Mrs. White throws open the front door to an empty gas-lit road.",
				CharacterIDs: []string{"char-3", "char-1"},
			},
		},
	}
	raw, err := json.Marshal(fill)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	plan, usedScaffold, err := ParseChunkPlanResponse(string(raw), "III.", 4)
	if err != nil {
		t.Fatalf("ParseChunkPlanResponse: %v", err)
	}
	if !usedScaffold {
		t.Fatalf("expected usedScaffold=true")
	}
	if len(plan.Chapters) != 1 || len(plan.Chapters[0].Scenes) != 3 {
		t.Fatalf("expected 3 scenes (cemetery, bedroom, front door), got %+v", plan.Chapters)
	}
	sc := plan.Chapters[0].Scenes
	if sc[0].LocationID != "loc-cem" || len(sc[0].Shots) != 1 || sc[0].Shots[0].TransitionIn != "dissolve" {
		t.Fatalf("scene 0 mismatch: %+v", sc[0])
	}
	if sc[1].LocationID != "loc-bed" || len(sc[1].Shots) != 2 {
		t.Fatalf("scene 1 mismatch (prop ID should stay in bedroom): %+v", sc[1])
	}
	if sc[1].Shots[1].TransitionIn != "continuous_latent" {
		t.Fatalf("expected Go-owned continuous_latent on same-room continuation, got %q", sc[1].Shots[1].TransitionIn)
	}
	if len(sc[1].Shots[0].DialogueTurns) != 2 {
		t.Fatalf("expected 2 multi-speaker dialogue turns, got %d", len(sc[1].Shots[0].DialogueTurns))
	}
	if sc[2].LocationID != "loc-door" || len(sc[2].Shots) != 1 {
		t.Fatalf("scene 2 mismatch: %+v", sc[2])
	}
}

func TestDialogueEndsCleanlyAndMultiTurnSRTAndStandaloneAssets(t *testing.T) {
	if DialogueEndsCleanly("Well, it's magic. To look at,it") {
		t.Fatalf("expected mid-word truncation to fail DialogueEndsCleanly")
	}
	if DialogueEndsCleanly("They admit no liability at all, but in consideration") {
		t.Fatalf("expected mid-clause truncation to fail DialogueEndsCleanly")
	}
	if !DialogueEndsCleanly("Hark at the wind.") || !DialogueEndsCleanly("It's Herbert!") || !DialogueEndsCleanly("Where is it?") {
		t.Fatalf("expected complete sentences to pass DialogueEndsCleanly")
	}

	// Single-character portrait+fullbody card takes precedence when present (locks face + wardrobe),
	// falling back to standalone portrait when absent; single-room location plate always beats 2x2 grids.
	c := CharacterCard{
		Name:                "Mrs. White",
		VisualPrompt:        "White-haired elderly woman in wool shawl, knitting needles, wing chair by the fire",
		FaceImagePath:       "assets/char-4_portrait.png",
		TurnaroundSheetPath: "assets/char-4_card.png",
	}
	if got := characterCardImagePath(c); got != "assets/char-4_card.png" {
		t.Fatalf("expected single-character card path, got %q", got)
	}
	cPortraitOnly := c
	cPortraitOnly.TurnaroundSheetPath = ""
	if got := characterCardImagePath(cPortraitOnly); got != "assets/char-4_portrait.png" {
		t.Fatalf("expected portrait fallback, got %q", got)
	}
	if cleaned := cleanCharacterVisualPrompt(c); strings.Contains(strings.ToLower(cleaned), "knitting") || strings.Contains(strings.ToLower(cleaned), "wing chair") {
		t.Fatalf("expected temporary props stripped from character prompt, got %q", cleaned)
	}
	loc := AssetCard{ImagePath: "assets/loc-1.png", GridSheetPath: "assets/loc-1_grid.png"}
	if got := locationSheetImagePath(loc); got != "assets/loc-1.png" {
		t.Fatalf("expected standalone ImagePath, got %q", got)
	}

	// Multi-turn SRT emits one timed cue per speaker turn.
	srtPath := filepath.Join(t.TempDir(), "multi.srt")
	err := WriteSubtitlesSRT(srtPath, []ShotTimelineItem{{
		ShotID:      "ch1-sc1-sh01",
		DurationSec: 10.0,
		DialogueTurns: []DialogueTurn{
			{SpeakerID: "char-1", Line: "Hark at the wind."},
			{SpeakerID: "char-2", Line: "I'm listening. Check."},
		},
		SpeakerNames: map[string]string{"char-1": "Mr. White", "char-2": "Herbert"},
	}})
	if err != nil {
		t.Fatalf("WriteSubtitlesSRT: %v", err)
	}
	raw, _ := os.ReadFile(srtPath)
	txt := string(raw)
	if !strings.Contains(txt, "Mr. White: Hark at the wind.") || !strings.Contains(txt, "Herbert: I'm listening. Check.") {
		t.Fatalf("expected per-speaker timed SRT cues, got:\n%s", txt)
	}
}

func TestSplitBookChaptersSkipsTitlePreambleBeforeActI(t *testing.T) {
	story := "THE MONKEY'S PAW\nby W.W. Jacobs\n\nI.\n\nWithout, the night was cold and wet, and father and son were at chess.\n\nII.\n\nIn the brightness of the wintry sun next morning, the paw lay on the sideboard.\n\nIII.\n\nIn the huge new cemetery, some two miles distant, the old people buried their dead.\n"
	chaps := SplitBookChaptersWithBeatWords(story, 6, 120)
	if len(chaps) != 3 {
		t.Fatalf("expected exactly 3 chapters (I, II, III) with title preamble dropped, got %d: %+v", len(chaps), chaps)
	}
	if chaps[0].Title != "I." || chaps[1].Title != "II." || chaps[2].Title != "III." {
		t.Fatalf("unexpected chapter titles: %q, %q, %q", chaps[0].Title, chaps[1].Title, chaps[2].Title)
	}
}

func TestContinuityCatchesProseNarrationTagTruncatedVisualAndWordOverflow(t *testing.T) {
	p := &Project{
		ID:     "proj-lint",
		Config: ProjectConfig{FPS: 24, VideoEngine: EngineMiniMaxH3Ref2VA, MultiPassScreenplay: true},
		Characters: []CharacterCard{
			{ID: "char-1", Name: "Mr. White"},
			{ID: "char-2", Name: "Mrs. White"},
		},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID: "ch1-sc1",
				Shots: []Shot{{
					ID:            "ch1-sc1-sh01",
					Mode:          "t2v",
					TransitionIn:  "dissolve",
					TargetSeconds: 14.0,
					CharacterIDs:  []string{"char-2"},
					VisualPrompt:  "Mrs. White struggles with the front door bolt in the dark hall and her",
					DialogueTurns: []DialogueTurn{
						{SpeakerID: "char-2", Line: "The bolt, she cried, loudly. Come down quickly, I cannot reach it from here and the heavy front door is shaking violently in the terrible freezing night wind outside while our son stands waiting on the cold wet step."},
					},
				}},
			}},
		}},
	}
	SyncShotDialogueFromTurns(&p.Chapters[0].Scenes[0].Shots[0])
	rep := ValidateScreenplayContinuity(p)
	if rep.Pass {
		t.Fatalf("expected lint failure, got pass=true")
	}
	codes := map[string]bool{}
	for _, iss := range rep.Issues {
		if iss.Severity == "error" {
			codes[iss.Code] = true
		}
	}
	for _, want := range []string{"truncated_visual_prompt", "prose_narration_in_dialogue", "rushed_pacing"} {
		if !codes[want] {
			t.Fatalf("expected blocking error %q, got issues: %+v", want, rep.Issues)
		}
	}
}

func TestExitingCharacterNotResurrectedInBackground(t *testing.T) {
	p := &Project{
		ID:     "proj-exit",
		Config: ProjectConfig{FPS: 24, VideoEngine: EngineMiniMaxH3Ref2VA, MultiPassScreenplay: true},
		Characters: []CharacterCard{
			{ID: "char-1", Name: "Mr. White"},
			{ID: "char-2", Name: "Mrs. White"},
			{ID: "char-3", Name: "Herbert White"},
		},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID:         "ch1-sc1",
				LocationID: "loc-1",
				Shots: []Shot{
					{ID: "ch1-sc1-sh01", Mode: "t2v", TransitionIn: "dissolve", TargetSeconds: 9.0, CharacterIDs: []string{"char-1", "char-2", "char-3"}, VisualPrompt: "Family eats breakfast together."},
					{ID: "ch1-sc1-sh02", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 9.0, CharacterIDs: []string{"char-1", "char-2", "char-3"}, ExitingCharacterIDs: []string{"char-3"}, VisualPrompt: "Herbert waves goodbye and walks down the sunlit road."},
					{ID: "ch1-sc1-sh03", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 8.0, CharacterIDs: []string{"char-1", "char-2"}, VisualPrompt: "Mr. and Mrs. White remain alone in the parlour."},
					{ID: "ch1-sc1-sh04", Mode: "continue", TransitionIn: "continuous_latent", TargetSeconds: 8.0, CharacterIDs: []string{"char-1", "char-2"}, VisualPrompt: "Mrs. White watches a stranger at the garden gate."},
				},
			}},
		}},
	}
	rep := ValidateScreenplayContinuity(p)
	for _, iss := range rep.Issues {
		if iss.Code == "vanishing_character" && iss.CharacterID == "char-3" {
			t.Fatalf("exited character char-3 should not be flagged as vanishing: %+v", iss)
		}
	}
}
