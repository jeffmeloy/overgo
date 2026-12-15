package bookstudio

import (
	"encoding/json"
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
}

func TestParseChunkPlanResponseSplitsScenesOnLocationChange(t *testing.T) {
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
				TransitionIn: "dissolve",
			},
			"beat_2": {
				LocationID:   "loc-bed",
				SceneTitle:   "Midnight Bedroom",
				VisualPrompt: "Mrs. White weeps at the dark bedroom window.",
				CharacterIDs: []string{"char-1", "char-3"},
				SpeakerID:    "char-1",
				DialogText:   "Come back. You will be cold.",
				TransitionIn: "dissolve",
			},
			"beat_3": {
				// Even if the LLM accidentally puts a prop ID here, Go must keep it in loc-bed.
				LocationID:   "loc-paw",
				SceneTitle:   "Midnight Bedroom",
				VisualPrompt: "Mr. White holds the shrivelled paw in the candlelight.",
				CharacterIDs: []string{"char-1", "char-3"},
				SpeakerID:    "char-3",
				DialogText:   "The paw! The monkey's paw!",
				TransitionIn: "continuous_latent",
			},
			"beat_4": {
				LocationID:   "loc-door",
				SceneTitle:   "Empty Street",
				VisualPrompt: "Mrs. White throws open the front door to an empty gas-lit road.",
				CharacterIDs: []string{"char-3", "char-1"},
				TransitionIn: "cut",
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
	if sc[0].LocationID != "loc-cem" || len(sc[0].Shots) != 1 {
		t.Fatalf("scene 0 mismatch: %+v", sc[0])
	}
	if sc[1].LocationID != "loc-bed" || len(sc[1].Shots) != 2 {
		t.Fatalf("scene 1 mismatch (prop ID should stay in bedroom): %+v", sc[1])
	}
	if sc[2].LocationID != "loc-door" || len(sc[2].Shots) != 1 {
		t.Fatalf("scene 2 mismatch: %+v", sc[2])
	}
}
