package bookstudio

import (
	"encoding/json"
	"fmt"
	"strings"
)

// ScaffoldBeatFill holds the creative values filled in by the LLM for one
// Go-scaffolded story beat key ("beat_1".."beat_N"). Structural fields (shot ID,
// scene boundaries, mode/parent_shot_id, seed, pacing bounds) are generated
// deterministically in Go code rather than invented by the LLM.
type ScaffoldBeatFill struct {
	LocationID             string   `json:"location_id"`
	SceneTitle             string   `json:"scene_title"`
	Mood                   string   `json:"mood"`
	TimeOfDay              string   `json:"time_of_day"`
	LightingKey            string   `json:"lighting_key"`
	ColorPalette           string   `json:"color_palette"`
	MusicMotif             string   `json:"music_motif"`
	VisualPrompt           string   `json:"visual_prompt"`
	ActionBeats            []string `json:"action_beats"`
	Camera                 string   `json:"camera"`
	CharacterIDs           []string `json:"character_ids"`
	BackgroundCharacterIDs []string `json:"background_character_ids"`
	SpeakerID              string   `json:"speaker_id"`
	DialogText             string   `json:"dialog_text"`
	VocalDirection         string   `json:"vocal_direction"`
	Soundscape             string   `json:"soundscape"`
	EntryState             string   `json:"entry_state"`
	ExitState              string   `json:"exit_state"`
	TransitionIn           string   `json:"transition_in"`
}

// ScaffoldChunkFill is the strict slot-filling payload returned by an LLM
// constrained by BuildScreenPlanChunkSchema.
type ScaffoldChunkFill struct {
	Summary       string                      `json:"summary"`
	NewCharacters []CharacterCard             `json:"new_characters"`
	NewLocations  []AssetCard                 `json:"new_locations"`
	Beats         map[string]ScaffoldBeatFill `json:"beats"`
}

// BuildScreenPlanChunkSchema builds a strict OpenAI/llama.cpp json_schema
// response_format payload whose keys ("beat_1".."beat_N") are generated
// deterministically in Go code. Constrained GBNF decoding guarantees exact
// 1-to-1 beat coverage, valid enums, and bounded output length (eliminating
// free-form JSON repetition loops and skipped story beats).
func BuildScreenPlanChunkSchema(beatCount int) map[string]any {
	if beatCount < 1 {
		beatCount = 1
	}
	beatProps := map[string]any{}
	beatRequired := make([]string, 0, beatCount)
	for i := 1; i <= beatCount; i++ {
		key := fmt.Sprintf("beat_%d", i)
		beatRequired = append(beatRequired, key)
		beatProps[key] = beatSlotJSONSchema()
	}

	schema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []string{"summary", "new_characters", "new_locations", "beats"},
		"properties": map[string]any{
			"summary": map[string]any{
				"type":      "string",
				"maxLength": 180,
			},
			"new_characters": map[string]any{
				"type":     "array",
				"maxItems": 5,
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"id", "name", "description", "visual_prompt", "voice_profile"},
					"properties": map[string]any{
						"id":            map[string]any{"type": "string", "maxLength": 32},
						"name":          map[string]any{"type": "string", "maxLength": 64},
						"description":   map[string]any{"type": "string", "maxLength": 180},
						"visual_prompt": map[string]any{"type": "string", "maxLength": 240},
						"voice_profile": map[string]any{"type": "string", "maxLength": 64},
					},
				},
			},
			"new_locations": map[string]any{
				"type":     "array",
				"maxItems": 5,
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"id", "kind", "name", "visual_prompt", "reverse_visual_prompt"},
					"properties": map[string]any{
						"id":                    map[string]any{"type": "string", "maxLength": 32},
						"kind":                  map[string]any{"type": "string", "enum": []string{"location", "prop"}},
						"name":                  map[string]any{"type": "string", "maxLength": 64},
						"visual_prompt":         map[string]any{"type": "string", "maxLength": 240},
						"reverse_visual_prompt": map[string]any{"type": "string", "maxLength": 240},
					},
				},
			},
			"beats": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             beatRequired,
				"properties":           beatProps,
			},
		},
	}

	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   fmt.Sprintf("bookstudio_screen_plan_%d_beats", beatCount),
			"strict": true,
			"schema": schema,
		},
	}
}

func beatSlotJSONSchema() map[string]any {
	return map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required": []string{
			"location_id", "scene_title", "mood", "time_of_day", "lighting_key",
			"color_palette", "music_motif", "visual_prompt", "action_beats", "camera",
			"character_ids", "background_character_ids", "speaker_id", "dialog_text",
			"vocal_direction", "soundscape", "entry_state", "exit_state", "transition_in",
		},
		"properties": map[string]any{
			"location_id":   map[string]any{"type": "string", "maxLength": 32},
			"scene_title":   map[string]any{"type": "string", "maxLength": 80},
			"mood":          map[string]any{"type": "string", "maxLength": 64},
			"time_of_day":   map[string]any{"type": "string", "maxLength": 32},
			"lighting_key":  map[string]any{"type": "string", "maxLength": 120},
			"color_palette": map[string]any{"type": "string", "maxLength": 100},
			"music_motif":   map[string]any{"type": "string", "maxLength": 100},
			"visual_prompt": map[string]any{"type": "string", "maxLength": 320},
			"action_beats": map[string]any{
				"type":     "array",
				"minItems": 1,
				"maxItems": 3,
				"items":    map[string]any{"type": "string", "maxLength": 120},
			},
			"camera": map[string]any{"type": "string", "maxLength": 120},
			"character_ids": map[string]any{
				"type":     "array",
				"maxItems": 4,
				"items":    map[string]any{"type": "string", "maxLength": 32},
			},
			"background_character_ids": map[string]any{
				"type":     "array",
				"maxItems": 4,
				"items":    map[string]any{"type": "string", "maxLength": 32},
			},
			"speaker_id":      map[string]any{"type": "string", "maxLength": 32},
			"dialog_text":     map[string]any{"type": "string", "maxLength": 280},
			"vocal_direction": map[string]any{"type": "string", "maxLength": 100},
			"soundscape":      map[string]any{"type": "string", "maxLength": 140},
			"entry_state":     map[string]any{"type": "string", "maxLength": 160},
			"exit_state":      map[string]any{"type": "string", "maxLength": 160},
			"transition_in": map[string]any{
				"type": "string",
				"enum": []string{"continuous_latent", "match_cut", "dissolve", "j_cut", "l_cut", "cut"},
			},
		},
	}
}

// ParseChunkPlanResponse parses either a Go-scaffolded slot-fill JSON payload
// ({"new_characters":[...],"new_locations":[...],"beats":{"beat_1":...}}) OR
// a legacy ScreenPlanResult JSON payload ({"characters":[...],"chapters":[...]})
// into a normalized ScreenPlanResult with deterministic multi-scene grouping
// whenever a beat moves to a new room/location.
func ParseChunkPlanResponse(rawJSON, chunkTitle string, beatCount int) (ScreenPlanResult, bool, error) {
	clean := extractJSONObject(rawJSON)
	if strings.TrimSpace(clean) == "" {
		return ScreenPlanResult{}, false, fmt.Errorf("empty JSON content")
	}

	// Detect Go-scaffolded slot-fill shape first.
	var probe map[string]json.RawMessage
	if err := json.Unmarshal([]byte(clean), &probe); err != nil {
		return ScreenPlanResult{}, false, err
	}
	if _, hasBeats := probe["beats"]; hasBeats {
		var fill ScaffoldChunkFill
		if err := json.Unmarshal([]byte(clean), &fill); err != nil {
			return ScreenPlanResult{}, false, err
		}
		if len(fill.Beats) == 0 {
			return ScreenPlanResult{}, false, fmt.Errorf("scaffolded response has empty beats map")
		}
		return compileScaffoldChunkFill(fill, chunkTitle, beatCount), true, nil
	}

	// Legacy full-tree JSON shape (preserves compatibility with existing mock servers/tests).
	var legacy ScreenPlanResult
	if err := json.Unmarshal([]byte(clean), &legacy); err != nil {
		return ScreenPlanResult{}, false, err
	}
	return legacy, false, nil
}

// compileScaffoldChunkFill deterministically assembles Chapters -> Scenes -> Shots
// from LLM-filled beat slots, splitting into a new Scene whenever LocationID changes
// and preserving continuous shot chaining inside the same room.
func compileScaffoldChunkFill(fill ScaffoldChunkFill, chunkTitle string, beatCount int) ScreenPlanResult {
	// Identify which IDs in NewLocations are props so a prop ID never splits a room scene.
	propIDs := map[string]bool{}
	for _, l := range fill.NewLocations {
		if strings.EqualFold(l.Kind, "prop") && strings.TrimSpace(l.ID) != "" {
			propIDs[strings.TrimSpace(l.ID)] = true
		}
	}

	var scenes []Scene
	curLoc := ""
	for i := 1; i <= beatCount; i++ {
		key := fmt.Sprintf("beat_%d", i)
		bf, ok := fill.Beats[key]
		if !ok {
			continue
		}
		loc := strings.TrimSpace(bf.LocationID)
		if propIDs[loc] {
			loc = curLoc
		}
		needNewScene := len(scenes) == 0 || (loc != "" && curLoc != "" && loc != curLoc)
		if needNewScene {
			if loc != "" {
				curLoc = loc
			}
			scenes = append(scenes, Scene{
				Title:        nonEmpty(strings.TrimSpace(bf.SceneTitle), chunkTitle),
				LocationID:   loc,
				Mood:         strings.TrimSpace(bf.Mood),
				TimeOfDay:    strings.TrimSpace(bf.TimeOfDay),
				LightingKey:  strings.TrimSpace(bf.LightingKey),
				ColorPalette: strings.TrimSpace(bf.ColorPalette),
				MusicMotif:   strings.TrimSpace(bf.MusicMotif),
			})
		}
		sc := &scenes[len(scenes)-1]
		trIn := strings.TrimSpace(bf.TransitionIn)
		if len(sc.Shots) == 0 {
			if trIn == "" || trIn == "continuous_latent" {
				trIn = "dissolve"
			}
		} else if trIn == "" {
			trIn = "continuous_latent"
		}
		trOut := "continuous_latent"
		sc.Shots = append(sc.Shots, Shot{
			VisualPrompt:           strings.TrimSpace(bf.VisualPrompt),
			ActionBeats:            bf.ActionBeats,
			Camera:                 strings.TrimSpace(bf.Camera),
			CharacterIDs:           bf.CharacterIDs,
			BackgroundCharacterIDs: bf.BackgroundCharacterIDs,
			SpeakerID:              strings.TrimSpace(bf.SpeakerID),
			DialogText:             strings.TrimSpace(bf.DialogText),
			VocalDirection:         strings.TrimSpace(bf.VocalDirection),
			Soundscape:             strings.TrimSpace(bf.Soundscape),
			EntryState:             strings.TrimSpace(bf.EntryState),
			ExitState:              strings.TrimSpace(bf.ExitState),
			TransitionIn:           trIn,
			TransitionOut:          trOut,
		})
	}

	return ScreenPlanResult{
		Characters: fill.NewCharacters,
		Locations:  fill.NewLocations,
		Chapters: []Chapter{{
			Title:   chunkTitle,
			Summary: strings.TrimSpace(fill.Summary),
			Scenes:  scenes,
		}},
	}
}
