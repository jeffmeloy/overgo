package bookstudio

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
)

// StoryBibleFill is the Pass 1 code-scaffolded output extracting timeless
// character identities (zero temporary props/furniture), single-room locations
// (zero split-screen multi-room combos), and standalone hero props.
type StoryBibleFill struct {
	Characters []CharacterCard `json:"characters"`
	Locations  []AssetCard     `json:"locations"`
	Props      []AssetCard     `json:"props"`
}

// BuildStoryBibleSchema generates a strict GBNF json_schema for Pass 1 story bible
// extraction before any shot adaptation begins.
func BuildStoryBibleSchema() map[string]any {
	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   "bookstudio_story_bible_pass1",
			"strict": true,
			"schema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"characters", "locations", "props"},
				"properties": map[string]any{
					"characters": map[string]any{
						"type":     "array",
						"minItems": 1,
						"maxItems": 8,
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"id", "name", "description", "visual_prompt", "voice_profile"},
							"properties": map[string]any{
								"id":            map[string]any{"type": "string", "maxLength": 32},
								"name":          map[string]any{"type": "string", "maxLength": 64},
								"description":   map[string]any{"type": "string", "maxLength": 160},
								"visual_prompt": map[string]any{"type": "string", "maxLength": 220},
								"voice_profile": map[string]any{"type": "string", "maxLength": 80},
							},
						},
					},
					"locations": map[string]any{
						"type":     "array",
						"minItems": 1,
						"maxItems": 8,
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"id", "name", "visual_prompt"},
							"properties": map[string]any{
								"id":            map[string]any{"type": "string", "maxLength": 32},
								"name":          map[string]any{"type": "string", "maxLength": 64},
								"visual_prompt": map[string]any{"type": "string", "maxLength": 240},
							},
						},
					},
					"props": map[string]any{
						"type":     "array",
						"maxItems": 6,
						"items": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"id", "name", "visual_prompt"},
							"properties": map[string]any{
								"id":            map[string]any{"type": "string", "maxLength": 32},
								"name":          map[string]any{"type": "string", "maxLength": 64},
								"visual_prompt": map[string]any{"type": "string", "maxLength": 220},
							},
						},
					},
				},
			},
		},
	}
}

// ScaffoldBeatFill holds the creative values filled in by the LLM for one
// Go-scaffolded story beat key ("beat_1".."beat_N"). Structural fields (shot ID,
// scene boundaries, mode/parent_shot_id, continuous_latent transitions, seed,
// and timing bounds) are generated deterministically in Go code.
type ScaffoldBeatFill struct {
	LocationID             string         `json:"location_id"`
	SceneTitle             string         `json:"scene_title"`
	Mood                   string         `json:"mood"`
	TimeOfDay              string         `json:"time_of_day"`
	LightingKey            string         `json:"lighting_key"`
	ColorPalette           string         `json:"color_palette"`
	MusicMotif             string         `json:"music_motif"`
	VisualPrompt           string            `json:"visual_prompt"`
	ActorPositions         []ActorPosition   `json:"actor_positions"`
	PerformanceBeats       []PerformanceBeat `json:"performance_beats"`
	ActionBeats            []string          `json:"action_beats"`
	Camera                 string            `json:"camera"`
	CharacterIDs           []string          `json:"character_ids"`
	BackgroundCharacterIDs []string          `json:"background_character_ids"`
	ExitingCharacterIDs    []string          `json:"exiting_character_ids"`
	PropIDs                []string          `json:"prop_ids"`
	DialogueTurns          []DialogueTurn    `json:"dialogue_turns,omitempty"`
	// Legacy single-turn fields accepted for backward compatibility if a fallback proxy returns them.
	SpeakerID      string `json:"speaker_id,omitempty"`
	DialogText     string `json:"dialog_text,omitempty"`
	VocalDirection string `json:"vocal_direction,omitempty"`
	Soundscape     string `json:"soundscape"`
	EntryState     string `json:"entry_state"`
	ExitState      string `json:"exit_state"`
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
// deterministically in Go code. Multi-speaker exchanges use structured
// dialogue_turns (never mashed into one speaker or truncated mid-word), and
// Go owns transition_in so continuous_latent overlap is never disabled.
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
						"description":   map[string]any{"type": "string", "maxLength": 160},
						"visual_prompt": map[string]any{"type": "string", "maxLength": 220},
						"voice_profile": map[string]any{"type": "string", "maxLength": 80},
					},
				},
			},
			"new_locations": map[string]any{
				"type":     "array",
				"maxItems": 5,
				"items": map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"id", "kind", "name", "visual_prompt"},
					"properties": map[string]any{
						"id":            map[string]any{"type": "string", "maxLength": 32},
						"kind":          map[string]any{"type": "string", "enum": []string{"location", "prop"}},
						"name":          map[string]any{"type": "string", "maxLength": 64},
						"visual_prompt": map[string]any{"type": "string", "maxLength": 240},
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

// BuildSingleShotPolishSchema generates a strict GBNF json_schema for Pass 4
// targeted shot polish (fixing rushed pacing, truncated dialogue, or speaker errors).
func BuildSingleShotPolishSchema() map[string]any {
	return map[string]any{
		"type": "json_schema",
		"json_schema": map[string]any{
			"name":   "bookstudio_shot_polish",
			"strict": true,
			"schema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"visual_prompt", "actor_positions", "performance_beats", "action_beats", "character_ids", "background_character_ids", "exiting_character_ids", "prop_ids", "dialogue_turns", "entry_state", "exit_state"},
				"properties": map[string]any{
					"visual_prompt":     map[string]any{"type": "string", "maxLength": 520},
					"actor_positions":   actorPositionsJSONSchema(),
					"performance_beats": performanceBeatsJSONSchema(),
					"action_beats": map[string]any{
						"type":     "array",
						"minItems": 1,
						"maxItems": 3,
						"items":    map[string]any{"type": "string", "maxLength": 140},
					},
					"character_ids": map[string]any{
						"type":     "array",
						"minItems": 1,
						"maxItems": 4,
						"items":    map[string]any{"type": "string", "maxLength": 32},
					},
					"background_character_ids": map[string]any{
						"type":     "array",
						"maxItems": 4,
						"items":    map[string]any{"type": "string", "maxLength": 32},
					},
					"exiting_character_ids": map[string]any{
						"type":     "array",
						"maxItems": 4,
						"items":    map[string]any{"type": "string", "maxLength": 32},
					},
					"prop_ids": map[string]any{
						"type":     "array",
						"maxItems": 3,
						"items":    map[string]any{"type": "string", "maxLength": 32},
					},
					"dialogue_turns": dialogueTurnsJSONSchema(),
					"entry_state":    map[string]any{"type": "string", "maxLength": 220},
					"exit_state":     map[string]any{"type": "string", "maxLength": 220},
				},
			},
		},
	}
}

func actorPositionsJSONSchema() map[string]any {
	return map[string]any{
		"type":     "array",
		"minItems": 1,
		"maxItems": 4,
		"items": map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"actor_id", "position", "posture"},
			"properties": map[string]any{
				"actor_id": map[string]any{"type": "string", "maxLength": 32},
				"position": map[string]any{"type": "string", "maxLength": 140},
				"posture":  map[string]any{"type": "string", "maxLength": 120},
			},
		},
	}
}

func performanceBeatsJSONSchema() map[string]any {
	return map[string]any{
		"type":     "array",
		"minItems": 1,
		"maxItems": 5,
		"items": map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"actor_id", "physical_action", "emotion", "dialog", "vocal_tone"},
			"properties": map[string]any{
				"actor_id":        map[string]any{"type": "string", "maxLength": 32},
				"physical_action": map[string]any{"type": "string", "maxLength": 180},
				"emotion":         map[string]any{"type": "string", "maxLength": 100},
				"dialog":          map[string]any{"type": "string", "maxLength": 220},
				"vocal_tone":      map[string]any{"type": "string", "maxLength": 90},
			},
		},
	}
}

func dialogueTurnsJSONSchema() map[string]any {
	return map[string]any{
		"type":     "array",
		"maxItems": 3,
		"items": map[string]any{
			"type":                 "object",
			"additionalProperties": false,
			"required":             []string{"speaker_id", "line", "vocal_direction"},
			"properties": map[string]any{
				"speaker_id":      map[string]any{"type": "string", "maxLength": 32},
				"line":            map[string]any{"type": "string", "maxLength": 220},
				"vocal_direction": map[string]any{"type": "string", "maxLength": 90},
			},
		},
	}
}

func beatSlotJSONSchema() map[string]any {
	return map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required": []string{
			"location_id", "scene_title", "mood", "time_of_day", "lighting_key",
			"color_palette", "music_motif", "visual_prompt", "actor_positions", "performance_beats",
			"action_beats", "camera", "character_ids", "background_character_ids", "exiting_character_ids",
			"prop_ids", "dialogue_turns", "soundscape", "entry_state", "exit_state",
		},
		"properties": map[string]any{
			"location_id":       map[string]any{"type": "string", "maxLength": 32},
			"scene_title":       map[string]any{"type": "string", "maxLength": 80},
			"mood":              map[string]any{"type": "string", "maxLength": 64},
			"time_of_day":       map[string]any{"type": "string", "maxLength": 32},
			"lighting_key":      map[string]any{"type": "string", "maxLength": 120},
			"color_palette":     map[string]any{"type": "string", "maxLength": 100},
			"music_motif":       map[string]any{"type": "string", "maxLength": 100},
			"visual_prompt":     map[string]any{"type": "string", "maxLength": 520},
			"actor_positions":   actorPositionsJSONSchema(),
			"performance_beats": performanceBeatsJSONSchema(),
			"action_beats": map[string]any{
				"type":     "array",
				"minItems": 1,
				"maxItems": 3,
				"items":    map[string]any{"type": "string", "maxLength": 140},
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
			"exiting_character_ids": map[string]any{
				"type":     "array",
				"maxItems": 4,
				"items":    map[string]any{"type": "string", "maxLength": 32},
			},
			"prop_ids": map[string]any{
				"type":     "array",
				"maxItems": 3,
				"items":    map[string]any{"type": "string", "maxLength": 32},
			},
			"dialogue_turns": dialogueTurnsJSONSchema(),
			"soundscape":     map[string]any{"type": "string", "maxLength": 140},
			"entry_state":    map[string]any{"type": "string", "maxLength": 220},
			"exit_state":     map[string]any{"type": "string", "maxLength": 220},
		},
	}
}

// SyncShotDialogueFromTurns derives DialogText, SpeakerID, VocalDirection, and (when
// structured PerformanceBeats are present) DialogueTurns and ActionBeats so every downstream
// stage shares one authoritative structured performance timeline.
func SyncShotDialogueFromTurns(sh *Shot) {
	if sh == nil {
		return
	}
	if len(sh.PerformanceBeats) > 0 {
		var turns []DialogueTurn
		var actions []string
		for i := range sh.PerformanceBeats {
			pb := &sh.PerformanceBeats[i]
			pb.ActorID = strings.TrimSpace(pb.ActorID)
			pb.PhysicalAction = strings.TrimSpace(pb.PhysicalAction)
			pb.Emotion = strings.TrimSpace(pb.Emotion)
			pb.Dialog = strings.TrimSpace(pb.Dialog)
			pb.VocalTone = strings.TrimSpace(pb.VocalTone)
			if pb.PhysicalAction != "" {
				actions = append(actions, pb.PhysicalAction)
			}
			if pb.Dialog != "" {
				turns = append(turns, DialogueTurn{
					SpeakerID:      pb.ActorID,
					Line:           pb.Dialog,
					VocalDirection: pb.VocalTone,
				})
			}
		}
		if len(actions) > 0 {
			sh.ActionBeats = actions
		}
		sh.DialogueTurns = turns
		if len(sh.DialogueTurns) == 0 {
			sh.DialogText = ""
			return
		}
	}
	if len(sh.DialogueTurns) == 0 {
		return
	}
	var cleaned []DialogueTurn
	var lines []string
	for _, t := range sh.DialogueTurns {
		line := strings.TrimSpace(t.Line)
		if line == "" {
			continue
		}
		t.SpeakerID = strings.TrimSpace(t.SpeakerID)
		t.Line = line
		t.VocalDirection = strings.TrimSpace(t.VocalDirection)
		cleaned = append(cleaned, t)
		lines = append(lines, line)
	}
	sh.DialogueTurns = cleaned
	if len(cleaned) == 0 {
		sh.DialogText = ""
		return
	}
	sh.DialogText = strings.Join(lines, " ")
	sh.SpeakerID = cleaned[0].SpeakerID
	if cleaned[0].VocalDirection != "" {
		sh.VocalDirection = cleaned[0].VocalDirection
	}
}

// EstimateMultiTurnShotSeconds computes a comfortable, unhurried H3 clip duration
// favoring longer continuous clips (targeting ~1.85 words/sec + physical beat dwell +
// turn pauses + establishing breath), clamped into [9.0, 15.0]s (up to H3's 362f native window).
func EstimateMultiTurnShotSeconds(sh Shot) float64 {
	words := len(strings.Fields(sh.DialogText))
	turns := len(sh.DialogueTurns)
	if turns == 0 && words > 0 {
		turns = 1
	}
	silentBeats := 0
	for _, pb := range sh.PerformanceBeats {
		if strings.TrimSpace(pb.Dialog) == "" && strings.TrimSpace(pb.PhysicalAction) != "" {
			silentBeats++
		}
	}
	if words == 0 {
		if sh.TargetSeconds >= 8.0 && sh.TargetSeconds <= 15.0 {
			return sh.TargetSeconds
		}
		sec := 8.5 + float64(silentBeats)*2.0
		if sec > 13.0 {
			sec = 13.0
		}
		return math.Ceil(sec*2.0) / 2.0
	}
	sec := float64(words)/1.85 + float64(turns)*0.85 + float64(silentBeats)*1.6 + 2.4
	sec = math.Ceil(sec*2.0) / 2.0 // snap to 0.5s
	if sec < 9.0 {
		sec = 9.0
	}
	if sec > 15.0 {
		sec = 15.0
	}
	return sec
}

// DialogueEndsCleanly reports whether spoken dialogue terminates on complete
// sentence punctuation rather than getting chopped off mid-word or mid-clause.
func DialogueEndsCleanly(s string) bool {
	s = strings.TrimSpace(s)
	if s == "" {
		return true
	}
	s = strings.TrimRight(s, "\"'”’)] ")
	if s == "" {
		return false
	}
	r := []rune(s)
	last := r[len(r)-1]
	switch last {
	case '.', '?', '!', '—', '…', ';':
		return true
	default:
		return false
	}
}

// HasProseNarrationTag detects leaked book-prose speech attributions inside spoken dialogue
// (e.g. "The bolt, she cried, loudly." or "Two hundred pounds, was the answer.") so the actor
// never speaks narrator stage directions aloud.
func HasProseNarrationTag(s string) string {
	low := strings.ToLower(strings.TrimSpace(s))
	if low == "" {
		return ""
	}
	tags := []string{
		", she cried", ", he cried",
		", she said", ", he said",
		", she whispered", ", he whispered",
		", she shouted", ", he shouted",
		", she asked", ", he asked",
		", she replied", ", he replied",
		", she answered", ", he answered",
		", she screamed", ", he screamed",
		", she gasped", ", he gasped",
		", she muttered", ", he muttered",
		", was the answer", ", he repeated", ", she repeated",
	}
	for _, tag := range tags {
		if strings.Contains(low, tag) {
			return strings.TrimPrefix(tag, ", ")
		}
	}
	return ""
}

// ParseChunkPlanResponse parses either a Go-scaffolded slot-fill JSON payload
// ({"new_characters":[...],"new_locations":[...],"beats":{"beat_1":...}}) OR
// a legacy ScreenPlanResult JSON payload ({"characters":[...],"chapters":[...]})
// into a normalized ScreenPlanResult with deterministic multi-scene grouping
// and Go-owned continuous_latent transitions inside every room.
func ParseChunkPlanResponse(rawJSON, chunkTitle string, beatCount int) (ScreenPlanResult, bool, error) {
	clean := extractJSONObject(rawJSON)
	if strings.TrimSpace(clean) == "" {
		return ScreenPlanResult{}, false, fmt.Errorf("empty JSON content")
	}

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

	var legacy ScreenPlanResult
	if err := json.Unmarshal([]byte(clean), &legacy); err != nil {
		return ScreenPlanResult{}, false, err
	}
	return legacy, false, nil
}

// compileScaffoldChunkFill deterministically assembles Chapters -> Scenes -> Shots
// from LLM-filled beat slots, splitting into a new Scene whenever LocationID changes
// and ALWAYS locking consecutive same-room shots to transition_in="continuous_latent".
func compileScaffoldChunkFill(fill ScaffoldChunkFill, chunkTitle string, beatCount int) ScreenPlanResult {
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
		// Go code owns structural transitions: first shot of a scene opens via dissolve;
		// every continuation shot in the same room ALWAYS uses continuous_latent so
		// H3 video+audio tail overlap is never accidentally disabled.
		trIn := "continuous_latent"
		if len(sc.Shots) == 0 {
			trIn = "dissolve"
		}
		sh := Shot{
			VisualPrompt:           strings.TrimSpace(bf.VisualPrompt),
			ActorPositions:         bf.ActorPositions,
			PerformanceBeats:       bf.PerformanceBeats,
			ActionBeats:            bf.ActionBeats,
			Camera:                 strings.TrimSpace(bf.Camera),
			CharacterIDs:           bf.CharacterIDs,
			BackgroundCharacterIDs: bf.BackgroundCharacterIDs,
			ExitingCharacterIDs:    bf.ExitingCharacterIDs,
			PropIDs:                bf.PropIDs,
			DialogueTurns:          bf.DialogueTurns,
			SpeakerID:              strings.TrimSpace(bf.SpeakerID),
			DialogText:             strings.TrimSpace(bf.DialogText),
			VocalDirection:         strings.TrimSpace(bf.VocalDirection),
			Soundscape:             strings.TrimSpace(bf.Soundscape),
			EntryState:             strings.TrimSpace(bf.EntryState),
			ExitState:              strings.TrimSpace(bf.ExitState),
			TransitionIn:           trIn,
			TransitionOut:          "continuous_latent",
		}
		SyncShotDialogueFromTurns(&sh)
		sh.TargetSeconds = EstimateMultiTurnShotSeconds(sh)
		sc.Shots = append(sc.Shots, sh)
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

// FormatScreenplayReviewMarkdown renders a clean, human-readable screenplay &
// timing review sheet so the user can inspect every character card, single-room
// plate geometry, locked scene <Subject 1..N> slots, cut/continue seam budget,
// multi-turn speaker lines, word rate, and transitions before spending GPU time.
func FormatScreenplayReviewMarkdown(p *Project, rep ContinuityReport) string {
	if p == nil {
		return ""
	}
	charName := map[string]string{}
	for _, c := range p.Characters {
		charName[c.ID] = c.Name
	}
	locByID := map[string]AssetCard{}
	locName := map[string]string{}
	for _, l := range p.Locations {
		locByID[l.ID] = l
		locName[l.ID] = l.Name
	}

	rootCount, continueCount, maxChain := 0, 0, 0
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			chain := 0
			for hi, sh := range sc.Shots {
				if hi > 0 && sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") {
					continueCount++
					chain++
					if chain > maxChain {
						maxChain = chain
					}
				} else {
					rootCount++
					chain = 0
				}
			}
		}
	}
	avgClipSec := 0.0
	if rep.TotalShots > 0 {
		avgClipSec = rep.TotalDuration / float64(rep.TotalShots)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "# Screenplay & Staging Review — %s\n\n", p.Title)
	fmt.Fprintf(&b, "- **Project:** `%s` | **Shots:** %d (`%d` fresh `t2v` roots, `%d` `continue` seams, max chain depth `%d`) | **Avg Clip:** %.1fs | **Total Runtime:** %.1fs | **Avg WPM:** %.1f\n",
		p.ID, rep.TotalShots, rootCount, continueCount, maxChain, avgClipSec, rep.TotalDuration, rep.AverageWPM)
	fmt.Fprintf(&b, "- **Continuity Gate:** pass=`%v` | **Errors:** %d | **Warnings:** %d\n\n",
		rep.Pass, rep.ErrorCount, rep.WarningCount)

	b.WriteString("## Cast Bible (Standalone Portrait + Full-Body Cards)\n")
	for _, c := range p.Characters {
		fmt.Fprintf(&b, "- **`%s` %s** — %s *(voice: %s)*\n", c.ID, c.Name, c.VisualPrompt, c.VoiceProfile)
	}
	b.WriteString("\n## Locations & Standalone Props (Ground Truth Room Geometry)\n")
	for _, l := range p.Locations {
		fmt.Fprintf(&b, "- **`%s` [%s] %s** — %s\n", l.ID, l.Kind, l.Name, l.VisualPrompt)
	}

	for _, ch := range p.Chapters {
		fmt.Fprintf(&b, "\n---\n## Act / Chapter: %s\n", ch.Title)
		for si := range ch.Scenes {
			sc := ch.Scenes[si]
			fmt.Fprintf(&b, "\n### Scene `%s` — %s (`%s`: %s | %s | %s)\n",
				sc.ID, sc.Title, sc.LocationID, nonEmpty(locName[sc.LocationID], sc.LocationID), sc.TimeOfDay, sc.LightingKey)

			// Room plate geometry anchor + scene-locked canonical <Subject 1..N> order
			// (scoped strictly to characters actually present in this scene).
			if loc, ok := locByID[sc.LocationID]; ok && strings.TrimSpace(loc.VisualPrompt) != "" {
				fmt.Fprintf(&b, "- **Room Plate Geometry (`%s`):** %s\n", loc.ID, loc.VisualPrompt)
			}
			inScene := map[string]bool{}
			for _, sh := range sc.Shots {
				for _, cid := range shotAllCharacterIDs(sh) {
					inScene[cid] = true
				}
			}
			var slotTags []string
			slotNum := 0
			for _, cid := range sceneCanonicalCastOrder(p, &sc) {
				if !inScene[cid] {
					continue
				}
				slotNum++
				slotTags = append(slotTags, fmt.Sprintf("`<Subject %d>` %s (`%s`)", slotNum, nonEmpty(charName[cid], cid), cid))
			}
			if len(slotTags) > 0 {
				fmt.Fprintf(&b, "- **Locked Scene Cast Order:** %s\n", strings.Join(slotTags, " | "))
			}

			if sc.SceneState != nil {
				var stParts []string
				if sc.SceneState.LightingState != "" {
					stParts = append(stParts, "lighting=`"+sc.SceneState.LightingState+"`")
				}
				if sc.SceneState.WeatherState != "" {
					stParts = append(stParts, "weather=`"+sc.SceneState.WeatherState+"`")
				}
				if len(sc.SceneState.PropOwners) > 0 {
					var po []string
					for k, v := range sc.SceneState.PropOwners {
						po = append(po, fmt.Sprintf("%s→%s", k, nonEmpty(charName[v], v)))
					}
					stParts = append(stParts, "props=("+strings.Join(po, ", ")+")")
				}
				if len(stParts) > 0 {
					fmt.Fprintf(&b, "- **Scene State:** %s\n", strings.Join(stParts, " | "))
				}
			}
			if sc.World != nil {
				if sc.World.Architecture != "" {
					fmt.Fprintf(&b, "- **World Architecture:** %s\n", sc.World.Architecture)
				}
				if sc.World.LightingPhysics != "" {
					fmt.Fprintf(&b, "- **Lighting Physics:** %s\n", sc.World.LightingPhysics)
				}
				if sc.World.AmbientSoundscape != "" {
					fmt.Fprintf(&b, "- **Ambient Soundscape:** %s\n", sc.World.AmbientSoundscape)
				}
			}
			chainDepth := 0
			for hi, sh := range sc.Shots {
				if hi > 0 && sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") {
					chainDepth++
				} else {
					chainDepth = 0
				}
				words := len(strings.Fields(sh.DialogText))
				wps := 0.0
				if sh.TargetSeconds > 0 {
					wps = float64(words) / sh.TargetSeconds
				}
				var castNames []string
				for _, cid := range sh.CharacterIDs {
					castNames = append(castNames, nonEmpty(charName[cid], cid))
				}
				var bgNames []string
				for _, cid := range sh.BackgroundCharacterIDs {
					bgNames = append(bgNames, nonEmpty(charName[cid], cid))
				}
				var exitNames []string
				for _, cid := range sh.ExitingCharacterIDs {
					exitNames = append(exitNames, nonEmpty(charName[cid], cid))
				}
				var propNames []string
				for _, pid := range sh.PropIDs {
					propNames = append(propNames, nonEmpty(locName[pid], pid))
				}
				modeBadge := fmt.Sprintf("`%s` (`%s`)", sh.Mode, sh.TransitionIn)
				if chainDepth > 0 {
					modeBadge = fmt.Sprintf("`continue` hop #%d (`%s`)", chainDepth, nonEmpty(sh.TransitionIn, "continuous_latent"))
				}
				fmt.Fprintf(&b, "\n#### `%s` — %.1fs | %s | %d words (%.2f wps)\n",
					sh.ID, sh.TargetSeconds, modeBadge, words, wps)

				// Locked <Subject 1..N> bindings for this exact shot.
				shotOrder := sceneCanonicalCharacterIDs(p, &sc, sh)
				var subBindings []string
				for idx, cid := range shotOrder {
					subBindings = append(subBindings, fmt.Sprintf("`<Subject %d>` %s", idx+1, nonEmpty(charName[cid], cid)))
				}
				if loc, ok := locByID[sc.LocationID]; ok {
					subBindings = append(subBindings, fmt.Sprintf("`<Subject %d>` %s", len(shotOrder)+1, loc.Name))
				}
				if len(subBindings) > 0 {
					fmt.Fprintf(&b, "- **Subject Slots:** %s\n", strings.Join(subBindings, " | "))
				}

				fmt.Fprintf(&b, "- **On-screen:** %s", strings.Join(castNames, ", "))
				if len(bgNames) > 0 {
					fmt.Fprintf(&b, " | **Background:** %s", strings.Join(bgNames, ", "))
				}
				if len(exitNames) > 0 {
					fmt.Fprintf(&b, " | **Exiting:** %s", strings.Join(exitNames, ", "))
				}
				if len(propNames) > 0 {
					fmt.Fprintf(&b, " | **Props:** %s", strings.Join(propNames, ", "))
				}
				if len(sh.AssetRefs) > 0 {
					fmt.Fprintf(&b, " | **Assets:** `%s`", strings.Join(sh.AssetRefs, "`, `"))
				}
				b.WriteString("\n")
				if strings.TrimSpace(sh.Camera) != "" {
					fmt.Fprintf(&b, "- **Camera:** %s\n", sh.Camera)
				}
				if strings.TrimSpace(sh.Soundscape) != "" {
					fmt.Fprintf(&b, "- **Soundscape:** %s\n", sh.Soundscape)
				}
				if strings.TrimSpace(sh.EntryState) != "" || strings.TrimSpace(sh.ExitState) != "" {
					fmt.Fprintf(&b, "- **Continuity:** *Entry:* %s → *Exit:* %s\n",
						nonEmpty(strings.TrimSpace(sh.EntryState), "(opening)"),
						nonEmpty(strings.TrimSpace(sh.ExitState), "(hold)"))
				}
				fmt.Fprintf(&b, "- **Visual:** %s\n", sh.VisualPrompt)
				if len(sh.ActorPositions) > 0 {
					b.WriteString("- **Room Positions:**\n")
					for _, ap := range sh.ActorPositions {
						fmt.Fprintf(&b, "  - **%s:** %s (%s)\n", nonEmpty(charName[ap.ActorID], ap.ActorID), ap.Position, ap.Posture)
					}
				}
				if len(sh.PerformanceBeats) > 0 {
					b.WriteString("- **Performance Beats (Chronological):**\n")
					for bi, pb := range sh.PerformanceBeats {
						who := nonEmpty(charName[pb.ActorID], pb.ActorID)
						if strings.TrimSpace(pb.Dialog) != "" {
							fmt.Fprintf(&b, "  %d. **%s** — *Action:* %s | *Emotion:* %s | *Says (%s):* \"%s\"\n",
								bi+1, who, pb.PhysicalAction, pb.Emotion, pb.VocalTone, pb.Dialog)
						} else {
							fmt.Fprintf(&b, "  %d. **%s** — *Action:* %s | *Emotion:* %s *(silent beat)*\n",
								bi+1, who, pb.PhysicalAction, pb.Emotion)
						}
					}
				} else if len(sh.DialogueTurns) > 0 {
					for _, t := range sh.DialogueTurns {
						fmt.Fprintf(&b, "  - **%s** *(%s)*: \"%s\"\n", nonEmpty(charName[t.SpeakerID], t.SpeakerID), t.VocalDirection, t.Line)
					}
				} else if strings.TrimSpace(sh.DialogText) != "" {
					fmt.Fprintf(&b, "  - **%s**: \"%s\"\n", nonEmpty(charName[sh.SpeakerID], sh.SpeakerID), sh.DialogText)
				} else {
					b.WriteString("  - *(Silent visual beat — ambient soundscape only)*\n")
				}
			}
		}
	}

	if len(rep.Issues) > 0 {
		b.WriteString("\n---\n## Gate Findings\n")
		for _, iss := range rep.Issues {
			fmt.Fprintf(&b, "- **[%s] `%s` (`%s`):** %s\n", strings.ToUpper(iss.Severity), iss.Code, iss.ShotID, iss.Detail)
		}
	}
	return b.String()
}
