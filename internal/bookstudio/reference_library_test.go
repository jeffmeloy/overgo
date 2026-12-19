package bookstudio

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTwoLayerReferenceLibraryAssemblerCacheAndSurgicalInvalidation(t *testing.T) {
	projDir := t.TempDir()
	for _, rel := range []string{
		"assets/hero_default.png",
		"assets/hero_injured.png",
		"assets/cat_sunglasses.png",
		"assets/corridor.png",
		"assets/torch.png",
		"assets/hero_voice.wav",
	} {
		abs := filepath.Join(projDir, rel)
		if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", rel, err)
		}
		if err := os.WriteFile(abs, []byte("v1-"+rel), 0o644); err != nil {
			t.Fatalf("write %s: %v", rel, err)
		}
	}

	p := &Project{
		ID: "proj-c2-test",
		Characters: []CharacterCard{
			{
				ID:                  "char-hero",
				Handle:              "@hero",
				Name:                "Hero",
				VisualPrompt:        "Stylized cartoon adventurer in leather jacket",
				TurnaroundSheetPath: "assets/hero_default.png",
				StateVariants: map[string]CardStateVariant{
					"injured": {
						Name:                "injured",
						VisualPrompt:        "Stylized cartoon adventurer with torn sleeve and bandage",
						TurnaroundSheetPath: "assets/hero_injured.png",
					},
				},
			},
			{
				ID:                  "char-companion",
				Handle:              "@companion",
				Name:                "Companion",
				VisualPrompt:        "Fluffy tortoiseshell cartoon cat",
				TurnaroundSheetPath: "assets/cat_sunglasses.png",
				StateVariants: map[string]CardStateVariant{
					"sunglasses_on": {
						Name:                "sunglasses_on",
						VisualPrompt:        "Fluffy tortoiseshell cartoon cat wearing heart-shaped sunglasses",
						TurnaroundSheetPath: "assets/cat_sunglasses.png",
					},
				},
			},
		},
		Voices: []VoiceCard{
			{
				ID:                 "voice-hero",
				Handle:             "@voice_hero",
				CharacterID:        "char-hero",
				Name:               "Hero Voice",
				VoiceProfile:       "dry 27-year-old American baritone",
				ReferenceAudioPath: "assets/hero_voice.wav",
				MeasuredWPM:        142.0,
			},
		},
		Locations: []AssetCard{
			{
				ID:        "loc-corridor",
				Handle:    "@corridor",
				Kind:      "location",
				Name:      "Glowing Dungeon Corridor",
				ImagePath: "assets/corridor.png",
				Constraints: &LocationConstraints{
					SettingKind:        "interior",
					DefaultDoorState:   "closed",
					ExteriorVisibility: "none",
				},
			},
			{
				ID:        "prop-torch",
				Handle:    "@torch",
				Kind:      "prop",
				Name:      "Rune Torch",
				ImagePath: "assets/torch.png",
				DefaultPropState: &PropPlacementState{
					Placement:               "held_by",
					HolderID:                "char-hero",
					ExclusiveSingleInstance: true,
				},
			},
		},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID:         "ch1-sc1",
				LocationID: "loc-corridor",
				SceneState: &SceneState{
					DoorState: "closed",
					CharacterVariants: map[string]string{
						"char-companion": "sunglasses_on",
					},
				},
				Shots: []Shot{
					{
						ID:           "sh01",
						Mode:         "t2v",
						CharacterIDs: []string{"char-hero", "char-companion"},
						PropIDs:      []string{"prop-torch"},
						AssetRefs:    []string{"@hero:injured", "@companion:sunglasses_on", "@corridor", "@torch"},
					},
					{
						ID:           "sh02",
						Mode:         "continue",
						CharacterIDs: []string{"char-hero", "char-companion"},
						AssetRefs:    []string{"@hero", "@companion:sunglasses_on", "@corridor"},
					},
				},
			}},
		}},
	}

	sc := &p.Chapters[0].Scenes[0]
	asm1, err := AssembleShotReferences(p, sc, &sc.Shots[0], projDir, "", 9)
	if err != nil {
		t.Fatalf("AssembleShotReferences(sh01): %v", err)
	}
	if len(asm1.Slots) != 4 {
		t.Fatalf("expected 4 slots (2 chars + 1 loc + 1 prop), got %d", len(asm1.Slots))
	}
	if asm1.Slots[0].Variant != "injured" || asm1.Slots[0].ImageRelPath != "assets/hero_injured.png" {
		t.Fatalf("expected @hero:injured variant resolved, got %+v", asm1.Slots[0])
	}
	if asm1.Slots[1].Variant != "sunglasses_on" {
		t.Fatalf("expected @companion:sunglasses_on variant resolved, got %+v", asm1.Slots[1])
	}
	if asm1.DoorState != "closed" || len(asm1.ConstraintNotes) < 2 {
		t.Fatalf("expected closed-door + single-prop constraint notes, got door=%q notes=%v", asm1.DoorState, asm1.ConstraintNotes)
	}
	if len(asm1.VoiceBindings) != 1 || asm1.VoiceBindings[0].MeasuredWPM != 142.0 {
		t.Fatalf("expected hero voice card bound, got %+v", asm1.VoiceBindings)
	}

	// Verify Layer 2 derived native conditioning cache hit/miss by (asset_digest + backend_model_digest)
	cache, err := OpenConditioningCache(filepath.Join(t.TempDir(), "cond_cache"))
	if err != nil {
		t.Fatalf("OpenConditioningCache: %v", err)
	}
	propDig := asm1.InputCardDigests["prop-torch"]
	if _, err := cache.Put("prop-torch", propDig, "model-prism-int8-v1", "image_vae", []byte("encoded-latent-bytes")); err != nil {
		t.Fatalf("cache.Put: %v", err)
	}
	entry, raw, ok := cache.Get(propDig, "model-prism-int8-v1", "image_vae")
	if !ok || string(raw) != "encoded-latent-bytes" || entry.CardID != "prop-torch" {
		t.Fatalf("expected conditioning cache hit, got ok=%v raw=%q", ok, string(raw))
	}
	if _, _, ok := cache.Get(propDig, "model-prism-int8-v2", "image_vae"); ok {
		t.Fatalf("expected cache miss on different backend_model_digest")
	}

	// Stamp both shots, then edit ONLY prop-torch -> ONLY sh01 must invalidate (sh02 stays clean)!
	if err := StampShotCardDigests(p, projDir); err != nil {
		t.Fatalf("StampShotCardDigests: %v", err)
	}
	if err := os.WriteFile(filepath.Join(projDir, "assets/torch.png"), []byte("v2-updated-torch-pixels"), 0o644); err != nil {
		t.Fatalf("update torch: %v", err)
	}
	staleIDs := InvalidateShotsForChangedCards(p, projDir)
	if len(staleIDs) != 1 || staleIDs[0] != "sh01" {
		t.Fatalf("expected ONLY sh01 invalidated after editing prop-torch, got %v", staleIDs)
	}
	if !sc.Shots[0].Stale || !strings.Contains(sc.Shots[0].StaleReason, "prop-torch") {
		t.Fatalf("expected sh01 stale reason to cite prop-torch, got stale=%v reason=%q", sc.Shots[0].Stale, sc.Shots[0].StaleReason)
	}
	if sc.Shots[1].Stale {
		t.Fatalf("expected sh02 (which does not reference prop-torch) to stay clean, got stale=true (%q)", sc.Shots[1].StaleReason)
	}
}

func TestSchemaContinuityLintsCatchEarnedRegressions(t *testing.T) {
	p := &Project{
		ID: "proj-lint-test",
		Config: ProjectConfig{
			ContinuationOverlapRatio: 0.5, // triggers speaking_continue_unsafe_overlap
		},
		Locations: []AssetCard{
			{
				ID:   "loc-hall",
				Kind: "location",
				Name: "Front Hall",
				Constraints: &LocationConstraints{
					SettingKind:        "interior",
					DefaultDoorState:   "closed",
					ExteriorVisibility: "none",
				},
			},
			{
				ID:   "prop-relic",
				Kind: "prop",
				Name: "Relic",
				DefaultPropState: &PropPlacementState{
					Placement: "held_by",
					HolderID:  "char-1",
				},
			},
		},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID:         "sc1",
				LocationID: "loc-hall",
				World: &SceneWorld{
					PeriodRules: "Authentic dark hallway and misty cobblestone street beyond.",
				},
				Shots: []Shot{
					{
						ID:           "sh01",
						Mode:         "t2v",
						PropIDs:      []string{"prop-relic"},
						VisualPrompt: "Hero holds the relic. <Subject 3> rests clearly in frame.",
					},
					{
						ID:         "sh02",
						Mode:       "continue",
						DialogText: "Wait for me!",
					},
				},
			}},
		}},
	}

	issues := LintSchemaContinuityRules(p)
	codes := map[string]bool{}
	for _, iss := range issues {
		codes[iss.Code] = true
	}
	for _, want := range []string{"exterior_leak_on_closed_interior", "held_prop_resting_conflict", "speaking_continue_unsafe_overlap"} {
		if !codes[want] {
			t.Fatalf("expected lint code %q in %+v", want, issues)
		}
	}
}

func TestGraduatedC4LintsWornPropRedundancyAndSilentVoiceLeak(t *testing.T) {
	p := &Project{
		ID: "proj-c4-graduated-lints",
		Characters: []CharacterCard{{
			ID:           "char-crawler",
			Handle:       "@crawler",
			Name:         "Crawler",
			VisualPrompt: "Adventurer wearing bright neon boots and heavy armor jacket",
		}},
		Locations: []AssetCard{{
			ID:   "prop-boots",
			Kind: "prop",
			Name: "Neon Boots",
			DefaultPropState: &PropPlacementState{
				Placement: "worn_by",
				HolderID:  "char-crawler",
			},
		}},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID: "sc1",
				Shots: []Shot{{
					ID:           "sh-silent",
					Mode:         "continue",
					CharacterIDs: []string{"char-crawler"},
					PropIDs:      []string{"prop-boots"},
					Soundscape:   "Howling dungeon wind, booming electronic AI voice echoing overhead.",
				}},
			}},
		}},
	}
	issues := LintSchemaContinuityRules(p)
	codes := map[string]bool{}
	for _, iss := range issues {
		codes[iss.Code] = true
	}
	for _, want := range []string{"worn_prop_card_redundancy", "silent_shot_voice_leak"} {
		if !codes[want] {
			t.Fatalf("expected graduated C4 lint %q in %+v", want, issues)
		}
	}

	// Verify offscreen_voice_bound_to_onscreen_subject catches disembodied AI/narrator voice bound to on-screen actor
	p2 := &Project{
		ID: "proj-offscreen-lint",
		Characters: []CharacterCard{{
			ID: "char-hero", Handle: "@hero", Name: "Hero",
		}},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID: "sc1",
				Shots: []Shot{{
					ID:           "sh-ai",
					Mode:         "t2v",
					CharacterIDs: []string{"char-hero"},
					PerformanceBeats: []PerformanceBeat{{
						ActorID:   "char-hero",
						Dialog:    "System announcement.",
						VocalTone: "booming synthetic robotic announcer echoing overhead",
					}},
				}},
			}},
		}},
	}
	issues2 := LintSchemaContinuityRules(p2)
	foundOff := false
	for _, iss := range issues2 {
		if iss.Code == "offscreen_voice_bound_to_onscreen_subject" {
			foundOff = true
		}
	}
	if !foundOff {
		t.Fatalf("expected offscreen_voice_bound_to_onscreen_subject lint, got %+v", issues2)
	}
}
