package bookstudio

import (
	"fmt"
	"slices"
	"strings"
)

// LoRACatalogEntry describes one curated MiniMax H3 LoRA adapter from minimax-h3-studio.
type LoRACatalogEntry struct {
	ID              string   `json:"id"`
	Label           string   `json:"label"`
	File            string   `json:"file"`
	Category        string   `json:"category"` // "speed", "motion", "style", "identity", "continuity"
	Graphs          []string `json:"graphs"`   // "fl2va", "ref2va"
	DefaultStrength float64  `json:"default_strength"`
	Trigger         string   `json:"trigger,omitempty"`
	TriggerPosition string   `json:"trigger_position,omitempty"` // "start" or "end"
	URL             string   `json:"url,omitempty"`
	SHA256          string   `json:"sha256,omitempty"`
	SizeHint        string   `json:"size_hint"`
	Notes           string   `json:"notes"`
}

// BuiltinH3LoRACatalog returns the curated MiniMax H3 LoRA set for book-to-video workflows.
func BuiltinH3LoRACatalog() []LoRACatalogEntry {
	return []LoRACatalogEntry{
		{
			ID:              "pika-h3-flex",
			Label:           "Pika H3 Flex (6-step LCM speed)",
			File:            "pika_h3_flex_lcm_lora.safetensors",
			Category:        "speed",
			Graphs:          []string{"fl2va", "ref2va"},
			DefaultStrength: 1.0,
			SizeHint:        "~295 MB",
			Notes:           "Reduces sampling to 6 LCM steps (~4-5x faster on L4 24 GB).",
		},
		{
			ID:              "natural-face-speech",
			Label:           "Natural Face & Speech v2",
			File:            "nafasp_h3_lora_v2_500.safetensors",
			Category:        "motion",
			Graphs:          []string{"fl2va"},
			DefaultStrength: 0.7,
			URL:             "https://huggingface.co/vpakarinen/natural-face-speech-h3-lora/resolve/main/natural_face_speech_h3_lora_v2_500.safetensors",
			SHA256:          "40b1af6134ddf8597e6b9bfed1b97fc782bac6917e498f954effd34681ab881b",
			SizeHint:        "295.8 MB",
			Notes:           "Improves facial expression and lip-sync naturalness for dialog shots.",
		},
		{
			ID:              "h3-anti-burn",
			Label:           "Anti-Burn (long-video continuity)",
			File:            "h3_antiburn_universal_v1.safetensors",
			Category:        "continuity",
			Graphs:          []string{"fl2va", "ref2va"},
			DefaultStrength: 0.5,
			SizeHint:        "295.8 MB",
			Notes:           "Suppresses saturation/contrast drift across multi-segment continuations.",
		},
		{
			ID:              "camera-motion",
			Label:           "Camera Motion",
			File:            "camera_motion_h3_lora_v1_3000_pruned.safetensors",
			Category:        "motion",
			Graphs:          []string{"fl2va", "ref2va"},
			DefaultStrength: 0.8,
			Trigger:         "camera motion",
			TriggerPosition: "start",
			URL:             "https://huggingface.co/Jojocodex/minimax-h3-Camera-Motion-lora/resolve/main/camera_motion_h3_lora_v1_3000_pruned.safetensors",
			SHA256:          "9d7d98d7377f56efed3aa7d507f767936112d208906f49908ec9a8ae912be88b",
			SizeHint:        "147.9 MB",
			Notes:           "Strengthens explicit dolly, pan, orbit and tracking camera instructions.",
		},
		{
			ID:              "cinematic-official-v1",
			Label:           "Cinematic Official v1.0",
			File:            "cinematic_official_v1.safetensors",
			Category:        "style",
			Graphs:          []string{"fl2va", "ref2va"},
			DefaultStrength: 0.65,
			SizeHint:        "296 MB",
			Notes:           "Cinematic lighting, framing and lens depth for narrative chapters.",
		},
		{
			ID:              "face-swap",
			Label:           "FaceSwap REF2VA",
			File:            "faceswap_ref2va.safetensors",
			Category:        "identity",
			Graphs:          []string{"ref2va"},
			DefaultStrength: 0.8,
			SizeHint:        "10.4 MB",
			Notes:           "Tightly locks character facial likeness from a character card reference.",
		},
		{
			ID:              "character-swap-v15",
			Label:           "Character Swap V1.5",
			File:            "character_swap_v15_ref2va.safetensors",
			Category:        "identity",
			Graphs:          []string{"ref2va"},
			DefaultStrength: 0.75,
			SizeHint:        "147.9 MB",
			Notes:           "Full-body character consistency from multi-view character sheets.",
		},
		{
			ID:              "detail-slider",
			Label:           "Detail Slider",
			File:            "detail_slider_fl2va.safetensors",
			Category:        "style",
			Graphs:          []string{"fl2va"},
			DefaultStrength: 0.5,
			SizeHint:        "5.4 MB",
			Notes:           "Fine surface texture boost (keep low on 8-12 GB tiled runs).",
		},
		{
			ID:              "focus-slider",
			Label:           "Focus Slider",
			File:            "focus_slider_fl2va.safetensors",
			Category:        "style",
			Graphs:          []string{"fl2va"},
			DefaultStrength: 0.4,
			SizeHint:        "0.6 MB",
			Notes:           "Depth-of-field and subject sharpness control.",
		},
	}
}

// FindLoRA looks up one catalog entry by ID.
func FindLoRA(id string) (LoRACatalogEntry, bool) {
	for _, entry := range BuiltinH3LoRACatalog() {
		if entry.ID == id {
			return entry, true
		}
	}
	return LoRACatalogEntry{}, false
}

// ValidateAndDecoratePrompt checks LoRA graph compatibility (max 3 active) and
// injects any required trigger words into the shot prompt.
func ValidateAndDecoratePrompt(engine VideoEngine, basePrompt string, selections []LoRASelection) (string, []LoRASelection, error) {
	if len(selections) > 3 {
		return "", nil, fmt.Errorf("at most 3 concurrent LoRAs are supported, got %d", len(selections))
	}
	graph := ""
	switch engine {
	case EngineMiniMaxH3FL2VA:
		graph = "fl2va"
	case EngineMiniMaxH3Ref2VA:
		graph = "ref2va"
	default:
		// Non-H3 engines (e.g. Wan) ignore H3-specific LoRA graph checks cleanly.
		return strings.TrimSpace(basePrompt), selections, nil
	}

	var prefixes, suffixes []string
	valid := make([]LoRASelection, 0, len(selections))
	for _, sel := range selections {
		entry, ok := FindLoRA(sel.ID)
		if !ok {
			return "", nil, fmt.Errorf("unknown LoRA %q", sel.ID)
		}
		if !slices.Contains(entry.Graphs, graph) {
			// Skip incompatible graph LoRA with a clean warning-free filter if engine switched,
			// or fail explicitly? Better to filter only when caller asks; here validate explicitly.
			return "", nil, fmt.Errorf("LoRA %q supports %v, not %s", entry.ID, entry.Graphs, graph)
		}
		strength := sel.Strength
		if strength <= 0 {
			strength = entry.DefaultStrength
		}
		valid = append(valid, LoRASelection{ID: entry.ID, Strength: strength})
		if entry.Trigger != "" && !strings.Contains(strings.ToLower(basePrompt), strings.ToLower(entry.Trigger)) {
			if entry.TriggerPosition == "start" {
				prefixes = append(prefixes, entry.Trigger)
			} else {
				suffixes = append(suffixes, entry.Trigger)
			}
		}
	}

	out := strings.TrimSpace(basePrompt)
	if len(prefixes) > 0 {
		out = strings.Join(prefixes, ", ") + ", " + out
	}
	if len(suffixes) > 0 {
		out = out + ", " + strings.Join(suffixes, ", ")
	}
	return out, valid, nil
}
