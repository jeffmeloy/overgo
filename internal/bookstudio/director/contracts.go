// Package director implements a clean-room two-pass scene directing, reference-binding,
// dialogue-authority, and deterministic prompt validation/repair layer for MiniMax H3
// (Ref2VA / FL2VA) driven by a controlling multimodal LLM (e.g. Qwen4-35B-A3B Q8_0).
package director

import (
	"fmt"
	"strings"
)

// ReferenceRole classifies the semantic purpose of one visual reference slot (<Picture N>).
type ReferenceRole string

const (
	RoleCharacter         ReferenceRole = "character"
	RoleEnvironment       ReferenceRole = "environment"
	RoleObject            ReferenceRole = "object"
	RoleStoryboard        ReferenceRole = "storyboard"
	RoleEndKeyframe       ReferenceRole = "end_keyframe"
	RoleTargetPerspective ReferenceRole = "target_perspective"
	RoleStyle             ReferenceRole = "style"
)

// ReferenceBinding binds one visual input image (<Picture N>) to an optional canonical
// MiniMax H3 subject slot (<Subject M>) with an explicit role and shot requirement.
type ReferenceBinding struct {
	Picture        int           `json:"picture"`                   // 1-based <Picture N>
	Subject        int           `json:"subject,omitempty"`         // 1-based <Subject M> (0 for direct frame refs)
	Audio          int           `json:"audio,omitempty"`           // 1-based <Audio K> standalone voice actor segment (only for speaking characters in this shot)
	Role           ReferenceRole `json:"role"`                      // character, environment, storyboard, end_keyframe, etc.
	Label          string        `json:"label"`                     // human name, e.g. "Mr. White"
	IdentityPrompt string        `json:"identity_prompt,omitempty"` // immutable appearance/architecture anchor
	ImagePath      string        `json:"image_path,omitempty"`      // local artifact relative path
	AudioPath      string        `json:"audio_path,omitempty"`      // local voice reference WAV relative path
	RequiredInShot bool          `json:"required_in_shot"`
}

// DialogueLine represents one authoritative spoken line with speaker attribution and vocal cue
// for synchronized joint audio-video generation (<d>[S1, vocal_cue] verbatim text</d>).
type DialogueLine struct {
	SpeakerTag     string `json:"speaker_tag"`               // e.g. "S1", "S2"
	SubjectIndex   int    `json:"subject_index"`             // 1-based <Subject N> who speaks (0 when Offscreen)
	CharacterName  string `json:"character_name"`            // e.g. "Mr. White"
	VocalCue       string `json:"vocal_cue,omitempty"`       // e.g. "tense, gruff, whispered"
	Text           string `json:"text"`                      // verbatim authoritative line
	AudioPath      string `json:"audio_path,omitempty"`      // optional Drama 3 / TTS WAV path
	Offscreen      bool   `json:"offscreen,omitempty"`       // true for disembodied AI/narrator/radio voiceover
	OffscreenLabel string `json:"offscreen_label,omitempty"` // descriptive voice label when Offscreen
}

// StageActorPosition describes one actor's physical position and posture in the room for H3 prompting.
type StageActorPosition struct {
	SubjectIndex  int    `json:"subject_index"`
	CharacterName string `json:"character_name"`
	Position      string `json:"position"`
	Posture       string `json:"posture"`
}

// StagePerformanceBeat describes one chronological observable action + emotion + optional dialog
// for interleaved MiniMax H3 audio-video prompting (zero literary narrator commentary).
type StagePerformanceBeat struct {
	SubjectIndex   int    `json:"subject_index"`
	AudioIndex     int    `json:"audio_index,omitempty"`     // 1-based <Audio K> when speaking
	CharacterName  string `json:"character_name"`
	PhysicalAction string `json:"physical_action"`
	Emotion        string `json:"emotion"`
	Dialog         string `json:"dialog,omitempty"`
	VocalTone      string `json:"vocal_tone,omitempty"`
	Offscreen      bool   `json:"offscreen,omitempty"`       // true for disembodied/off-screen voiceover (AI, narrator, radio)
	OffscreenLabel string `json:"offscreen_label,omitempty"` // e.g. "synthetic robotic announcer voice"
}

// ContinuityContext supplies nonlinear neighboring shot boundaries (extend, prepend, bridge)
// so physical motion, lighting, and gaze remain coherent across cuts.
type ContinuityContext struct {
	Mode             string `json:"mode"` // "new_clip", "extend", "prepend", "bridge"
	PreviousShotNote string `json:"previous_shot_note,omitempty"`
	NextShotNote     string `json:"next_shot_note,omitempty"`
	PinStartFrame    string `json:"pin_start_frame,omitempty"`
	PinEndFrame      string `json:"pin_end_frame,omitempty"`
}

// FlavourSkill selects creative directing emphasis for Pass 2 prompt composition
// and visual/asset rendering style (live-action cinema, stylized cartoon, 2D anime, etc.).
type FlavourSkill struct {
	ID              string `json:"id"`
	Label           string `json:"label"`
	Directives      string `json:"directives"`
	VisualStyleLead string `json:"visual_style_lead,omitempty"`
	AssetStyleLead  string `json:"asset_style_lead,omitempty"`
}

// BuiltinFlavourSkills returns curated directing styles for BookStudio productions.
func BuiltinFlavourSkills() []FlavourSkill {
	return []FlavourSkill{
		{
			ID:              "gothic_suspense",
			Label:           "Gothic Suspense & Period Drama",
			Directives:      "Emphasize chiaroscuro firelight, textured period fabrics, restrained micro-expressions, deliberate camera push-ins, atmospheric weather ambience, and sparse dread-laden strings.",
			VisualStyleLead: "a realistic live-action period cinema style",
			AssetStyleLead:  "Authentic 35mm cinema photography",
		},
		{
			ID:              "cinematic_realism",
			Label:           "Cinematic Realism",
			Directives:      "Prioritize naturalistic lens physics, motivated practical lighting, grounded human posture and eye-line matches, subtle handheld breathing, and crisp diegetic room tone.",
			VisualStyleLead: "a realistic live-action cinema style",
			AssetStyleLead:  "Authentic 35mm cinema photography",
		},
		{
			ID:              "stylized_cartoon",
			Label:           "Stylized Adult Animation & Comic Cel-Shading",
			Directives:      "Render in bold stylized adult-animated 2D/3D cartoon series style with clean dark ink outlines, crisp cel-shaded color blocking, expressive comic facial acting, dynamic silhouettes, vivid atmospheric lighting, and clear readable motion.",
			VisualStyleLead: "a bold stylized adult-animated cartoon series style with crisp dark ink linework, vibrant cel-shaded lighting, and expressive comic animation",
			AssetStyleLead:  "High-budget stylized adult-animated 2D/3D cartoon production art with crisp ink outlines, bold cel-shaded lighting, and expressive character design (zero photorealism)",
		},
		{
			ID:              "2d_anime_adventure",
			Label:           "2D Hand-Drawn Anime Adventure",
			Directives:      "Render in theatrical 2D hand-drawn anime style with clean line art, luminous key/rim cel shading, dramatic perspective framing, expressive eyes and mouth animation, and painted atmospheric backgrounds.",
			VisualStyleLead: "a theatrical 2D hand-drawn anime style with crisp line art, luminous cel shading, and painted backgrounds",
			AssetStyleLead:  "Theatrical 2D hand-drawn anime character & background production art with clean line art and crisp cel shading",
		},
		{
			ID:              "intimate_dialogue",
			Label:           "Intimate Dialogue & Lip-Sync Performance",
			Directives:      "Favor clear medium close-ups with unobstructed mouth and facial visibility, deliberate turn-taking eye contact, synchronized lip articulation on every <d> line, and quiet ambient bed.",
			VisualStyleLead: "a realistic live-action cinema style",
			AssetStyleLead:  "Authentic 35mm cinema photography",
		},
		{
			ID:              "action_choreography",
			Label:           "Action & Spatial Blocking",
			Directives:      "Follow the 3D spatial blocking trajectory strictly, preserve screen-direction continuity across cuts, emphasize weight transfer, dynamic camera tracking, and impactful foley.",
			VisualStyleLead: "a realistic live-action cinema style",
			AssetStyleLead:  "Authentic 35mm cinema photography",
		},
	}
}

// FindFlavourSkill looks up a FlavourSkill by ID, falling back to cinematic_realism.
func FindFlavourSkill(id string) FlavourSkill {
	skills := BuiltinFlavourSkills()
	needle := strings.ToLower(strings.TrimSpace(id))
	for _, s := range skills {
		if s.ID == needle {
			return s
		}
	}
	return skills[1]
}

// SceneAnalysis is the structured output of Pass 1 (Analyst) — separating narrative blocking,
// participating cast, camera movement, lighting, and dialogue authority before prompt composition.
type SceneAnalysis struct {
	ParticipatingSubjects []int          `json:"participating_subjects"`
	BlockingSummary       string         `json:"blocking_summary"`
	CameraPlan            string         `json:"camera_plan"`
	LightingContinuity    string         `json:"lighting_continuity"`
	ActionBeats           []string       `json:"action_beats"`
	FacialPerformance     string         `json:"facial_performance"`
	SoundscapeCue         string         `json:"soundscape_cue"`
	MusicCue              string         `json:"music_cue"`
	AuthoritativeDialogue []DialogueLine `json:"authoritative_dialogue,omitempty"`
}

// PromptSections holds the six canonical MiniMax H3 prompt sections.
type PromptSections struct {
	SubjectDefinitions  string `json:"subject_definitions"`
	Summary             string `json:"summary"`
	RetentionAnalysis   string `json:"retention_analysis"`
	DetailedDescription string `json:"detailed_description"`
	OverallSoundscape   string `json:"overall_soundscape"`
	NonDiegeticMusic    string `json:"non_diegetic_music"`
}

// Render formats the six canonical sections into a single MiniMax H3 prompt string.
func (s PromptSections) Render() string {
	var b strings.Builder
	writeSec := func(name, body string) {
		body = strings.TrimSpace(body)
		if b.Len() > 0 {
			b.WriteString("\n\n")
		}
		fmt.Fprintf(&b, "%s:\n%s", name, body)
	}
	writeSec("subject_definitions", s.SubjectDefinitions)
	writeSec("summary", s.Summary)
	writeSec("retention_analysis", s.RetentionAnalysis)
	writeSec("detailed_description", s.DetailedDescription)
	writeSec("overall_soundscape", s.OverallSoundscape)
	writeSec("non_diegetic_music", s.NonDiegeticMusic)
	return b.String()
}

// ValidationStatus classifies contract validation outcomes.
type ValidationStatus string

const (
	ValidationPass    ValidationStatus = "PASS"
	ValidationWarning ValidationStatus = "WARNING"
	ValidationFail    ValidationStatus = "FAIL"
)

// ValidationReport captures deterministic structural, reference-binding, and dialogue-authority checks.
type ValidationReport struct {
	Status       ValidationStatus `json:"status"`
	Errors       []string         `json:"errors,omitempty"`
	Warnings     []string         `json:"warnings,omitempty"`
	AutoRepaired bool             `json:"auto_repaired,omitempty"`
}

// DirectRequest holds all inputs for Two-Pass Directing of one shot.
type DirectRequest struct {
	ShotID           string             `json:"shot_id"`
	SceneTitle       string             `json:"scene_title"`
	SceneMood        string             `json:"scene_mood"`
	BeatPrompt       string                 `json:"beat_prompt"`
	CameraHint       string                 `json:"camera_hint"`
	SoundscapeHint   string                 `json:"soundscape_hint,omitempty"`
	BlockingNote     string                 `json:"blocking_note,omitempty"`
	DurationSec      float64            `json:"duration_sec"`
	FlavourSkillID   string             `json:"flavour_skill_id,omitempty"`
	VisualStyle      string             `json:"visual_style,omitempty"` // optional explicit style phrase overriding FlavourSkill.VisualStyleLead
	Bindings         []ReferenceBinding     `json:"bindings"`
	Dialogue         []DialogueLine         `json:"dialogue,omitempty"`
	ActorPositions   []StageActorPosition   `json:"actor_positions,omitempty"`
	PerformanceBeats []StagePerformanceBeat `json:"performance_beats,omitempty"`
	Continuity       ContinuityContext      `json:"continuity"`
	ControllingModel string             `json:"controlling_model"`
}

// DirectResult bundles Pass 1 analysis, Pass 2 compiled H3 prompt, and Pass 3 validation/repair.
type DirectResult struct {
	Analysis   SceneAnalysis    `json:"analysis"`
	Sections   PromptSections   `json:"sections"`
	PromptText string           `json:"prompt_text"`
	Validation ValidationReport `json:"validation"`
	PassCount  int              `json:"pass_count"`
}
