// Package bookstudio implements a resumable, VRAM-scaled book-to-video
// production pipeline and embedded HTML studio controller backed by Overgo.
package bookstudio

import (
	"strings"
	"time"

	"overgo/internal/bookstudio/action3d"
	"overgo/internal/bookstudio/director"
)

// Stage identifies one of the eight production stages in the book-to-video pipeline.
type Stage string

const (
	StageScreenPlan  Stage = "screen_plan"
	StageAssets      Stage = "assets"
	StageAudio       Stage = "audio"
	StageVideoRender Stage = "video_render"
	StageVideoReview Stage = "video_review"
	StageVideoEdit   Stage = "video_edit"
	StageComposite   Stage = "composite"
	StageUpscale     Stage = "upscale"
)

// AllStages lists the pipeline stages in stage-batched execution order.
var AllStages = []Stage{
	StageScreenPlan,
	StageAssets,
	StageAudio,
	StageVideoRender,
	StageVideoReview,
	StageVideoEdit,
	StageComposite,
	StageUpscale,
}

// VideoEngine selects which video generation engine renders shots.
type VideoEngine string

const (
	EngineOvergoWan       VideoEngine = "overgo-wan"
	EngineMiniMaxH3FL2VA  VideoEngine = "minimax-h3-fl2va"
	EngineMiniMaxH3Ref2VA VideoEngine = "minimax-h3-ref2va"
)

// RunStatus describes the lifecycle state of a project or individual stage/shot.
type RunStatus string

const (
	StatusIdle      RunStatus = "idle"
	StatusRunning   RunStatus = "running"
	StatusPaused    RunStatus = "paused"
	StatusCompleted RunStatus = "completed"
	StatusFailed    RunStatus = "failed"
)

// Project is the durable root record for one book-to-video production.
type Project struct {
	ID            string                 `json:"id"`
	Revision      int                    `json:"revision"` // monotonically increasing optimistic-concurrency revision (expected_revision)
	Title         string                 `json:"title"`
	CreatedAt     time.Time              `json:"created_at"`
	UpdatedAt     time.Time              `json:"updated_at"`
	BookText      string                 `json:"book_text"`
	Config        ProjectConfig          `json:"config"`
	VRAMPlan      VRAMPlan               `json:"vram_plan"`
	Status        RunStatus              `json:"status"`
	CurrentStage  Stage                  `json:"current_stage,omitempty"`
	LastError     string                 `json:"last_error,omitempty"`
	StageStatus   map[Stage]StageSummary `json:"stage_status"`
	Characters    []CharacterCard        `json:"characters"`
	Voices        []VoiceCard            `json:"voices,omitempty"`
	Locations     []AssetCard            `json:"locations"`
	Chapters      []Chapter              `json:"chapters"`
	CompositePath string                 `json:"composite_path,omitempty"`
	DraftPath     string                 `json:"draft_path,omitempty"`
	SubtitlesPath string                 `json:"subtitles_path,omitempty"`
	UpscaledPath  string                 `json:"upscaled_path,omitempty"`
	ReviewSummary *ReviewSummary         `json:"review_summary,omitempty"`
	Checkpoints   []ProjectCheckpoint    `json:"checkpoints,omitempty"`
	Events        []TimelineEvent        `json:"events,omitempty"`
}

// ProjectCheckpoint is a lightweight JSON metadata snapshot of screenplay, asset refs,
// and non-destructive NLE/edit stacks without duplicating MP4 or .safetensors media files.
type ProjectCheckpoint struct {
	ID           string    `json:"id"`
	Label        string    `json:"label"`
	ShotCount    int       `json:"shot_count"`
	SnapshotPath string    `json:"snapshot_path"`
	CreatedAt    time.Time `json:"created_at"`
}

// ControllingModel returns the project's primary controlling LLM/VLM (e.g. Qwen4-35B-A3B-Q8_0)
// responsible for screen planning, character/location card QA, output-video consistency review,
// and generating targeted correction instructions.
func (p *Project) ControllingModel() string {
	if p == nil {
		return "Qwen4-35B-A3B-Q8_0"
	}
	return nonEmpty(p.Config.VLMModel, nonEmpty(p.Config.LLMModel, "Qwen4-35B-A3B-Q8_0"))
}

// ProjectConfig holds user-editable models, VRAM budget, LoRAs, and output settings.
type ProjectConfig struct {
	OvergoURL                string          `json:"overgo_url"`
	OvergoAPIKey             string          `json:"overgo_api_key,omitempty"`
	ComfyURL                 string          `json:"comfy_url,omitempty"`
	MusicTrackPath           string          `json:"music_track_path,omitempty"`
	DryRun                   bool            `json:"dry_run"`
	HybridFallback           bool            `json:"hybrid_fallback,omitempty"`
	VRAMBudgetGB             float64         `json:"vram_budget_gb"`
	HostRAMGB                float64         `json:"host_ram_gb"`
	GPUName                  string          `json:"gpu_name,omitempty"`
	ComputeCap               string          `json:"compute_cap,omitempty"`
	Width                    int             `json:"width"`
	Height                   int             `json:"height"`
	FPS                      int             `json:"fps"`
	LLMModel                 string          `json:"llm_model"`
	ImageModel               string          `json:"image_model"`
	VLMModel                 string          `json:"vlm_model"`
	TTSModel                 string          `json:"tts_model"`
	ASRModel                 string          `json:"asr_model"`
	VideoEngine              VideoEngine     `json:"video_engine"`
	VideoModel               string          `json:"video_model"`
	EditModel                string          `json:"edit_model"`
	UseSpeedLoRA             bool            `json:"use_speed_lora"`
	BurnSubtitles            bool            `json:"burn_subtitles,omitempty"`
	NormalizeAudio           bool            `json:"normalize_audio,omitempty"`
	LoRAs                    []LoRASelection `json:"loras"`
	UpscaleScale             int             `json:"upscale_scale"`
	MaxShotsPerChap          int             `json:"max_shots_per_chapter"`
	TargetBeatWords          int             `json:"target_beat_words,omitempty"`
	VideoSteps               int             `json:"video_steps,omitempty"`
	FlavourSkill             string          `json:"flavour_skill,omitempty"`
	VisualStyle              string          `json:"visual_style,omitempty"` // optional explicit style override (e.g. "stylized_cartoon", "live_action_cinema", or custom prose)
	CrossfadeSec             float64         `json:"crossfade_sec,omitempty"`
	LatentUpscale            bool            `json:"latent_upscale,omitempty"`
	RefineWidth              int             `json:"refine_width,omitempty"`
	RefineHeight             int             `json:"refine_height,omitempty"`
	RefineSteps              int             `json:"refine_steps,omitempty"`   // Pass-2 latent upscale refine steps (default 4; 3 saves ~2m/clip on L4)
	RefineDenoise            float64         `json:"refine_denoise,omitempty"` // Pass-2 refine denoise strength (default 0.45)
	UseSparseAttention       bool            `json:"use_sparse_attention,omitempty"`
	UseMotionContext         bool            `json:"use_motion_context,omitempty"`         // enables zero-VAE masked latent continuation + Geiru 17f drop + SparseHold via ComfyUI-H3-Motion-Context
	ContinuationOverlapRatio float64         `json:"continuation_overlap_ratio,omitempty"` // fraction of previous clip seeded into next clip's latent prefix (default 0.50 = last half)
	ContextWindowFrames      int             `json:"context_window_frames,omitempty"`      // optional MiniMax H3 rolling context window length on 17*k+5 grid (default 362 when >362f)
	MultiPassScreenplay      bool            `json:"multi_pass_screenplay,omitempty"`      // enables 4-pass prose->bible->multi-turn beats->lint->polish screenplay loop
}

// LoRASelection binds one catalog or custom LoRA with a weight.
type LoRASelection struct {
	ID       string  `json:"id"`
	Strength float64 `json:"strength"`
}

// StageSummary tracks progress and timing for one pipeline stage.
type StageSummary struct {
	Status     RunStatus `json:"status"`
	Completed  int       `json:"completed"`
	Total      int       `json:"total"`
	ModelSwaps int       `json:"model_swaps"`
	StartedAt  time.Time `json:"started_at,omitempty"`
	EndedAt    time.Time `json:"ended_at,omitempty"`
	Note       string    `json:"note,omitempty"`
}

// EntityCardKind enumerates the four standardized immutable card kinds in BookStudio's
// Two-Layer Reference Library (Canonical Cards -> Derived Native Conditioning Cache).
type EntityCardKind string

const (
	EntityCardCharacter EntityCardKind = "character"
	EntityCardVoice     EntityCardKind = "voice"
	EntityCardLocation  EntityCardKind = "location"
	EntityCardProp      EntityCardKind = "prop"
)

// CardStateVariant captures an explicit visual/costume/prop state variant of a canonical card
// (referenced in screenplays as "@handle:variant", e.g. "@hero:injured" or "@companion:sunglasses_on").
type CardStateVariant struct {
	Name                string `json:"name"`
	VisualPrompt        string `json:"visual_prompt"`
	TurnaroundSheetPath string `json:"turnaround_sheet_path,omitempty"`
	ImagePath           string `json:"image_path,omitempty"`
	FaceImagePath       string `json:"face_image_path,omitempty"`
	BodyImagePath       string `json:"body_image_path,omitempty"`
	Notes               string `json:"notes,omitempty"`
}

// VoiceCard is the immutable voice-identity card in the Two-Layer Reference Library.
type VoiceCard struct {
	ID                 string  `json:"id"`
	Handle             string  `json:"handle,omitempty"`
	CharacterID        string  `json:"character_id,omitempty"`
	Name               string  `json:"name"`
	VoiceProfile       string  `json:"voice_profile"`
	ReferenceAudioPath string  `json:"reference_audio_path,omitempty"`
	MeasuredWPM        float64 `json:"measured_wpm,omitempty"`
	CardDigest         string  `json:"card_digest,omitempty"`
}

// LocationConstraints captures structured interior/exterior & door-state invariants on a
// location card so pre-render lints and reference assembly prevent exterior leaks structurally.
type LocationConstraints struct {
	SettingKind            string   `json:"setting_kind,omitempty"`             // "interior", "exterior", "hybrid"
	DefaultDoorState       string   `json:"default_door_state,omitempty"`       // "closed", "open", "ajar", "none"
	ExteriorVisibility     string   `json:"exterior_visibility,omitempty"`      // "none", "window_only", "open_threshold", "full"
	ForbiddenExteriorTerms []string `json:"forbidden_exterior_terms,omitempty"` // extra exterior phrases blocked when door_state=="closed"
}

// PropPlacementState captures explicit ownership/placement state for a hero prop in a scene or shot,
// structurally preventing duplicate table/handheld spawns.
type PropPlacementState struct {
	Placement               string `json:"placement,omitempty"` // "held_by", "resting_on", "worn_by", "floating", "hidden"
	HolderID                string `json:"holder_id,omitempty"` // character_id when held_by or worn_by
	Surface                 string `json:"surface,omitempty"`   // furniture/surface name when resting_on
	ExclusiveSingleInstance bool   `json:"exclusive_single_instance,omitempty"`
}

// CharacterCard holds canonical identity anchors for cross-shot consistency.
// Screenplays reference characters via canonical @handles (e.g. @mr_white or @hero:injured)
// bound to multi-view turnaround sheets.
type CharacterCard struct {
	ID                  string                      `json:"id"`
	Handle              string                      `json:"handle,omitempty"` // canonical screenplay token e.g. "@mr_white"
	Name                string                      `json:"name"`
	Description         string                      `json:"description"`
	VisualPrompt        string                      `json:"visual_prompt"`
	VoiceProfile        string                      `json:"voice_profile"`
	VoiceAudioPath      string                      `json:"voice_audio_path,omitempty"` // canonical 3-5s standalone voice actor reference WAV (<Audio K> in H3 Ref2VA)
	MeasuredWPM         float64                     `json:"measured_wpm,omitempty"`
	SheetLayout         string                      `json:"sheet_layout,omitempty"` // "turnaround_16x9" (2 portraits + 4 full-body) or "portrait_fullbody"
	TurnaroundSheetPath string                      `json:"turnaround_sheet_path,omitempty"`
	FaceImagePath       string                      `json:"face_image_path,omitempty"`
	BodyImagePath       string                      `json:"body_image_path,omitempty"`
	StateVariants       map[string]CardStateVariant `json:"state_variants,omitempty"`
	CardDigest          string                      `json:"card_digest,omitempty"`
	ConsistencyNote     string                      `json:"consistency_note,omitempty"`
	ConsistencyPass     bool                        `json:"consistency_pass"`
	SlotIndex           int                         `json:"slot_index"`
	Tags                []string                    `json:"tags,omitempty"`
}

// AssetCard holds a canonical location (empty set plate + structured interior/exterior constraints)
// or hero prop reference sheet (with default ownership/placement state) referenced via @handles.
type AssetCard struct {
	ID                  string                      `json:"id"`
	Handle              string                      `json:"handle,omitempty"` // canonical screenplay token e.g. "@parlour_night", "@paw"
	Kind                string                      `json:"kind"`             // "location" or "prop"
	Name                string                      `json:"name"`
	SheetLayout         string                      `json:"sheet_layout,omitempty"` // "grid_2x2", "dual_view", or "macro_prop"
	VisualPrompt        string                      `json:"visual_prompt"`
	ReverseVisualPrompt string                      `json:"reverse_visual_prompt,omitempty"`
	GridSheetPath       string                      `json:"grid_sheet_path,omitempty"`
	ImagePath           string                      `json:"image_path,omitempty"`
	ReverseImagePath    string                      `json:"reverse_image_path,omitempty"`
	Constraints         *LocationConstraints        `json:"constraints,omitempty"`
	DefaultPropState    *PropPlacementState         `json:"default_prop_state,omitempty"`
	StateVariants       map[string]CardStateVariant `json:"state_variants,omitempty"`
	CardDigest          string                      `json:"card_digest,omitempty"`
	SlotIndex           int                         `json:"slot_index"`
}

// Chapter groups ordered scenes derived from the source book.
type Chapter struct {
	ID      string  `json:"id"`
	Index   int     `json:"index"`
	Title   string  `json:"title"`
	Summary string  `json:"summary"`
	Scenes  []Scene `json:"scenes"`
}

// Scene groups continuous shots sharing a location, lighting anchor, set layout, scene state, and continuity chain.
type Scene struct {
	ID              string       `json:"id"`
	Index           int          `json:"index"`
	Title           string       `json:"title"`
	LocationID      string       `json:"location_id"`
	Mood            string       `json:"mood"`
	TimeOfDay       string       `json:"time_of_day,omitempty"`
	WeatherAmbience string       `json:"weather_ambience,omitempty"`
	LightingKey     string       `json:"lighting_key,omitempty"`
	ColorPalette    string       `json:"color_palette,omitempty"`
	MusicMotif      string       `json:"music_motif,omitempty"`
	SceneState      *SceneState  `json:"scene_state,omitempty"`
	World           *SceneWorld  `json:"world,omitempty"` // shared continuous world-building bible inherited by every compiled clip in the scene
	Beats           []StoryBeat  `json:"beats,omitempty"` // hardware-agnostic sequential start-to-end beats compiled into VRAM-sized clips after full story & world are defined
	Lines           []ScriptLine `json:"lines,omitempty"`
	SetLayout       *SetLayout   `json:"set_layout,omitempty"`
	Shots           []Shot       `json:"shots"`
}

// SceneWorld captures persistent environmental, architectural, lighting, acoustic, and background-life
// world-building elements shared continuously across every clip compiled from a scene.
type SceneWorld struct {
	Architecture       string            `json:"architecture,omitempty"`        // fixed room layout, walls, doors, windows, furniture sightlines
	LightingPhysics    string            `json:"lighting_physics,omitempty"`    // practical light sources, color temperature contrast, shadow falloff
	PeriodRules        string            `json:"period_rules,omitempty"`        // anachronism guardrails (e.g. strictly no overhead electric/recessed lights)
	AmbientSoundscape  string            `json:"ambient_soundscape,omitempty"`  // continuous room tone, hearth, storm, clock, exterior ambience
	AtmosphereArc      string            `json:"atmosphere_arc,omitempty"`      // how weather, firelight, and tension evolve continuously across the scene
	BackgroundRoutines map[string]string `json:"background_routines,omitempty"` // character_id -> persistent non-speaking physical routine so background cast stays alive
	SharedMotifs       []string          `json:"shared_motifs,omitempty"`       // recurring tactile/visual motifs anchored across clips (e.g. rain-streaked leaded panes, crackling coal embers)
}

// StoryBeat is one hardware-agnostic narrative/world-building beat in a continuous sequential screenplay.
// The clip compiler packs consecutive StoryBeats into maximal continuous clips sized to the GPU's
// VRAMPlan.MaxFramesPerSegment and wires 50% last-half latent overlap between consecutive clips.
type StoryBeat struct {
	ID                     string   `json:"id"`
	Kind                   string   `json:"kind"` // "atmosphere", "dialogue", "action", "reaction", "prop_handoff"
	Title                  string   `json:"title,omitempty"`
	DurationSec            float64  `json:"duration_sec"`
	SpeakerID              string   `json:"speaker_id,omitempty"`
	DialogText             string   `json:"dialog_text,omitempty"`
	VocalDirection         string   `json:"vocal_direction,omitempty"`
	VisualBeat             string   `json:"visual_beat"`
	WorldCue               string   `json:"world_cue,omitempty"` // environmental/world-building progression during this beat
	CameraNote             string   `json:"camera_note,omitempty"`
	SoundscapeCue          string   `json:"soundscape_cue,omitempty"`
	CharacterIDs           []string          `json:"character_ids,omitempty"`
	BackgroundCharacterIDs []string          `json:"background_character_ids,omitempty"`
	PropIDs                []string          `json:"prop_ids,omitempty"`
	ExitingCharacterIDs    []string          `json:"exiting_character_ids,omitempty"`
	AssetRefs              []string          `json:"asset_refs,omitempty"`
	ActorPositions         []ActorPosition   `json:"actor_positions,omitempty"`
	PerformanceBeats       []PerformanceBeat `json:"performance_beats,omitempty"`
	EntryState             string               `json:"entry_state,omitempty"`
	ExitState              string               `json:"exit_state,omitempty"`
	DoorState              string               `json:"door_state,omitempty"` // optional shot-level override ("closed", "open", "ajar")
	PropStates             map[string]PropPlacementState `json:"prop_states,omitempty"`
	TransitionIn           string               `json:"transition_in,omitempty"` // optional explicit cut boundary ("match_cut", "cut", "reverse_angle", "dissolve", "fade") to start a fresh t2v clip
}

// SceneState tracks physical room continuity across a scene so characters, props,
// lighting, door states, and variant states never drift silently between shots.
type SceneState struct {
	PresentCharacterIDs []string             `json:"present_character_ids,omitempty"`
	PropOwners          map[string]string    `json:"prop_owners,omitempty"`        // prop_id -> character_id or mark
	PropStates          map[string]PropPlacementState `json:"prop_states,omitempty"`        // prop_id -> structured held_by/resting_on/worn_by state
	CharacterVariants   map[string]string    `json:"character_variants,omitempty"` // character_id -> variant name (e.g. "injured", "sunglasses_on")
	DoorState           string               `json:"door_state,omitempty"`         // "closed", "open", "ajar"
	LightingState       string               `json:"lighting_state,omitempty"`     // e.g. "warm_coal_hearth"
	WeatherState        string               `json:"weather_state,omitempty"`      // e.g. "dry_indoors", "storm_outside"
	WardrobeStates      map[string]string    `json:"wardrobe_states,omitempty"`    // character_id -> e.g. "dry_wool", "wet_trench_coat", "drying_by_hearth"
}

// ScriptLine is an immutable screenplay line with a stable ID (action, dialogue, or explicit state_cue)
// so edits invalidate only the shots whose compiled InputDigest depends on that line.
type ScriptLine struct {
	ID           string            `json:"id"`
	Kind         string            `json:"kind"` // "action", "dialogue", "state_cue"
	ShotID       string            `json:"shot_id,omitempty"`
	CharacterID  string            `json:"character_id,omitempty"`
	Text         string            `json:"text"`
	AssetRefs    []string          `json:"asset_refs,omitempty"`    // @handles referenced in this line
	StateChanges map[string]string `json:"state_changes,omitempty"` // e.g. {"char-morris.wardrobe": "drying_by_hearth"}
	ContentHash  string            `json:"content_hash,omitempty"`
}

// DialogueTurn represents one atomic spoken line by a single speaker inside a shot,
// enabling multi-speaker back-and-forth exchanges without mashing multiple characters
// into one voice or truncating mid-sentence.
type DialogueTurn struct {
	SpeakerID        string `json:"speaker_id"`
	Line             string `json:"line"`
	VocalDirection   string `json:"vocal_direction,omitempty"`
	Offscreen        bool   `json:"offscreen,omitempty"`
	OffscreenSpeaker string `json:"offscreen_speaker,omitempty"` // e.g. "Syndicate Observer AI", "Narrator"
}

// ActorPosition locks one actor's physical placement and posture inside the room for a shot
// so characters stay anchored to consistent spatial marks rather than teleporting across cuts.
type ActorPosition struct {
	ActorID  string `json:"actor_id"`
	Position string `json:"position"` // concrete location in the room, e.g. "seated at left side of table facing right"
	Posture  string `json:"posture"`  // observable posture/activity, e.g. "leaning forward over chess board"
}

// PerformanceBeat represents one chronological, camera-observable beat inside a shot.
// It separates concrete physical action and observable facial emotion from verbatim spoken
// dialogue so video+audio models never confuse literary narrator prose with spoken speech.
// Set Offscreen=true for disembodied voices (AI announcers, narrators, intercoms, radio)
// so on-screen characters keep their lips closed while listening.
type PerformanceBeat struct {
	ActorID          string `json:"actor_id"`
	PhysicalAction   string `json:"physical_action"`                // strictly observable physical movement
	Emotion          string `json:"emotion"`                        // observable facial expression & body language
	Dialog           string `json:"dialog,omitempty"`               // exact spoken words only (empty for silent beat)
	VocalTone        string `json:"vocal_tone,omitempty"`           // vocal delivery when Dialog != ""
	Offscreen        bool   `json:"offscreen,omitempty"`            // true for disembodied/off-screen voiceover (AI, narrator, radio)
	OffscreenSpeaker string `json:"offscreen_speaker,omitempty"`    // descriptive label for off-screen voice (e.g. "disembodied robotic announcer")
}

// IsOffscreenSpeakerID reports whether a speaker/actor ID designates a disembodied/off-screen voice
// (narrator, AI announcer, voiceover, intercom) rather than an on-screen character card.
func IsOffscreenSpeakerID(id string) bool {
	s := strings.ToLower(strings.TrimSpace(id))
	return s == "offscreen" || s == "narrator" || s == "voiceover" || s == "ai_voice" || s == "system_ai" || strings.HasPrefix(s, "offscreen:")
}

// Shot is one atomic renderable clip in the timeline with immutable attempt history,
// continuous-flow screenplay handoff state, Two-Pass H3 Director prompt, and 3D blocking.
type Shot struct {
	ID                     string                     `json:"id"`
	Index                  int                        `json:"index"`
	Mode                   string                     `json:"mode"` // "t2v" or "continue"
	ParentShotID           string                     `json:"parent_shot_id,omitempty"`
	VisualPrompt           string                     `json:"visual_prompt"`
	ActorPositions         []ActorPosition            `json:"actor_positions,omitempty"`   // structured room placement for every on-screen actor
	PerformanceBeats       []PerformanceBeat          `json:"performance_beats,omitempty"` // chronological observable action + emotion + inline dialog
	ActionBeats            []string                   `json:"action_beats,omitempty"`
	EntryState             string                     `json:"entry_state,omitempty"`
	ExitState              string                     `json:"exit_state,omitempty"`
	TransitionIn           string                     `json:"transition_in,omitempty"` // "continuous_latent", "match_cut", "j_cut", "l_cut", "dissolve"
	TransitionOut          string                     `json:"transition_out,omitempty"`
	Camera                 string                     `json:"camera"`
	CharacterIDs           []string                   `json:"character_ids"`
	BackgroundCharacterIDs []string                   `json:"background_character_ids,omitempty"` // characters physically present in room/background (prevents vanishing cast)
	PropIDs                []string                   `json:"prop_ids,omitempty"`                 // explicit hero props visibly on screen in this shot
	ExitingCharacterIDs    []string                   `json:"exiting_character_ids,omitempty"`    // characters who leave/exit the room during this shot (not carried as background ghosts)
	LineIDs                []string                   `json:"line_ids,omitempty"`                 // stable screenplay ScriptLine IDs this shot compiles from
	AssetRefs              []string                   `json:"asset_refs,omitempty"`               // canonical screenplay @handles (@mr_white, @hero:injured, @parlour_night, @paw)
	DoorState              string                     `json:"door_state,omitempty"`               // optional shot-level door invariant ("closed", "open", "ajar")
	PropStates             map[string]PropPlacementState `json:"prop_states,omitempty"`              // optional shot-level prop placement/ownership overrides
	InputCardDigests       map[string]string          `json:"input_card_digests,omitempty"`       // card_id -> SHA-256 digest of canonical card+media bound at last render (C2 surgical invalidation)
	InputDigest            string                     `json:"input_digest,omitempty"`             // SHA-256 of lines + scene state + bound @assets + timing for exact staleness checks
	RenderedDigest         string                     `json:"rendered_digest,omitempty"`          // InputDigest when selected take was rendered
	Stale                  bool                       `json:"stale,omitempty"`                    // true when InputDigest != RenderedDigest
	StaleReason            string                     `json:"stale_reason,omitempty"`
	RepairCount            int                        `json:"repair_count,omitempty"`             // bounded C3 automated repair attempts executed on this shot (capped at 2)
	VideoContinuity        *bool                      `json:"video_continuity,omitempty"` // inherits rendered parent video continuity frame into I2I still anchor composition (default true on continue)
	FrameAnchors           []ShotFrameAnchor          `json:"frame_anchors,omitempty"`    // screenplay-referenced I2I anchor frames (first/last/shot/fix) composed from active cast+set+video continuity
	EditStack              []ClipEditPatch            `json:"edit_stack,omitempty"`       // non-destructive surgical range edits (ai_chunk, keyframe_chunk, audio_cpu, audio_ai) with A/B eye toggle
	NLE                    *ShotNLE                   `json:"nle,omitempty"`              // non-destructive trim_in/out, independent video lane, overlap crossfade switch, and markers
	ReferenceLine          string                     `json:"reference_line,omitempty"`
	SpeakerID              string                     `json:"speaker_id,omitempty"`
	DialogText             string                     `json:"dialog_text,omitempty"`
	DialogueTurns          []DialogueTurn             `json:"dialogue_turns,omitempty"` // ordered per-speaker turns (multi-speaker shots)
	VocalDirection         string                     `json:"vocal_direction,omitempty"`
	Soundscape             string                     `json:"soundscape,omitempty"`
	AudioHint              string                     `json:"audio_hint,omitempty"`
	TargetSeconds          float64                    `json:"target_seconds"`
	MeasuredAudioSec       float64                    `json:"measured_audio_sec,omitempty"`
	AudioPath              string                     `json:"audio_path,omitempty"`
	AudioTranscript        string                     `json:"audio_transcript,omitempty"`
	Seed                   int64                      `json:"seed"`
	Locked                 bool                       `json:"locked"`
	NeedsEdit              bool                       `json:"needs_edit"`
	EditInstruction        string                     `json:"edit_instruction,omitempty"`
	QAScore                float64                    `json:"qa_score,omitempty"`
	QANotes                string                     `json:"qa_notes,omitempty"`
	Review                 *ShotReview                `json:"review,omitempty"`
	DirectorAnalysis       *director.SceneAnalysis    `json:"director_analysis,omitempty"`
	DirectorPrompt         string                     `json:"director_prompt,omitempty"`
	DirectorValidation     *director.ValidationReport `json:"director_validation,omitempty"`
	Direction              *ShotDirection             `json:"direction,omitempty"`
	StageBlocking          *action3d.StageScene       `json:"stage_blocking,omitempty"`
	BlockingPasses         *action3d.BakedPasses      `json:"blocking_passes,omitempty"`
	ContinuationMode       string                     `json:"continuation_mode,omitempty"` // "native_latent_tail" or "last_frame_handoff"
	LatentTailPath         string                     `json:"latent_tail_path,omitempty"`
	FixFrames              []FixFrame                 `json:"fix_frames,omitempty"`
	SelectedAttemptID      string                     `json:"selected_attempt_id,omitempty"`
	Attempts               []ShotAttempt              `json:"attempts,omitempty"`
}

// FixFrame stores a fast MiniMax-H3-Image keyframe repair verified by the controlling VLM
// before anchoring an in-place [In, Out] latent range edit (M6).
type FixFrame struct {
	ID                string    `json:"id"`
	TimeSec           float64   `json:"time_sec"`
	FrameIndex        int       `json:"frame_index"`
	SourceFramePath   string    `json:"source_frame_path,omitempty"`
	RepairedImagePath string    `json:"repaired_image_path"`
	Instruction       string    `json:"instruction"`
	Verified          bool      `json:"verified"`
	VLMScore          float64   `json:"vlm_score,omitempty"`
	VLMNote           string    `json:"vlm_note,omitempty"`
	CreatedAt         time.Time `json:"created_at"`
}

// ShotFrameAnchor is a screenplay-referenced still image anchor (first, last, shot, or fix)
// composed by binding only the shot's active @cast turnaround sheets, @location 2x2 grid,
// @prop sheet, and optional inherited parent video continuity frame into any pluggable still_image backend.
type ShotFrameAnchor struct {
	ID                string    `json:"id"`
	Role              string    `json:"role"` // "first", "last", "shot", "fix"
	TimeSec           float64   `json:"time_sec,omitempty"`
	Prompt            string    `json:"prompt"`
	ImageModel        string    `json:"image_model,omitempty"` // e.g. "MiniMax-H3-Image", "Qwen-Image-2.1", "MOSS-Image-SFT", "Krea", "Flux"
	BoundAssetRefs    []string  `json:"bound_asset_refs,omitempty"`
	InheritedFromShot string    `json:"inherited_from_shot,omitempty"`
	ContinuitySource  string    `json:"continuity_source,omitempty"` // "continue", "scene_tail", "selected", "cast", "none"
	ImagePath         string    `json:"image_path,omitempty"`
	CreatedAt         time.Time `json:"created_at"`
}

// ClipEditPatch records one non-destructive surgical range edit layered on a shot,
// supporting Visual AI (@chunk), Fix Still Frame (keyframe_chunk), instant CPU Audio Mute/Duck
// (audio_cpu with 20ms cosine ramps), and Arm D AI Audio Regen (audio_ai).
type ClipEditPatch struct {
	ID          string    `json:"id"`
	Kind        string    `json:"kind"`                // "ai_chunk", "keyframe_chunk", "audio_cpu", "audio_ai"
	ExitMode    string    `json:"exit_mode,omitempty"` // "keep_ending" (dual-end pin) or "continue_to_end" (prefix-only pin)
	InSec       float64   `json:"in_sec"`
	OutSec      float64   `json:"out_sec"`
	GainDB      float64   `json:"gain_db,omitempty"` // for audio_cpu: -60..+12 dB (<= -60 = mute)
	RampMs      int       `json:"ramp_ms,omitempty"` // cosine ramp duration in ms (default 20)
	Instruction string    `json:"instruction,omitempty"`
	UsesChunk   bool      `json:"uses_chunk,omitempty"` // true when prompt references @chunk existing clip video
	FixFrameID  string    `json:"fix_frame_id,omitempty"`
	Enabled     bool      `json:"enabled"` // A/B eye toggle in DAW/Edits tray
	AttemptID   string    `json:"attempt_id,omitempty"`
	VideoPath   string    `json:"video_path,omitempty"`
	LatentPath  string    `json:"latent_path,omitempty"`
	CreatedAt   time.Time `json:"created_at"`
}

// ShotNLE holds non-destructive timeline controls inspired by H3 Continuity Studio v2.2:
// trim_in/trim_out, independent multi-lane video overlap switches, ruler markers, and branching.
type ShotNLE struct {
	TrimInFrames     int              `json:"trim_in_frames,omitempty"`
	TrimOutFrames    int              `json:"trim_out_frames,omitempty"`
	VideoLane        int              `json:"video_lane,omitempty"` // 1 (default) or 2 for overlapped A/B transitions
	OverlapSwitch    *OverlapSwitch   `json:"overlap_switch,omitempty"`
	Markers          []TimelineMarker `json:"markers,omitempty"`
	BranchedFromShot string           `json:"branched_from_shot,omitempty"`
	BranchedAtFrame  int              `json:"branched_at_frame,omitempty"`
}

// OverlapSwitch configures a frame-accurate centered crossfade between overlapping video lanes.
type OverlapSwitch struct {
	Enabled       bool   `json:"enabled"`
	SwitchAtFrame int    `json:"switch_at_frame"`
	FadeFrames    int    `json:"fade_frames"`            // e.g. 6-frame centered crossfade
	AudioFollow   string `json:"audio_follow,omitempty"` // "video_on_screen", "j_cut", "l_cut"
}

// TimelineMarker marks a beat, VFX cue, or edit boundary on a shot's timeline ruler.
type TimelineMarker struct {
	Frame int    `json:"frame"`
	Label string `json:"label"`
	Color string `json:"color,omitempty"`
}

// ConsistencyFinding records one concrete visual, character, setting, or screenplay mismatch
// detected by the controlling model (e.g. Qwen4-35B-A3B-Q8_0), routed either back to the
// screenplay (script_defect) or to a targeted range patch / re-take (render_defect).
type ConsistencyFinding struct {
	Category    string `json:"category"`               // "character", "setting", "action", "lighting", "temporal", "dialog", "state"
	DefectClass string `json:"defect_class,omitempty"` // "script_defect" or "render_defect"
	LineID      string `json:"line_id,omitempty"`      // stable screenplay line responsible (when script_defect)
	Severity    string `json:"severity"`               // "minor", "major", "critical"
	Detail      string `json:"detail"`
}

// ShotReview stores the controlling model's multimodal consistency inspection for one shot,
// including before/after scores across automated edit correction rounds.
type ShotReview struct {
	Pass            bool                 `json:"pass"`
	OverallScore    float64              `json:"overall_score"`
	CharacterScore  float64              `json:"character_score"`
	SettingScore    float64              `json:"setting_score"`
	ActionScore     float64              `json:"action_score"`
	Findings        []ConsistencyFinding `json:"findings,omitempty"`
	EditInstruction string               `json:"edit_instruction,omitempty"`
	Summary         string               `json:"summary,omitempty"`
	ReviewedByModel string               `json:"reviewed_by_model"`
	Round           int                  `json:"round"`
	BeforeScore     float64              `json:"before_score,omitempty"`
	AfterScore      float64              `json:"after_score,omitempty"`
	ReviewedAt      time.Time            `json:"reviewed_at"`
}

// ReviewSummary aggregates controlling-model consistency review & correction metrics for a project.
type ReviewSummary struct {
	ControllingModel string    `json:"controlling_model"`
	TotalReviewed    int       `json:"total_reviewed"`
	PassedFirstPass  int       `json:"passed_first_pass"`
	FlaggedForEdit   int       `json:"flagged_for_edit"`
	EditedShots      int       `json:"edited_shots"`
	PassedAfterEdit  int       `json:"passed_after_edit"`
	AverageScore     float64   `json:"average_score"`
	UpdatedAt        time.Time `json:"updated_at"`
}

// ShotAttempt records one immutable render or edit take for a shot.
type ShotAttempt struct {
	ID                 string          `json:"id"`
	Kind               string          `json:"kind"` // "render" or "edit"
	Engine             VideoEngine     `json:"engine"`
	Prompt             string          `json:"prompt"`
	Seed               int64           `json:"seed"`
	LoRAs              []LoRASelection `json:"loras,omitempty"`
	Segments           int             `json:"segments"`
	VideoPath          string          `json:"video_path"`
	PreviewPath        string          `json:"preview_path,omitempty"`
	LatentTailPath     string          `json:"latent_tail_path,omitempty"`
	AVLatentPath       string          `json:"av_latent_path,omitempty"` // persisted Stage-1/Stage-2 .safetensors AV latent for M6 in-place range edits
	RangeStartSec      float64         `json:"range_start_sec,omitempty"`
	RangeEndSec        float64         `json:"range_end_sec,omitempty"`
	FixFramePath       string          `json:"fix_frame_path,omitempty"`
	ContinuationMode   string          `json:"continuation_mode,omitempty"`
	GuideOverlapFrames int             `json:"guide_overlap_frames,omitempty"` // exact anchored overlap frames seeded at frame_idx=0 from previous clip's tail
	QAScore            float64         `json:"qa_score"`
	QANotes            string          `json:"qa_notes,omitempty"`
	CreatedAt          time.Time       `json:"created_at"`
}

// TimelineEvent records user-visible progress updates streamed via SSE.
type TimelineEvent struct {
	Timestamp time.Time `json:"timestamp"`
	Stage     Stage     `json:"stage,omitempty"`
	ShotID    string    `json:"shot_id,omitempty"`
	Level     string    `json:"level"` // "info", "warn", "error"
	Message   string    `json:"message"`
}

// DefaultConfig returns sensible defaults tuned for Colab L4 (24 GB VRAM) and dry-run ready.
func DefaultConfig() ProjectConfig {
	return ProjectConfig{
		OvergoURL:    "http://127.0.0.1:8080",
		DryRun:       true,
		VRAMBudgetGB: 24.0,
		HostRAMGB:    53.0,
		GPUName:      "NVIDIA L4 (24 GB)",
		ComputeCap:   "8.9",
		Width:        1280,
		Height:       720,
		FPS:          24,
		LLMModel:     "Qwen4-35B-A3B-Q8_0",
		ImageModel:   "MOSS-Image-SFT",
		VLMModel:     "Qwen4-35B-A3B-Q8_0",
		TTSModel:     "drama-3",
		ASRModel:     "nemotron-3.5-asr-streaming-0.6b",
		VideoEngine:  EngineMiniMaxH3Ref2VA,
		VideoModel:   "minimax-h3-ref2va",
		EditModel:    "LiveEdit",
		UseSpeedLoRA: true,
		LoRAs: []LoRASelection{
			{ID: "face-swap", Strength: 0.8},
			{ID: "h3-anti-burn", Strength: 0.5},
		},
		UpscaleScale:    2,
		MaxShotsPerChap: 6,
		FlavourSkill:    "gothic_suspense",
		CrossfadeSec:    0.18,
	}
}
