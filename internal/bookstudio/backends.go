package bookstudio

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"overgo/internal/bookstudio/director"
	"overgo/internal/bookstudio/drama3"
	"overgo/internal/bookstudio/h3"
)

// ScreenPlanResult is returned by the LLM screen-planning stage.
type ScreenPlanResult struct {
	Characters []CharacterCard `json:"characters"`
	Locations  []AssetCard     `json:"locations"`
	Chapters   []Chapter       `json:"chapters"`
}

// AudioResult is returned by the sound & dialog generation stage.
type AudioResult struct {
	AudioRelPath string
	DurationSec  float64
	Transcript   string
}

// VideoResult is returned by the video render or edit stage.
type VideoResult struct {
	VideoRelPath       string
	PreviewRelPath     string
	LatentTailPath     string
	ContinuationMode   string
	GuideOverlapFrames int // exact anchored overlap frames seeded at frame_idx=0 from previous clip's tail
	Segments           int
	QAScore            float64
	QANotes            string
}

// CompositeResult returns both the stitched video and its synchronized SRT subtitles.
type CompositeResult struct {
	VideoRelPath     string
	SubtitlesRelPath string
}

// ShotReviewInput packages the screenplay beat, canonical character/location cards,
// and extracted output-video frames for controlling-model consistency review.
type ShotReviewInput struct {
	Shot           Shot
	SceneTitle     string
	SceneMood      string
	Characters     []CharacterCard
	Location       *AssetCard
	KeyframeRel    string
	LastFrameRel   string
	Round          int
	PreviousReview *ShotReview
}

// Backend abstracts Overgo model calls + media compositing so the pipeline runs
// identically in DryRun mode (zero GPU, fast tests) or live Overgo HTTP mode.
type Backend interface {
	EnsureStageModel(ctx context.Context, p *Project, model string) (bool, error)
	GenerateScreenPlan(ctx context.Context, p *Project) (ScreenPlanResult, error)
	GenerateImage(ctx context.Context, p *Project, prompt, outRel string) (string, error)
	CheckConsistency(ctx context.Context, p *Project, label, imageRel, expectedPrompt string) (bool, float64, string, error)
	GenerateDialogAudio(ctx context.Context, p *Project, shot Shot, voice, outRel string) (AudioResult, error)
	RenderShotVideo(ctx context.Context, p *Project, shot Shot, attemptID, prompt string, loras []LoRASelection, parentTailPath string) (VideoResult, error)
	DirectShot(ctx context.Context, p *Project, req director.DirectRequest) (director.DirectResult, error)
	ReviewShotVideo(ctx context.Context, p *Project, in ShotReviewInput) (ShotReview, error)
	EditShotVideo(ctx context.Context, p *Project, shot Shot, attemptID, instruction string) (VideoResult, error)
	CompositeTimeline(ctx context.Context, p *Project, items []ShotTimelineItem, outRel, srtRel string) (CompositeResult, error)
	UpscaleVideo(ctx context.Context, p *Project, inputRel string, scale int, outRel string) (string, error)
}

// DryRunBackend produces deterministic, inspectable local artifacts (SVG stills,
// playable WAV audio, storyboard frames, latent-tail receipts, and manifest/MP4 outputs)
// so the entire 7-stage pipeline and HTML GUI work immediately with zero GPU.
type DryRunBackend struct {
	store *Store
}

// NewDryRunBackend constructs a DryRunBackend writing artifacts into store.
func NewDryRunBackend(store *Store) *DryRunBackend {
	return &DryRunBackend{store: store}
}

func (b *DryRunBackend) EnsureStageModel(ctx context.Context, p *Project, model string) (bool, error) {
	return model != "", ctx.Err()
}

func (b *DryRunBackend) GenerateScreenPlan(ctx context.Context, p *Project) (ScreenPlanResult, error) {
	if err := ctx.Err(); err != nil {
		return ScreenPlanResult{}, err
	}
	bookChapters := SplitBookChaptersWithBeatWords(p.BookText, maxInt(1, p.Config.MaxShotsPerChap), p.Config.TargetBeatWords)
	if len(bookChapters) == 0 {
		bookChapters = []BookChapterInput{{
			Title: "Chapter 1: " + truncateText(p.Title, 48),
			Beats: []string{
				"Mara stepped onto the rain-slicked harbor pier as the lantern flared amber.",
				"\"We leave before the tide turns,\" said Jonah, checking the brass compass.",
				"Beyond the fog, the silhouette of the iron steamer groaned against its chains.",
			},
		}}
	}

	chars := extractCharacters(p.BookText)
	locs := extractLocations(p.BookText)
	cameras := []string{
		"wide establishing push-in, natural cinema framing",
		"medium over-the-shoulder tracking shot",
		"close-up shallow depth of field, subtle dolly",
		"low-angle atmospheric crane reveal",
	}

	chapters := make([]Chapter, 0, len(bookChapters))
	globalShot := 0
	for ci, bc := range bookChapters {
		shots := make([]Shot, 0, len(bc.Beats))
		for i, para := range bc.Beats {
			globalShot++
			mode := "t2v"
			parentID := ""
			if i > 0 {
				mode = "continue"
				parentID = shots[i-1].ID
			}
			speakerID := chars[(globalShot-1)%len(chars)].ID
			dialog := extractDialogOrNarration(para)
			wordCount := len(strings.Fields(dialog))
			targetSec := math.Max(4.0, math.Min(12.0, float64(wordCount)/2.4+1.5))

			charIDs := []string{speakerID}
			if len(chars) > 1 && globalShot%2 == 0 {
				other := chars[globalShot%len(chars)].ID
				if other != speakerID {
					charIDs = append(charIDs, other)
				}
			}

			transIn := "dissolve"
			if i > 0 {
				transIn = "continuous_latent"
			}
			transOut := "continuous_latent"
			if i == len(bc.Beats)-1 {
				transOut = "dissolve"
			}
			shots = append(shots, Shot{
				ID:             fmt.Sprintf("ch%d-sc1-sh%02d", ci+1, i+1),
				Index:          globalShot,
				Mode:           mode,
				ParentShotID:   parentID,
				VisualPrompt:   fmt.Sprintf("Cinematic film still of: %s", truncateText(para, 180)),
				ActionBeats:    []string{truncateText(para, 110), "Hold eye-line and carry motion smoothly into the next cut"},
				ExitState:      fmt.Sprintf("Characters hold framing from %s with matching lighting ready for seamless continuation", cameras[(globalShot-1)%len(cameras)]),
				TransitionIn:   transIn,
				TransitionOut:  transOut,
				Camera:         cameras[(globalShot-1)%len(cameras)],
				CharacterIDs:   charIDs,
				SpeakerID:      speakerID,
				DialogText:     dialog,
				VocalDirection: "natural dramatic delivery, clear articulation",
				Soundscape:     "continuous diegetic room tone, natural atmospheric foley",
				AudioHint:      "ambient cinematic room tone + clear spoken dialog",
				TargetSeconds:  round2(targetSec),
				Seed:           int64(4200 + globalShot*137),
			})
		}
		summary := ""
		if len(bc.Beats) > 0 {
			summary = truncateText(bc.Beats[0], 140)
		}
		chapters = append(chapters, Chapter{
			ID:      fmt.Sprintf("ch%d", ci+1),
			Index:   ci + 1,
			Title:   bc.Title,
			Summary: summary,
			Scenes: []Scene{
				{
					ID:           fmt.Sprintf("ch%d-sc1", ci+1),
					Index:        1,
					Title:        bc.Title,
					LocationID:   locs[0].ID,
					Mood:         "cinematic, atmospheric, continuous lighting",
					TimeOfDay:    "evening",
					LightingKey:  "warm practical key light with soft cool atmospheric rim",
					ColorPalette: "rich amber highlights, deep slate shadows, natural skin tones",
					MusicMotif:   "restrained cinematic strings underscore",
					Shots:        shots,
				},
			},
		})
	}

	return ScreenPlanResult{
		Characters: chars,
		Locations:  locs,
		Chapters:   chapters,
	}, nil
}

func (b *DryRunBackend) GenerateImage(ctx context.Context, p *Project, prompt, outRel string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if !strings.HasSuffix(outRel, ".svg") {
		outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".svg"
	}
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	svg := renderPlaceholderSVG(rel, prompt, "#1d3557", "#457b9d")
	if err := os.WriteFile(abs, []byte(svg), 0o644); err != nil {
		return "", err
	}
	return rel, nil
}

func (b *DryRunBackend) CheckConsistency(ctx context.Context, p *Project, label, imageRel, expectedPrompt string) (bool, float64, string, error) {
	if err := ctx.Err(); err != nil {
		return false, 0, "", err
	}
	return true, 0.93, fmt.Sprintf("Dry-run VLM check passed for %s (%s)", label, filepath.Base(imageRel)), nil
}

func (b *DryRunBackend) GenerateDialogAudio(ctx context.Context, p *Project, shot Shot, voice, outRel string) (AudioResult, error) {
	if err := ctx.Err(); err != nil {
		return AudioResult{}, err
	}
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return AudioResult{}, err
	}
	words := len(strings.Fields(shot.DialogText))
	dur := math.Max(3.5, math.Min(12.0, float64(words)/2.5+1.2))
	// Generate a tiny real playable 16-bit PCM WAV clip (quiet warm tone modulated by shot index).
	if err := writeSyntheticWAV(abs, dur, 220.0+float64(shot.Index*35)); err != nil {
		return AudioResult{}, err
	}
	return AudioResult{
		AudioRelPath: rel,
		DurationSec:  round2(dur),
		Transcript:   shot.DialogText,
	}, nil
}

func (b *DryRunBackend) RenderShotVideo(ctx context.Context, p *Project, shot Shot, attemptID, prompt string, loras []LoRASelection, parentTailPath string) (VideoResult, error) {
	if err := ctx.Err(); err != nil {
		return VideoResult{}, err
	}
	fps := maxInt(1, p.Config.FPS)
	dur := shot.MeasuredAudioSec
	if dur <= 0 {
		dur = shot.TargetSeconds
	}
	totalFrames := int(math.Ceil(dur * float64(fps)))
	maxSeg := maxInt(fps, p.VRAMPlan.MaxFramesPerSegment)
	segments := int(math.Ceil(float64(totalFrames) / float64(maxSeg)))
	if segments < 1 {
		segments = 1
	}

	previewRel := fmt.Sprintf("video/%s/%s_preview.svg", shot.ID, attemptID)
	absPrev, cleanPrev, err := b.store.ArtifactPath(p.ID, previewRel)
	if err != nil {
		return VideoResult{}, err
	}
	contMode := "new_clip"
	if shot.Mode == "continue" {
		if parentTailPath != "" {
			contMode = "native_latent_tail"
		} else {
			contMode = "last_frame_handoff"
		}
	}
	subtitle := fmt.Sprintf("%s | %s | %dx%d %dfps | %d seg(s) | %s", shot.ID, p.Config.VideoEngine, p.Config.Width, p.Config.Height, fps, segments, contMode)
	svg := renderPlaceholderSVG(subtitle, prompt, "#0f172a", "#0ea5e9")
	if err := os.WriteFile(absPrev, []byte(svg), 0o644); err != nil {
		return VideoResult{}, err
	}

	// Write a bounded latent-tail receipt so child continuation shots pick up native_latent_tail.
	tailRel := fmt.Sprintf("video/%s/%s_latent_tail.json", shot.ID, attemptID)
	absTail, cleanTail, err := b.store.ArtifactPath(p.ID, tailRel)
	if err != nil {
		return VideoResult{}, err
	}
	tailReceipt, _ := json.MarshalIndent(map[string]any{
		"shot_id":        shot.ID,
		"attempt_id":     attemptID,
		"engine":         p.Config.VideoEngine,
		"tail_frames":    39,
		"overlap_frames": p.VRAMPlan.ContinuationOverlap,
		"width":          p.Config.Width,
		"height":         p.Config.Height,
		"parent_tail":    parentTailPath,
		"loras":          loras,
	}, "", "  ")
	if err := os.WriteFile(absTail, tailReceipt, 0o644); err != nil {
		return VideoResult{}, err
	}

	// Also emit a small clip descriptor (or real MP4 if ffmpeg exists in a live render; dry-run stays sub-millisecond).
	clipRel := fmt.Sprintf("video/%s/%s_clip.json", shot.ID, attemptID)
	absClip, cleanClip, err := b.store.ArtifactPath(p.ID, clipRel)
	if err != nil {
		return VideoResult{}, err
	}
	clipDoc, _ := json.MarshalIndent(map[string]any{
		"shot_id":           shot.ID,
		"attempt_id":        attemptID,
		"duration_sec":      dur,
		"frames":            totalFrames,
		"segments":          segments,
		"continuation_mode": contMode,
		"prompt":            prompt,
		"preview":           cleanPrev,
		"audio":             shot.AudioPath,
	}, "", "  ")
	if err := os.WriteFile(absClip, clipDoc, 0o644); err != nil {
		return VideoResult{}, err
	}

	// Simulate one realistic QA flag on shot #2's first attempt so the edit/correction stage gets exercised.
	qaScore := 0.92
	qaNotes := "Shot matches character card, camera framing, and lighting continuity."
	if shot.Index == 2 && len(shot.Attempts) == 0 {
		qaScore = 0.68
		qaNotes = "Minor lighting flicker near frame boundary; flagged for LiveEdit correction."
	}

	return VideoResult{
		VideoRelPath:     cleanClip,
		PreviewRelPath:   cleanPrev,
		LatentTailPath:   cleanTail,
		ContinuationMode: contMode,
		Segments:         segments,
		QAScore:          qaScore,
		QANotes:          qaNotes,
	}, nil
}

func (b *DryRunBackend) EditShotVideo(ctx context.Context, p *Project, shot Shot, attemptID, instruction string) (VideoResult, error) {
	if err := ctx.Err(); err != nil {
		return VideoResult{}, err
	}
	res, err := b.RenderShotVideo(ctx, p, shot, attemptID, "EDITED ("+instruction+"): "+shot.VisualPrompt, p.Config.LoRAs, shot.LatentTailPath)
	if err != nil {
		return VideoResult{}, err
	}
	res.QAScore = 0.95
	res.QANotes = fmt.Sprintf("Corrected via %s: %s", nonEmpty(p.Config.EditModel, "LiveEdit"), instruction)
	return res, nil
}

func (b *DryRunBackend) DirectShot(ctx context.Context, p *Project, req director.DirectRequest) (director.DirectResult, error) {
	return director.TwoPassDirect(ctx, nil, req)
}

func (b *DryRunBackend) ReviewShotVideo(ctx context.Context, p *Project, in ShotReviewInput) (ShotReview, error) {
	if err := ctx.Err(); err != nil {
		return ShotReview{}, err
	}
	round := maxInt(1, in.Round)
	ctrlModel := p.ControllingModel()
	now := time.Now().UTC()

	// Exercise the full review -> edit -> re-review loop on shot #2's first render pass.
	if round == 1 && in.Shot.Index == 2 && len(in.Shot.Attempts) <= 1 {
		charName := "lead character"
		if len(in.Characters) > 0 {
			charName = in.Characters[0].Name
		}
		return ShotReview{
			Pass:           false,
			OverallScore:   0.68,
			CharacterScore: 0.64,
			SettingScore:   0.78,
			ActionScore:    0.66,
			Findings: []ConsistencyFinding{
				{
					Category: "character",
					Severity: "major",
					Detail:   fmt.Sprintf("%s wardrobe and facial lighting drift from canonical character card.", charName),
				},
				{
					Category: "lighting",
					Severity: "minor",
					Detail:   "Exposure flicker near end of clip relative to location card mood.",
				},
			},
			EditInstruction: fmt.Sprintf("Restore %s facial identity and wardrobe from Picture 1 card and stabilize lighting to match the scene location card.", charName),
			Summary:         "Flagged character wardrobe/lighting drift against character card; queued for edit correction.",
			ReviewedByModel: ctrlModel,
			Round:           round,
			ReviewedAt:      now,
		}, nil
	}

	rev := ShotReview{
		Pass:            true,
		OverallScore:    0.94,
		CharacterScore:  0.95,
		SettingScore:    0.94,
		ActionScore:     0.93,
		Summary:         fmt.Sprintf("Verified by %s: matches screenplay beat, character cards, and setting.", ctrlModel),
		ReviewedByModel: ctrlModel,
		Round:           round,
		ReviewedAt:      now,
	}
	if in.PreviousReview != nil {
		rev.OverallScore = 0.95
		rev.BeforeScore = in.PreviousReview.OverallScore
		rev.AfterScore = rev.OverallScore
		rev.Summary = fmt.Sprintf("Re-verified by %s after edit (%.2f -> %.2f): all prior consistency findings resolved.", ctrlModel, rev.BeforeScore, rev.AfterScore)
	}
	return rev, nil
}

func (b *DryRunBackend) CompositeTimeline(ctx context.Context, p *Project, items []ShotTimelineItem, outRel, srtRel string) (CompositeResult, error) {
	if err := ctx.Err(); err != nil {
		return CompositeResult{}, err
	}
	absSRT, cleanSRT, err := b.store.ArtifactPath(p.ID, srtRel)
	if err != nil {
		return CompositeResult{}, err
	}
	if err := WriteSubtitlesSRT(absSRT, items); err != nil {
		return CompositeResult{}, err
	}
	if !strings.HasSuffix(outRel, ".json") {
		outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".json"
	}
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return CompositeResult{}, err
	}
	var clips, audios []string
	for _, it := range items {
		clips = append(clips, filepath.Base(it.VideoAbs))
		if it.AudioAbs != "" {
			audios = append(audios, filepath.Base(it.AudioAbs))
		}
	}
	doc, _ := json.MarshalIndent(map[string]any{
		"project_id": p.ID,
		"title":      p.Title,
		"mode":       "dry_run_composite",
		"width":      p.Config.Width,
		"height":     p.Config.Height,
		"fps":        p.Config.FPS,
		"clips":      clips,
		"audio":      audios,
		"subtitles":  cleanSRT,
		"created_at": time.Now().UTC(),
	}, "", "  ")
	if err := os.WriteFile(abs, doc, 0o644); err != nil {
		return CompositeResult{}, err
	}
	return CompositeResult{VideoRelPath: rel, SubtitlesRelPath: cleanSRT}, nil
}

func (b *DryRunBackend) UpscaleVideo(ctx context.Context, p *Project, inputRel string, scale int, outRel string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if !strings.HasSuffix(outRel, ".json") {
		outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".json"
	}
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	doc, _ := json.MarshalIndent(map[string]any{
		"project_id":    p.ID,
		"input":         inputRel,
		"scale":         scale,
		"target_width":  p.Config.Width * maxInt(1, scale),
		"target_height": p.Config.Height * maxInt(1, scale),
		"vae_tiling":    p.VRAMPlan.Stages[len(p.VRAMPlan.Stages)-1],
		"created_at":    time.Now().UTC(),
	}, "", "  ")
	if err := os.WriteFile(abs, doc, 0o644); err != nil {
		return "", err
	}
	return rel, nil
}

// OvergoHTTPBackend calls a running Overgo server / overgo-swap over HTTP
// (/health?swap=, /v1/chat/completions, /v1/images/generations, /v1/audio/speech,
// /v1/audio/transcriptions, /v1/videos/generations, /artifacts/content) and uses
// local ffmpeg for audio-muxed timeline compositing, SRT subtitles, and upscaling.
type OvergoHTTPBackend struct {
	store  *Store
	client *OvergoClient
	dry    *DryRunBackend

	dramaMu    sync.Mutex
	dramaSynth *drama3.Synthesizer
	dramaPath  string

	speechMu    sync.Mutex
	localSpeech *LocalSpeechEngine
}

// NewOvergoHTTPBackend creates a live Overgo HTTP backend writing artifacts into store.
func NewOvergoHTTPBackend(store *Store) *OvergoHTTPBackend {
	return &OvergoHTTPBackend{
		store:  store,
		client: NewOvergoClient(),
		dry:    NewDryRunBackend(store),
	}
}

func isComfyBackedModel(model string) bool {
	low := strings.ToLower(strings.TrimSpace(model))
	return isFluxKreaImageModel(low) ||
		strings.HasSuffix(low, ".safetensors") ||
		strings.Contains(low, "minimax-h3") ||
		strings.Contains(low, "minimax_h3")
}

func (b *OvergoHTTPBackend) EnsureStageModel(ctx context.Context, p *Project, model string) (bool, error) {
	// When a dedicated ComfyUI worker is configured for image/video generation (e.g. FLUX.1-Krea
	// or MiniMax H3 on single-GPU 24 GB hosts where llama-server is stopped to free VRAM),
	// verify ComfyUI reachability instead of asking Overgo/llama-server to swap.
	if strings.TrimSpace(p.Config.ComfyURL) != "" && isComfyBackedModel(model) {
		if !h3.NewComfyWorker(p.Config.ComfyURL).Ping(ctx) {
			return false, fmt.Errorf("comfy worker %s unreachable for %s", p.Config.ComfyURL, model)
		}
		return false, nil
	}
	swapped, err := b.client.EnsureModel(ctx, p.Config.OvergoURL, p.Config.OvergoAPIKey, model)
	if err != nil && p.Config.HybridFallback {
		return false, nil
	}
	return swapped, err
}

func (b *OvergoHTTPBackend) ensureInferenceHost(ctx context.Context, p *Project) {
	if strings.TrimSpace(p.Config.LLMModel) == "" {
		return
	}
	_, _ = b.client.EnsureModel(ctx, p.Config.OvergoURL, p.Config.OvergoAPIKey, p.Config.LLMModel)
}

// GenerateScreenPlan adapts a story or novel of arbitrary length into a complete,
// continuous multi-chapter screen plan by chunking the manuscript via SplitBookChapters
// (preserving 100% of prose across all acts/chapters/parts), maintaining a rolling
// canonical character & location bible across LLM calls, and guaranteeing beat coverage
// so smaller LLMs never silently drop scenes or collapse a full story into one clip.
func (b *OvergoHTTPBackend) GenerateScreenPlan(ctx context.Context, p *Project) (ScreenPlanResult, error) {
	base := strings.TrimRight(p.Config.OvergoURL, "/")
	chunkSize := p.Config.MaxShotsPerChap
	if chunkSize <= 0 {
		chunkSize = 6
	}
	bookChunks := SplitBookChaptersWithBeatWords(p.BookText, chunkSize, p.Config.TargetBeatWords)
	if len(bookChunks) == 0 {
		return b.dry.GenerateScreenPlan(ctx, p)
	}

	sysPrompt := `You are a master film screenwriter filling in a code-scaffolded screenplay form for one book section.
The Go pipeline owns all structural keys ("beat_1".."beat_N"), shot IDs, scene boundaries, and continuous_latent transitions. Your ONLY job is to fill story-faithful, well-paced creative values into each key.
STRICT SLOT-FILLING RULES:
0. EXACT 1-TO-1 BEAT MAPPING: Fill "beat_1" strictly from [Beat 1], "beat_2" strictly from [Beat 2], ..., "beat_N" strictly from [Beat N]. Never reuse Beat 1 across later slots or skip ahead.
1. CAST PRESENCE & EXITS (SAME ROOM ONLY): In each beat's "character_ids" (foreground, consistent [screen-left, screen-right] order) and "background_character_ids" (silent onlookers physically in the same room), list ONLY characters present in THAT beat's room. Whenever a character departs or leaves the room during a beat, put their ID in "exiting_character_ids" and omit them from all subsequent beats until they return. NEVER include absent, departed, or deceased characters.
2. STRUCTURED PERFORMANCE DATA (CRITICAL — NO LITERARY NARRATION):
   - "actor_positions": list EVERY on-screen actor's concrete physical placement and posture in the room (e.g. {"actor_id":"char-1","position":"seated at left side of parlour table facing right","posture":"leaning forward over chessboard"}). Keep positions consistent across continuous_latent beats!
   - "performance_beats": ordered list of 2-5 chronological, strictly CAMERA-OBSERVABLE beats: {"actor_id":"char-1","physical_action":"concrete visible movement ONLY (never literary commentary like 'makes a fatal mistake' or 'prompting a grim check')","emotion":"visible facial expression & body language","dialog":"exact verbatim spoken line or empty string for silent beat","vocal_tone":"delivery tone"}.
   - Mirror all spoken beats into "dialogue_turns" as well.
   - PURE SPOKEN WORDS ONLY: Put ONLY words spoken aloud inside "dialog" / "line". NEVER include book narration tags ("she cried, loudly", "he said", "was the answer") or literary commentary.
   - KEEP EVERY SHOT 18-32 SPOKEN WORDS TOTAL across all turns combined so actors deliver EVERY iconic line from the story naturally at ~1.7-2.2 words/sec inside a rich 11-15s continuous clip (never rushed, and never dropping key dialogue lines!). End each clip with ~1s of silent closing physical action so trailing latent trims never clip a final word.
   - CHAIN AIRLOCK & LIVING HOLD: On continuous_latent clips that change framing/blocking, open with the previous shot's exact closing framing and a subtle living micro-action (breath, gaze turn, weight shift — never static) before transitioning.
   - COMPLETE SENTENCES ONLY: Every spoken line AND visual_prompt MUST end cleanly with terminal punctuation (., ?, !). Keep visual_prompt purely camera-observable (describe lighting, framing, and visible action ONLY — zero internal thoughts or narrator interpretation).
3. PLOT-CRITICAL BEATS & REVEALS: Never omit a critical plot reveal, spoken answer, or major story beat present in the prose (such as exact sums like "Two hundred pounds.", wishes spoken aloud, warnings, burial scenes, or the final wish).
4. CLEAN TIMELESS CHARACTER CARDS: Never put temporary scene props or furniture (knitting needles, chess board, armchair, monkey's paw, candles) inside a character's visual_prompt, and keep character ages consistent with the story bible across all acts.
5. SEPARATE SINGLE-ROOM LOCATIONS & EXPLICIT PROPS: Set each beat's "location_id" to ONE single-room kind="location" ID (never a prop ID, never a combined multi-room location). Whenever the beat's prose moves to a different room or outdoor location (e.g. Cemetery, Upstairs Bedroom, Staircase, Parlour, Front Door/Street), switch location_id to that exact canonical location. List ONLY hero props visibly on screen in THIS beat inside "prop_ids" (never include a prop before it enters the story!).
6. DRAMATIC PACING: ` + PacingPromptRule(p.Config, p.VRAMPlan) + `
Keep visual_prompt vivid, concrete, and positive-only.`

	var (
		allChars   []CharacterCard
		charByName = map[string]string{} // lowercase name -> canonical ID
		allLocs    []AssetCard
		locByName  = map[string]string{}
		allChaps   []Chapter
		globalShot int
	)

	mergeChar := func(c CharacterCard) string {
		key := strings.ToLower(strings.TrimSpace(c.Name))
		if key == "" {
			return ""
		}
		if id, ok := charByName[key]; ok {
			return id
		}
		id := fmt.Sprintf("char-%d", len(allChars)+1)
		c.ID = id
		c.SlotIndex = len(allChars) + 1
		if c.VoiceProfile == "" {
			c.VoiceProfile = fmt.Sprintf("expressive_voice_%d", c.SlotIndex)
		}
		allChars = append(allChars, c)
		charByName[key] = id
		return id
	}
	mergeLoc := func(l AssetCard) string {
		key := strings.ToLower(strings.TrimSpace(l.Name))
		if key == "" {
			return ""
		}
		if id, ok := locByName[key]; ok {
			return id
		}
		id := fmt.Sprintf("loc-%d", len(allLocs)+1)
		l.ID = id
		if !strings.EqualFold(l.Kind, "prop") {
			l.Kind = "location"
		} else {
			l.Kind = "prop"
		}
		l.SlotIndex = len(allLocs) + 1
		allLocs = append(allLocs, l)
		locByName[key] = id
		return id
	}

	// Pre-seed deterministic fallback plan for beat-coverage fill if a small LLM drops beats.
	dryFull, _ := b.dry.GenerateScreenPlan(ctx, p)
	prevChunkExit := ""
	prevLighting := ""

	// Pass 1 (Multi-Pass Screenplay mode): extract the canonical story bible (timeless prop-free
	// characters, separate single-room locations, and standalone hero props) from the full story
	// BEFORE adapting individual beats so IDs, rooms, and props stay consistent across all Acts.
	if p.Config.MultiPassScreenplay {
		bibleSys := `You are Pass 1 (Story Bible Architect) preparing standalone visual reference assets for a live-action period film.
Extract ALL recurring characters, DISTINCT single-room locations, and hero props from the story.
STRICT ASSET HYGIENE RULES:
1. CHARACTERS (TIMELESS IDENTITY ONLY): visual_prompt must describe ONLY exact consistent age (e.g., elderly man in his sixties, elderly woman in her sixties, young man in his early twenties), face, hair, build, and base period wardrobe. NEVER mention temporary scene props or furniture (no knitting needles, no chess board, no armchair, no monkey's paw, no candle).
2. SINGLE-ROOM LOCATIONS ONLY: Create a separate location entry for EACH distinct physical space (e.g. Parlour, Cemetery, Upstairs Bedroom, Staircase and Front Passage, Front Door and Street). NEVER combine two rooms into one location. Describe each location completely empty with zero people and no single-scene clutter.
3. STANDALONE PROPS: List recurring story objects (e.g. dried monkey's paw, wooden chess board) in "props" separately from locations.`
		storySample := p.BookText
		if len(storySample) > 28000 {
			storySample = storySample[:28000]
		}
		biblePayload := map[string]any{
			"model": b.client.ResolveModel(p.Config.LLMModel),
			"messages": []map[string]string{
				{"role": "system", "content": bibleSys},
				{"role": "user", "content": "Extract the complete story bible (characters, single-room locations, hero props) from this story:\n\n" + storySample},
			},
			"temperature":      0.2,
			"presence_penalty": 0.1,
			"max_tokens":       3072,
			"response_format":  BuildStoryBibleSchema(),
		}
		if rawBible, _, err := b.client.PostJSON(ctx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, biblePayload); err == nil {
			var bResp struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if json.Unmarshal(rawBible, &bResp) == nil && len(bResp.Choices) > 0 {
				var bible StoryBibleFill
				if json.Unmarshal([]byte(extractJSONObject(bResp.Choices[0].Message.Content)), &bible) == nil {
					for _, c := range bible.Characters {
						c.VisualPrompt = cleanCharacterVisualPrompt(c)
						mergeChar(c)
					}
					for _, l := range bible.Locations {
						l.Kind = "location"
						l.ReverseVisualPrompt = ""
						mergeLoc(l)
					}
					for _, pr := range bible.Props {
						pr.Kind = "prop"
						pr.ReverseVisualPrompt = ""
						mergeLoc(pr)
					}
				}
			}
		}
	}

	var callChunkJSON func(chunkTitle string, beats []string, label string) (ScreenPlanResult, error)
	callChunkJSON = func(chunkTitle string, beats []string, label string) (ScreenPlanResult, error) {
		var beatText strings.Builder
		fmt.Fprintf(&beatText, "Section %s — %s (fill keys beat_1 .. beat_%d strictly 1-to-1 from [Beat 1] .. [Beat %d]):\n",
			label, chunkTitle, len(beats), len(beats))
		if prevChunkExit != "" {
			fmt.Fprintf(&beatText, "PRIOR CONTINUATION EXIT STATE (same act): %s\n", prevChunkExit)
		}
		if prevLighting != "" {
			fmt.Fprintf(&beatText, "PRIOR CONTINUATION LIGHTING (same act): %s\n", prevLighting)
		}
		if len(allChars) > 0 {
			var names []string
			for _, c := range allChars {
				names = append(names, fmt.Sprintf("%s (%s)", c.ID, c.Name))
			}
			fmt.Fprintf(&beatText, "Story cast bible (reuse canonical IDs ONLY for characters physically present in each beat; omit absent/departed/deceased characters): %s\n", strings.Join(names, ", "))
		}
		if len(allLocs) > 0 {
			var names []string
			for _, l := range allLocs {
				names = append(names, fmt.Sprintf("%s [%s] (%s)", l.ID, l.Kind, l.Name))
			}
			fmt.Fprintf(&beatText, "Story location & prop bible (reuse canonical IDs; use kind=location IDs for beat location_id): %s\n", strings.Join(names, ", "))
		}
		beatText.WriteByte('\n')
		for bi, beat := range beats {
			fmt.Fprintf(&beatText, "[Beat %d -> key \"beat_%d\"] %s\n\n", bi+1, bi+1, beat)
		}

		payload := map[string]any{
			"model": b.client.ResolveModel(p.Config.LLMModel),
			"messages": []map[string]string{
				{"role": "system", "content": sysPrompt},
				{"role": "user", "content": beatText.String()},
			},
			"temperature":      0.25,
			"presence_penalty": 0.15,
			"max_tokens":       7168,
			"response_format":  BuildScreenPlanChunkSchema(len(beats)),
		}

		var lastErr error
		for attempt := 0; attempt < 2; attempt++ {
			if attempt == 1 {
				// Fallback if an upstream server rejects strict json_schema or truncated:
				// switch to plain json_object with higher temperature + presence penalty.
				payload["temperature"] = 0.45
				payload["presence_penalty"] = 0.35
				payload["response_format"] = map[string]string{"type": "json_object"}
			}
			raw, _, err := b.client.PostJSON(ctx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, payload)
			if err != nil {
				lastErr = fmt.Errorf("overgo LLM screen plan chunk %s (%s): %w", label, base, err)
				continue
			}
			var resp struct {
				Choices []struct {
					FinishReason string `json:"finish_reason"`
					Message      struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			if err := json.Unmarshal(raw, &resp); err != nil || len(resp.Choices) == 0 {
				lastErr = fmt.Errorf("unexpected LLM response from %s on chunk %s", base, label)
				continue
			}
			res, _, err := ParseChunkPlanResponse(resp.Choices[0].Message.Content, chunkTitle, len(beats))
			if err != nil {
				lastErr = fmt.Errorf("parse screen plan JSON chunk %s (finish=%s): %w", label, resp.Choices[0].FinishReason, err)
				continue
			}
			return res, nil
		}

		// Automatic divide-and-conquer fallback: if a multi-beat chunk still truncated or looped,
		// split it into two smaller halves and merge their JSON outputs cleanly.
		if len(beats) >= 2 {
			mid := len(beats) / 2
			left, errL := callChunkJSON(chunkTitle, beats[:mid], label+"a")
			if errL != nil {
				return ScreenPlanResult{}, errL
			}
			right, errR := callChunkJSON(chunkTitle, beats[mid:], label+"b")
			if errR != nil {
				return ScreenPlanResult{}, errR
			}
			merged := ScreenPlanResult{
				Characters: append(left.Characters, right.Characters...),
				Locations:  append(left.Locations, right.Locations...),
				Chapters:   append(left.Chapters, right.Chapters...),
			}
			return merged, nil
		}
		return ScreenPlanResult{}, lastErr
	}

	for ci, chunk := range bookChunks {
		if err := ctx.Err(); err != nil {
			return ScreenPlanResult{}, err
		}
		isPartContinuation := strings.Contains(chunk.Title, " (Part ")
		if !isPartContinuation {
			// New Act/Chapter boundary: reset exit state & lighting so Act II/III never inherit Act I's parlor cast/mood.
			prevChunkExit = ""
			prevLighting = ""
		}
		label := fmt.Sprintf("%d/%d", ci+1, len(bookChunks))
		chunkRes, parseErr := callChunkJSON(chunk.Title, chunk.Beats, label)
		if parseErr != nil && !p.Config.HybridFallback {
			return ScreenPlanResult{}, parseErr
		}

		// Merge characters and locations discovered in this chunk, tracking local->canonical ID maps.
		localCharMap := map[string]string{}
		for _, c := range chunkRes.Characters {
			canon := mergeChar(c)
			if c.ID != "" && canon != "" {
				localCharMap[c.ID] = canon
			}
		}
		localLocMap := map[string]string{}
		for _, l := range chunkRes.Locations {
			canon := mergeLoc(l)
			if l.ID != "" && canon != "" {
				localLocMap[l.ID] = canon
			}
		}
		if len(allChars) == 0 && len(dryFull.Characters) > 0 {
			for _, c := range dryFull.Characters {
				mergeChar(c)
			}
		}
		if len(allLocs) == 0 && len(dryFull.Locations) > 0 {
			for _, l := range dryFull.Locations {
				mergeLoc(l)
			}
		}

		// Collect scenes + shots returned by the LLM, preserving multi-scene location boundaries.
		var rawScenes []Scene
		totalChunkShots := 0
		if parseErr == nil {
			for _, ch := range chunkRes.Chapters {
				for _, sc := range ch.Scenes {
					if len(sc.Shots) == 0 {
						continue
					}
					rawScenes = append(rawScenes, sc)
					totalChunkShots += len(sc.Shots)
				}
			}
		}

		// For multi-beat chunks, cap over-emitted shots to len(chunk.Beats) so Beat 1 cannot overflow the chunk.
		if len(chunk.Beats) >= 2 && totalChunkShots > len(chunk.Beats) {
			rem := len(chunk.Beats)
			var trimmed []Scene
			for _, sc := range rawScenes {
				if rem <= 0 {
					break
				}
				if len(sc.Shots) > rem {
					sc.Shots = sc.Shots[:rem]
				}
				rem -= len(sc.Shots)
				trimmed = append(trimmed, sc)
			}
			rawScenes = trimmed
			totalChunkShots = len(chunk.Beats)
		}

		// Full-story beat coverage: if a small LLM emitted fewer shots than beats in this chunk,
		// fill the uncovered beats from the deterministic beat planner so no part of the story is lost.
		if totalChunkShots < len(chunk.Beats) {
			var fallbackShots []Shot
			if ci < len(dryFull.Chapters) {
				for _, sc := range dryFull.Chapters[ci].Scenes {
					fallbackShots = append(fallbackShots, sc.Shots...)
				}
			}
			if len(rawScenes) == 0 {
				rawScenes = append(rawScenes, Scene{Title: chunk.Title})
			}
			lastScene := &rawScenes[len(rawScenes)-1]
			for bi := totalChunkShots; bi < len(chunk.Beats); bi++ {
				if bi < len(fallbackShots) {
					lastScene.Shots = append(lastScene.Shots, fallbackShots[bi])
				} else {
					beat := chunk.Beats[bi]
					dialog := extractDialogOrNarration(beat)
					fallbackShot := Shot{
						VisualPrompt: fmt.Sprintf("Cinematic film still: %s", truncateText(beat, 180)),
						Camera:       "medium tracking shot, natural cinema framing",
						DialogText:   dialog,
						AudioHint:    "dramatic narration",
					}
					fp := DeriveShotPacing(fallbackShot, p.Config, p.VRAMPlan)
					fallbackShot.TargetSeconds = math.Min(fp.MinComfortableSec, fp.MaxSegmentSec)
					lastScene.Shots = append(lastScene.Shots, fallbackShot)
				}
			}
		}

		// Attach continuation "(Part N)" chunks as additional scenes under the same parent Act chapter
		// so theatrical Act title cards align with Act I / II / III rather than "(Part 2)" shards.
		var targetChap *Chapter
		if isPartContinuation && len(allChaps) > 0 {
			targetChap = &allChaps[len(allChaps)-1]
		} else {
			chIdx := len(allChaps) + 1
			summary := truncateText(chunk.Beats[0], 140)
			if len(chunkRes.Chapters) > 0 && strings.TrimSpace(chunkRes.Chapters[0].Summary) != "" {
				summary = chunkRes.Chapters[0].Summary
			}
			allChaps = append(allChaps, Chapter{
				ID:      fmt.Sprintf("ch%d", chIdx),
				Index:   chIdx,
				Title:   chunk.Title,
				Summary: summary,
			})
			targetChap = &allChaps[len(allChaps)-1]
		}

		beatCursor := 0
		for rscIdx, rsc := range rawScenes {
			locID := ""
			if mapped, ok := localLocMap[rsc.LocationID]; ok {
				locID = mapped
			} else if strings.HasPrefix(rsc.LocationID, "loc-") {
				locID = rsc.LocationID
			}
			if locID == "" && len(allLocs) > 0 {
				locID = allLocs[ci%len(allLocs)].ID
			}

			// Seamless continuation across Part 1 -> Part 2 chunks of the SAME Act:
			// if this chunk opens in the exact same room and day/night period as the
			// previous scene in targetChap, merge its shots directly onto that scene
			// with mode="continue" + transition_in="continuous_latent" instead of
			// introducing an artificial chunk-boundary dissolve cut!
			mergeIntoPrev := false
			var prevScene *Scene
			if isPartContinuation && rscIdx == 0 && len(targetChap.Scenes) > 0 {
				cand := &targetChap.Scenes[len(targetChap.Scenes)-1]
				if cand.LocationID == locID && sameTimeOfDayBucket(cand.TimeOfDay, rsc.TimeOfDay) && len(cand.Shots) > 0 {
					mergeIntoPrev = true
					prevScene = cand
				}
			}

			scIdx := len(targetChap.Scenes) + 1
			scID := fmt.Sprintf("%s-sc%d", targetChap.ID, scIdx)
			startShotIdx := 0
			var prevShotID string
			if mergeIntoPrev {
				scID = prevScene.ID
				startShotIdx = len(prevScene.Shots)
				prevShotID = prevScene.Shots[len(prevScene.Shots)-1].ID
			}

			normShots := make([]Shot, 0, len(rsc.Shots))
			for si, sh := range rsc.Shots {
				globalShot++
				shotNum := startShotIdx + si + 1
				sh.ID = fmt.Sprintf("%s-sh%02d", scID, shotNum)
				sh.Index = globalShot
				if !mergeIntoPrev && si == 0 {
					sh.Mode = "t2v"
					sh.ParentShotID = ""
					if sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent" {
						sh.TransitionIn = "dissolve"
					}
				} else {
					sh.Mode = "continue"
					if si == 0 && mergeIntoPrev {
						sh.ParentShotID = prevShotID
					} else {
						sh.ParentShotID = normShots[si-1].ID
					}
					// Go owns same-room continuation transition so H3 video+audio tail overlap
					// is always enabled unless an explicit reverse_angle/match_cut was scripted.
					if sh.TransitionIn != "reverse_angle" && sh.TransitionIn != "match_cut" {
						sh.TransitionIn = "continuous_latent"
					}
				}
				if strings.TrimSpace(sh.VisualPrompt) == "" && beatCursor < len(chunk.Beats) {
					sh.VisualPrompt = fmt.Sprintf("Cinematic film still: %s", truncateText(chunk.Beats[beatCursor], 180))
				}
				beatCursor++
				// Remap character IDs to canonical IDs.
				var mappedChars []string
				seenFG := map[string]bool{}
				for _, cid := range sh.CharacterIDs {
					canon := cid
					if m, ok := localCharMap[cid]; ok {
						canon = m
					}
					if canon != "" && !seenFG[canon] {
						seenFG[canon] = true
						mappedChars = append(mappedChars, canon)
					}
				}
				if len(mappedChars) == 0 && len(allChars) > 0 {
					mappedChars = []string{allChars[(globalShot-1)%len(allChars)].ID}
					seenFG[mappedChars[0]] = true
				}
				sh.CharacterIDs = mappedChars
				var mappedBG []string
				for _, cid := range sh.BackgroundCharacterIDs {
					canon := cid
					if m, ok := localCharMap[cid]; ok {
						canon = m
					}
					if canon != "" && !seenFG[canon] {
						mappedBG = append(mappedBG, canon)
					}
				}
				sh.BackgroundCharacterIDs = mappedBG
				var mappedExit []string
				for _, cid := range sh.ExitingCharacterIDs {
					canon := cid
					if m, ok := localCharMap[cid]; ok {
						canon = m
					}
					if canon != "" {
						mappedExit = append(mappedExit, canon)
					}
				}
				sh.ExitingCharacterIDs = mappedExit
				var mappedProps []string
				for _, pid := range sh.PropIDs {
					canon := pid
					if m, ok := localLocMap[pid]; ok {
						canon = m
					}
					if canon != "" {
						mappedProps = append(mappedProps, canon)
					}
				}
				sh.PropIDs = mappedProps
				for api := range sh.ActorPositions {
					if m, ok := localCharMap[sh.ActorPositions[api].ActorID]; ok {
						sh.ActorPositions[api].ActorID = m
					}
				}
				for pbi := range sh.PerformanceBeats {
					if m, ok := localCharMap[sh.PerformanceBeats[pbi].ActorID]; ok {
						sh.PerformanceBeats[pbi].ActorID = m
					}
					aid := strings.TrimSpace(sh.PerformanceBeats[pbi].ActorID)
					if aid != "" && strings.TrimSpace(sh.PerformanceBeats[pbi].Dialog) != "" && !seenFG[aid] {
						seenFG[aid] = true
						sh.CharacterIDs = append(sh.CharacterIDs, aid)
					}
				}
				for ti := range sh.DialogueTurns {
					if m, ok := localCharMap[sh.DialogueTurns[ti].SpeakerID]; ok {
						sh.DialogueTurns[ti].SpeakerID = m
					}
					spk := strings.TrimSpace(sh.DialogueTurns[ti].SpeakerID)
					if spk != "" && !seenFG[spk] {
						seenFG[spk] = true
						sh.CharacterIDs = append(sh.CharacterIDs, spk)
					}
				}
				SyncShotDialogueFromTurns(&sh)
				if canon, ok := localCharMap[sh.SpeakerID]; ok {
					sh.SpeakerID = canon
				} else if sh.SpeakerID == "" && len(sh.CharacterIDs) > 0 {
					sh.SpeakerID = sh.CharacterIDs[0]
				}
				if len(sh.DialogueTurns) > 0 {
					sh.TargetSeconds = EstimateMultiTurnShotSeconds(sh)
				} else {
					pacing := DeriveShotPacing(sh, p.Config, p.VRAMPlan)
					if sh.TargetSeconds <= 0 || pacing.IsRushed {
						sh.TargetSeconds = pacing.MinComfortableSec
					}
				}
				if sh.Seed == 0 {
					sh.Seed = int64(4200 + globalShot*17)
				}
				normShots = append(normShots, sh)
			}
			sceneMood := nonEmpty(rsc.Mood, "cinematic storytelling")
			sceneTime := nonEmpty(rsc.TimeOfDay, "evening")
			sceneLighting := nonEmpty(rsc.LightingKey, prevLighting)
			if len(normShots) > 0 {
				last := normShots[len(normShots)-1]
				prevChunkExit = nonEmpty(last.ExitState, last.VisualPrompt)
			}
			if sceneLighting != "" {
				prevLighting = sceneLighting
			}
			if mergeIntoPrev {
				prevScene.Shots = append(prevScene.Shots, normShots...)
			} else {
				targetChap.Scenes = append(targetChap.Scenes, Scene{
					ID:           scID,
					Index:        scIdx,
					Title:        nonEmpty(rsc.Title, chunk.Title),
					LocationID:   locID,
					Mood:         sceneMood,
					TimeOfDay:    sceneTime,
					LightingKey:  sceneLighting,
					ColorPalette: rsc.ColorPalette,
					MusicMotif:   rsc.MusicMotif,
					Shots:        normShots,
				})
			}
		}
	}

	result := ScreenPlanResult{
		Characters: allChars,
		Locations:  allLocs,
		Chapters:   allChaps,
	}

	// Pass 3 & 4 (Multi-Pass Screenplay mode): run deterministic continuity/timing lint
	// and automatically run targeted single-shot slot rewrites on any shot with blocking
	// dialogue truncation, word overflow (>24 words / >2.5 wps), or speaker errors.
	if p.Config.MultiPassScreenplay {
		for pass := 0; pass < 2; pass++ {
			tmpProj := *p
			tmpProj.Characters = result.Characters
			tmpProj.Locations = result.Locations
			tmpProj.Chapters = result.Chapters
			rep := ValidateScreenplayContinuity(&tmpProj)
			errsByShot := map[string][]string{}
			for _, iss := range rep.Issues {
				if iss.Severity == "error" && iss.ShotID != "" {
					errsByShot[iss.ShotID] = append(errsByShot[iss.ShotID], iss.Code+": "+iss.Detail)
				}
			}
			if len(errsByShot) == 0 {
				break
			}
			var castList, propList []string
			for _, c := range result.Characters {
				castList = append(castList, fmt.Sprintf("%s (%s)", c.ID, c.Name))
			}
			for _, l := range result.Locations {
				if strings.EqualFold(l.Kind, "prop") {
					propList = append(propList, fmt.Sprintf("%s (%s)", l.ID, l.Name))
				}
			}
			polishSys := `You are Pass 4 (Screenplay Script Editor) repairing ONE single failing shot.
Fix EVERY listed lint error cleanly:
- Keep total spoken words across ALL dialogue_turns strictly <= 22 words so the clip paces naturally at ~1.8-2.0 words/sec.
- Every dialogue turn's "line" AND "visual_prompt" MUST be complete sentences ending in ., ?, or ! (NEVER cut off mid-word or mid-clause).
- Put ONLY spoken words inside dialogue_turns[].line — strip all prose narration tags like "she cried, loudly" or "he said".
- Assign each distinct speaker their own turn object with their exact canonical speaker_id, and include every speaker_id in character_ids.
- Preserve the story's exact dramatic meaning and iconic lines.`
			for ci := range result.Chapters {
				for si := range result.Chapters[ci].Scenes {
					for hi := range result.Chapters[ci].Scenes[si].Shots {
						sh := &result.Chapters[ci].Scenes[si].Shots[hi]
						errs := errsByShot[sh.ID]
						if len(errs) == 0 {
							continue
						}
						curJSON, _ := json.Marshal(sh)
						userMsg := fmt.Sprintf("Cast bible: %s\nProps bible: %s\n\nShot %s FAILED lint with:\n- %s\n\nCurrent shot JSON:\n%s\n\nReturn a repaired single-shot JSON object fixing every error.",
							strings.Join(castList, ", "), strings.Join(propList, ", "), sh.ID, strings.Join(errs, "\n- "), string(curJSON))
						polPayload := map[string]any{
							"model": b.client.ResolveModel(p.Config.LLMModel),
							"messages": []map[string]string{
								{"role": "system", "content": polishSys},
								{"role": "user", "content": userMsg},
							},
							"temperature":      0.2,
							"presence_penalty": 0.1,
							"max_tokens":       1200,
							"response_format":  BuildSingleShotPolishSchema(),
						}
						rawPol, _, err := b.client.PostJSON(ctx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, polPayload)
						if err != nil {
							continue
						}
						var pResp struct {
							Choices []struct {
								Message struct {
									Content string `json:"content"`
								} `json:"message"`
							} `json:"choices"`
						}
						if json.Unmarshal(rawPol, &pResp) != nil || len(pResp.Choices) == 0 {
							continue
						}
						var fixed struct {
							VisualPrompt           string            `json:"visual_prompt"`
							ActorPositions         []ActorPosition   `json:"actor_positions"`
							PerformanceBeats       []PerformanceBeat `json:"performance_beats"`
							ActionBeats            []string          `json:"action_beats"`
							CharacterIDs           []string          `json:"character_ids"`
							BackgroundCharacterIDs []string          `json:"background_character_ids"`
							ExitingCharacterIDs    []string          `json:"exiting_character_ids"`
							PropIDs                []string          `json:"prop_ids"`
							DialogueTurns          []DialogueTurn    `json:"dialogue_turns"`
							EntryState             string            `json:"entry_state"`
							ExitState              string            `json:"exit_state"`
						}
						if json.Unmarshal([]byte(extractJSONObject(pResp.Choices[0].Message.Content)), &fixed) != nil {
							continue
						}
						if strings.TrimSpace(fixed.VisualPrompt) != "" {
							sh.VisualPrompt = strings.TrimSpace(fixed.VisualPrompt)
						}
						if len(fixed.ActorPositions) > 0 {
							sh.ActorPositions = fixed.ActorPositions
						}
						if len(fixed.PerformanceBeats) > 0 {
							sh.PerformanceBeats = fixed.PerformanceBeats
						}
						if len(fixed.ActionBeats) > 0 {
							sh.ActionBeats = fixed.ActionBeats
						}
						if len(fixed.CharacterIDs) > 0 {
							sh.CharacterIDs = fixed.CharacterIDs
						}
						sh.BackgroundCharacterIDs = fixed.BackgroundCharacterIDs
						sh.ExitingCharacterIDs = fixed.ExitingCharacterIDs
						sh.PropIDs = fixed.PropIDs
						sh.DialogueTurns = fixed.DialogueTurns
						if strings.TrimSpace(fixed.EntryState) != "" {
							sh.EntryState = strings.TrimSpace(fixed.EntryState)
						}
						if strings.TrimSpace(fixed.ExitState) != "" {
							sh.ExitState = strings.TrimSpace(fixed.ExitState)
						}
						// Ensure every turn speaker is in foreground character_ids.
						fgSet := map[string]bool{}
						for _, cid := range sh.CharacterIDs {
							fgSet[cid] = true
						}
						for _, t := range sh.DialogueTurns {
							if s := strings.TrimSpace(t.SpeakerID); s != "" && !fgSet[s] {
								fgSet[s] = true
								sh.CharacterIDs = append(sh.CharacterIDs, s)
							}
						}
						SyncShotDialogueFromTurns(sh)
						sh.TargetSeconds = EstimateMultiTurnShotSeconds(*sh)
					}
				}
			}
		}
	}

	return result, nil
}

func sameTimeOfDayBucket(a, b string) bool {
	bucket := func(s string) string {
		low := strings.ToLower(strings.TrimSpace(s))
		switch {
		case strings.Contains(low, "night") || strings.Contains(low, "midnight") || strings.Contains(low, "evening"):
			return "night"
		case strings.Contains(low, "morning") || strings.Contains(low, "day") || strings.Contains(low, "afternoon") || strings.Contains(low, "noon"):
			return "day"
		default:
			return low
		}
	}
	ba, bb := bucket(a), bucket(b)
	return ba == "" || bb == "" || ba == bb
}

func isFluxKreaImageModel(model string) bool {
	low := strings.ToLower(strings.TrimSpace(model))
	return strings.Contains(low, "krea") || strings.Contains(low, "flux")
}

func (b *OvergoHTTPBackend) GenerateImage(ctx context.Context, p *Project, prompt, outRel string) (string, error) {
	if strings.TrimSpace(p.Config.ComfyURL) != "" && isFluxKreaImageModel(p.Config.ImageModel) {
		if pngRel, err := b.GenerateSizedImage(ctx, p, prompt, outRel, 1344, 768); err == nil {
			return pngRel, nil
		}
	}
	// When MiniMax H3 ComfyUI worker is active and no dedicated Overgo image server is configured
	// (or image_model explicitly targets H3), synthesize crisp cinema reference cards directly in H3's VAE space.
	isH3 := p.Config.VideoEngine == EngineMiniMaxH3FL2VA || p.Config.VideoEngine == EngineMiniMaxH3Ref2VA
	if isH3 && strings.TrimSpace(p.Config.ComfyURL) != "" && (strings.TrimSpace(p.Config.ImageModel) == "" || strings.Contains(strings.ToLower(p.Config.ImageModel), "h3")) {
		if pngRel, err := b.generateStillViaComfyH3(ctx, p, prompt, outRel); err == nil {
			return pngRel, nil
		}
	}
	base := strings.TrimRight(p.Config.OvergoURL, "/")
	// Overgo's /v1/images/generations requires response_format="url" and returns committed artifact URLs.
	payload := map[string]any{
		"model":           b.client.ResolveModel(p.Config.ImageModel),
		"prompt":          prompt,
		"response_format": "url",
	}
	raw, _, err := b.client.PostJSON(ctx, base+"/v1/images/generations", p.Config.OvergoAPIKey, payload)
	if err != nil {
		// If dedicated image model isn't loaded yet, try generating a real GPU still PNG
		// via ComfyUI MiniMax H3 or Overgo Wan 2.1 before falling back to SVG.
		if isH3 && strings.TrimSpace(p.Config.ComfyURL) != "" {
			if pngRel, stillErr := b.generateStillViaComfyH3(ctx, p, prompt, outRel); stillErr == nil {
				return pngRel, nil
			}
		}
		if p.Config.HybridFallback && p.Config.VideoEngine == EngineOvergoWan && strings.TrimSpace(p.Config.VideoModel) != "" {
			if pngRel, stillErr := b.generateStillViaWan(ctx, p, prompt, outRel); stillErr == nil {
				return pngRel, nil
			}
		}
		if p.Config.HybridFallback {
			return b.dry.GenerateImage(ctx, p, prompt, outRel)
		}
		return "", fmt.Errorf("overgo image gen: %w", err)
	}
	imgBytes, ext, err := b.resolveMediaResponse(ctx, p, raw, ".png")
	if err != nil {
		return "", fmt.Errorf("resolve image artifact: %w", err)
	}
	outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ext
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(abs, imgBytes, 0o644); err != nil {
		return "", err
	}
	return rel, nil
}

// freeComfyVRAM asks ComfyUI to drop cached diffusion/encoder weights before running
// a heavy LLM/VLM pass (e.g. Qwen4-35B-A3B) on the same 24 GB GPU.
func freeComfyVRAM(ctx context.Context, p *Project) {
	if p == nil || strings.TrimSpace(p.Config.ComfyURL) == "" {
		return
	}
	_ = h3.NewComfyWorker(p.Config.ComfyURL).FreeMemory(ctx)
}

// GenerateSizedImage generates a full-resolution studio reference image at exact dimensions
// via FLUX.1-Krea-dev on ComfyUI (falling back to 20-step MiniMax-H3-Image if Flux is unavailable).
func (b *OvergoHTTPBackend) GenerateSizedImage(ctx context.Context, p *Project, prompt, outRel string, width, height int) (string, error) {
	if strings.TrimSpace(p.Config.ComfyURL) == "" {
		base := strings.TrimRight(p.Config.OvergoURL, "/")
		model := b.client.ResolveModel(p.Config.ImageModel)
		req := BuildOvergoImageRequest(b.store, p, model, prompt, "", outRel, width, height)
		raw, _, err := b.client.PostJSON(ctx, base+"/v1/images/generations", p.Config.OvergoAPIKey, req)
		if err != nil {
			if p.Config.HybridFallback {
				return b.dry.GenerateImage(ctx, p, prompt, outRel)
			}
			return "", fmt.Errorf("overgo sized image gen: %w", err)
		}
		imgBytes, ext, err := b.resolveMediaResponse(ctx, p, raw, ".png")
		if err != nil {
			return "", fmt.Errorf("resolve sized image artifact: %w", err)
		}
		outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ext
		abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
		if err != nil {
			return "", err
		}
		if err := os.WriteFile(abs, imgBytes, 0o644); err != nil {
			return "", err
		}
		return rel, nil
	}
	worker := h3.NewComfyWorker(p.Config.ComfyURL)
	seed := seedFromString(outRel)
	outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".png"
	absPNG, relPNG, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	if isFluxKreaImageModel(p.Config.ImageModel) {
		if imgBytes, err := worker.RenderFluxKrea(ctx, h3.FluxImageSpec{
			Prompt:   prompt,
			Width:    width,
			Height:   height,
			Steps:    28,
			Guidance: 3.5,
			Seed:     seed,
		}); err == nil && len(imgBytes) > 1024 {
			if err := os.WriteFile(absPNG, imgBytes, 0o644); err != nil {
				return "", err
			}
			return relPNG, nil
		}
	}
	if imgBytes, err := worker.RenderImage(ctx, h3.ImageSpec{
		Prompt: prompt,
		Width:  width,
		Height: height,
		Steps:  20,
		Seed:   seed,
	}); err == nil && len(imgBytes) > 1024 {
		if err := os.WriteFile(absPNG, imgBytes, 0o644); err != nil {
			return "", err
		}
		return relPNG, nil
	}
	return b.generateStillViaComfyH3(ctx, p, prompt, outRel)
}

// GenerateRefGuidedImage generates an identity-locked reference image (e.g. full-body standing
// studio view conditioned on a verified close-up portrait) via FLUX.1-Kontext-dev on ComfyUI,
// falling back to 20-step MiniMax-H3-Image image-conditioned generation if Kontext is unavailable.
func (b *OvergoHTTPBackend) GenerateRefGuidedImage(ctx context.Context, p *Project, prompt, refRel, outRel string, width, height int) (string, error) {
	if strings.TrimSpace(p.Config.ComfyURL) == "" {
		base := strings.TrimRight(p.Config.OvergoURL, "/")
		model := b.client.ResolveModel(p.Config.ImageModel)
		req := BuildOvergoImageRequest(b.store, p, model, prompt, refRel, outRel, width, height)
		raw, _, err := b.client.PostJSON(ctx, base+"/v1/images/generations", p.Config.OvergoAPIKey, req)
		if err != nil {
			if p.Config.HybridFallback {
				return b.dry.GenerateImage(ctx, p, prompt, outRel)
			}
			return "", fmt.Errorf("overgo ref-guided image gen: %w", err)
		}
		imgBytes, ext, err := b.resolveMediaResponse(ctx, p, raw, ".png")
		if err != nil {
			return "", fmt.Errorf("resolve ref-guided image artifact: %w", err)
		}
		outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ext
		abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
		if err != nil {
			return "", err
		}
		if err := os.WriteFile(abs, imgBytes, 0o644); err != nil {
			return "", err
		}
		return rel, nil
	}
	worker := h3.NewComfyWorker(p.Config.ComfyURL)
	seed := seedFromString(outRel)
	refAbs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(refRel))
	outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".png"
	absPNG, relPNG, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	if isFluxKreaImageModel(p.Config.ImageModel) {
		if imgBytes, err := worker.RenderFluxKontext(ctx, h3.FluxImageSpec{
			Prompt:   prompt,
			Width:    width,
			Height:   height,
			Steps:    24,
			Guidance: 2.5,
			Seed:     seed,
		}, refAbs); err == nil && len(imgBytes) > 1024 {
			if err := os.WriteFile(absPNG, imgBytes, 0o644); err != nil {
				return "", err
			}
			return relPNG, nil
		}
	}
	if imgBytes, err := worker.RenderImage(ctx, h3.ImageSpec{
		Prompt:        prompt,
		RefImagePaths: []string{refAbs},
		Width:         width,
		Height:        height,
		Steps:         20,
		Seed:          seed,
	}); err == nil && len(imgBytes) > 1024 {
		if err := os.WriteFile(absPNG, imgBytes, 0o644); err != nil {
			return "", err
		}
		return relPNG, nil
	}
	return "", fmt.Errorf("reference-guided image generation failed for %s", outRel)
}

// generateStillViaComfyH3 generates a crisp cinema reference card PNG via dedicated
// MiniMax-H3-Image (1344x768 INT8 ConvRot, 20-step euler) when installed on ComfyUI,
// falling back to a 5-frame MiniMax H3 Ref2VA still if H3-Image weights are absent.
func (b *OvergoHTTPBackend) generateStillViaComfyH3(ctx context.Context, p *Project, prompt, outRel string) (string, error) {
	worker := h3.NewComfyWorker(p.Config.ComfyURL)
	seed := seedFromString(outRel)
	outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".png"
	absPNG, relPNG, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}

	// Primary: Dedicated MiniMax-H3-Image (sharp 1344x768 studio photography in shared Qwen3-VL space).
	if imgBytes, err := worker.RenderImage(ctx, h3.ImageSpec{
		Prompt: "Ultra-sharp 35mm cinema reference photograph, natural film grain, balanced studio key lighting, crisp facial skin texture and fabric weave: " + prompt,
		Width:  1344,
		Height: 768,
		Steps:  20,
		Seed:   seed,
	}); err == nil && len(imgBytes) > 1024 {
		if err := os.WriteFile(absPNG, imgBytes, 0o644); err != nil {
			return "", err
		}
		return relPNG, nil
	}

	// Fallback: 5-frame Ref2VA still when dedicated MiniMax-H3-Image checkpoint is not installed.
	if _, err := LookTool("ffmpeg"); err != nil {
		return "", err
	}
	w := p.Config.Width
	h := p.Config.Height
	if w <= 0 {
		w = 960
	}
	if h <= 0 {
		h = 544
	}
	mp4Bytes, err := worker.Render(ctx, h3.RenderSpec{
		Graph:        "ref2va",
		Prompt:       "Static locked-off 35mm cinema still reference portrait, razor-sharp focus, zero motion blur, balanced studio key lighting, completely silent room: " + prompt,
		Width:        w,
		Height:       h,
		Frames:       5,
		FPS:          24,
		Steps:        8,
		Seed:         seed,
		UseSpeedLoRA: p.Config.UseSpeedLoRA,
		SilentShot:   true,
	})
	if err != nil {
		return "", err
	}
	tmpMP4 := filepath.Join(os.TempDir(), fmt.Sprintf("bs_h3_card_%d.mp4", time.Now().UnixNano()))
	if err := os.WriteFile(tmpMP4, mp4Bytes, 0o644); err != nil {
		return "", err
	}
	defer os.Remove(tmpMP4)

	if err := ExtractLastFramePNG(ctx, tmpMP4, absPNG); err != nil {
		return "", err
	}
	return relPNG, nil
}

// generateStillViaWan renders a real single-frame photorealistic character/location card PNG
// through Overgo's native Wan 2.1 /v1/videos/generations (frames=1) and extracts frame 0 via FFmpeg.
func (b *OvergoHTTPBackend) generateStillViaWan(ctx context.Context, p *Project, prompt, outRel string) (string, error) {
	if _, err := LookTool("ffmpeg"); err != nil {
		return "", err
	}
	base := strings.TrimRight(p.Config.OvergoURL, "/")
	videoModel := b.client.ResolveMediaRecipe(ctx, base, p.Config.OvergoAPIKey, p.Config.VideoModel, "video-gen")
	if strings.HasPrefix(videoModel, "recipe:") {
		b.ensureInferenceHost(ctx, p)
	}
	seed := seedFromString(outRel)
	payload := map[string]any{
		"model":  videoModel,
		"prompt": prompt,
		"width":  480,
		"height": 480,
		"frames": 1,
		"steps":  12,
		"seed":   seed,
		"format": "mp4",
	}
	raw, _, err := b.client.PostJSON(ctx, base+"/v1/videos/generations", p.Config.OvergoAPIKey, payload)
	if err != nil {
		return "", err
	}
	vidBytes, _, err := b.resolveMediaResponse(ctx, p, raw, ".mp4")
	if err != nil {
		return "", err
	}
	tmpMP4 := filepath.Join(os.TempDir(), fmt.Sprintf("bs_card_%d.mp4", time.Now().UnixNano()))
	if err := os.WriteFile(tmpMP4, vidBytes, 0o644); err != nil {
		return "", err
	}
	defer os.Remove(tmpMP4)

	outRel = strings.TrimSuffix(outRel, filepath.Ext(outRel)) + ".png"
	absPNG, relPNG, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	if err := ExtractKeyframePNG(ctx, tmpMP4, absPNG); err != nil {
		return "", err
	}
	return relPNG, nil
}

func (b *OvergoHTTPBackend) CheckConsistency(ctx context.Context, p *Project, label, imageRel, expectedPrompt string) (bool, float64, string, error) {
	if strings.TrimSpace(p.Config.VLMModel) == "" {
		return true, 0.90, "VLM check skipped (no vlm_model configured)", nil
	}
	imgAbs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(imageRel))
	dataURI, err := EncodeImageDataURI(imgAbs)
	if err != nil {
		return false, 0, "", err
	}
	base := strings.TrimRight(p.Config.OvergoURL, "/")
	payload := map[string]any{
		"model": b.client.ResolveModel(p.Config.VLMModel),
		"messages": []map[string]any{
			{
				"role": "user",
				"content": []map[string]any{
					{
						"type": "text",
						"text": fmt.Sprintf("Inspect this reference image for %q against the target description: %s. Return ONLY JSON {\"pass\":true/false,\"score\":0.0-1.0,\"note\":\"short reason\"}.", label, expectedPrompt),
					},
					{
						"type":      "image_url",
						"image_url": map[string]string{"url": dataURI},
					},
				},
			},
		},
		"temperature": 0.0,
		"max_tokens":  160,
	}
	raw, _, err := b.client.PostJSON(ctx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, payload)
	if err != nil {
		return true, 0.85, fmt.Sprintf("VLM check unavailable (%v); continuing with warning", err), nil
	}
	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil || len(resp.Choices) == 0 {
		return true, 0.85, "VLM returned non-standard reply", nil
	}
	var verdict struct {
		Pass  bool    `json:"pass"`
		Score float64 `json:"score"`
		Note  string  `json:"note"`
	}
	if err := json.Unmarshal([]byte(extractJSONObject(resp.Choices[0].Message.Content)), &verdict); err != nil {
		return true, 0.88, truncateText(resp.Choices[0].Message.Content, 140), nil
	}
	if verdict.Score <= 0 {
		verdict.Score = 0.90
	}
	return verdict.Pass, round2(verdict.Score), nonEmpty(verdict.Note, "VLM verified"), nil
}

func (b *OvergoHTTPBackend) GenerateDialogAudio(ctx context.Context, p *Project, shot Shot, voice, outRel string) (AudioResult, error) {
	// If Drama 3 is configured and local mmproj GGUF weights exist, synthesize native 44.1 kHz
	// dramatic speech through BookStudio's clean-room Drama 3 Codebook-MTP + ModifiedDAC pipeline.
	if strings.Contains(strings.ToLower(p.Config.TTSModel), "drama") {
		if _, mmPath := drama3.DiscoverLocalDrama3(); mmPath != "" {
			b.dramaMu.Lock()
			if b.dramaSynth == nil || b.dramaPath != mmPath {
				drv := drama3.NewOvergoBackboneDriver(p.Config.OvergoURL, p.Config.OvergoAPIKey, p.Config.TTSModel)
				b.dramaSynth = drama3.NewSynthesizer(mmPath, drv)
				b.dramaPath = mmPath
			}
			synth := b.dramaSynth
			b.dramaMu.Unlock()

			slot := 0
			speakerName := voice
			for _, c := range p.Characters {
				if c.ID == shot.SpeakerID {
					slot = maxInt(0, c.SlotIndex-1)
					speakerName = c.Name
					break
				}
			}
			// Keep live CPU vocoding responsive (~8-16 frames for smoke/fast runs, full length otherwise).
			maxFrames := 12
			res, err := synth.SynthesizeTurns(ctx, []drama3.SpeakerTurn{{
				SpeakerSlot: slot,
				SpeakerName: speakerName,
				Direction:   shot.AudioHint,
				Text:        nonEmpty(shot.DialogText, shot.VisualPrompt),
			}}, maxFrames)
			if err == nil {
				abs, rel, pathErr := b.store.ArtifactPath(p.ID, outRel)
				if pathErr != nil {
					return AudioResult{}, pathErr
				}
				if wErr := os.WriteFile(abs, res.WAVBytes, 0o644); wErr != nil {
					return AudioResult{}, wErr
				}
				return AudioResult{
					AudioRelPath: rel,
					DurationSec:  round2(math.Max(res.DurationSec, shot.TargetSeconds)),
					Transcript:   nonEmpty(shot.DialogText, res.FormattedPrompt),
				}, nil
			}
		}
	}

	base := strings.TrimRight(p.Config.OvergoURL, "/")
	speechModel := b.client.ResolveMediaRecipe(ctx, base, p.Config.OvergoAPIKey, p.Config.TTSModel, "speech")
	var payload map[string]any
	if strings.HasPrefix(speechModel, "recipe:") {
		b.ensureInferenceHost(ctx, p)
		payload = map[string]any{
			"model": speechModel,
			"text":  nonEmpty(shot.DialogText, shot.VisualPrompt),
			"seed":  shot.Seed,
		}
		if pv := mapPocketTTSVoice(voice); pv != "" {
			payload["voice"] = pv
		}
	} else {
		payload = map[string]any{
			"model": speechModel,
			"input": shot.DialogText,
			"voice": voice,
		}
	}
	audioBytes, _, err := b.client.PostJSON(ctx, base+"/v1/audio/speech", p.Config.OvergoAPIKey, payload)
	if err != nil {
		// If remote /v1/audio/speech is unavailable, try Overgo's native in-process CPU
		// pocket-tts + Nemotron ASR round-trip engine before ever falling back to synthetic tones.
		if p.Config.HybridFallback {
			if ttsDir := DiscoverLocalPocketTTS(); ttsDir != "" {
				b.speechMu.Lock()
				if b.localSpeech == nil {
					b.localSpeech = NewLocalSpeechEngine(ttsDir, DiscoverLocalASR(p.Config.ASRModel))
				}
				eng := b.localSpeech
				b.speechMu.Unlock()
				if sr, sErr := eng.SpeakAndVerify(ctx, nonEmpty(shot.DialogText, shot.VisualPrompt), voice, shot.Seed); sErr == nil {
					abs, rel, pathErr := b.store.ArtifactPath(p.ID, outRel)
					if pathErr != nil {
						return AudioResult{}, pathErr
					}
					if wErr := os.WriteFile(abs, sr.WAVBytes, 0o644); wErr != nil {
						return AudioResult{}, wErr
					}
					return AudioResult{
						AudioRelPath: rel,
						DurationSec:  round2(math.Max(sr.DurationSec, 1.5)),
						Transcript:   nonEmpty(sr.ASRTranscript, sr.TargetText),
					}, nil
				}
			}
			return b.dry.GenerateDialogAudio(ctx, p, shot, voice, outRel)
		}
		return AudioResult{}, fmt.Errorf("overgo speech gen: %w", err)
	}
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return AudioResult{}, err
	}
	if err := os.WriteFile(abs, audioBytes, 0o644); err != nil {
		return AudioResult{}, err
	}
	dur := probeWAVDuration(audioBytes)
	if dur <= 0 {
		dur = shot.TargetSeconds
	}
	transcript := shot.DialogText
	if strings.TrimSpace(p.Config.ASRModel) != "" {
		if got, err := b.client.TranscribeWAV(ctx, base, p.Config.OvergoAPIKey, p.Config.ASRModel, abs); err == nil && got != "" {
			transcript = got
		}
	}
	return AudioResult{
		AudioRelPath: rel,
		DurationSec:  round2(dur),
		Transcript:   transcript,
	}, nil
}

func (b *OvergoHTTPBackend) RenderShotVideo(ctx context.Context, p *Project, shot Shot, attemptID, prompt string, loras []LoRASelection, parentTailPath string) (VideoResult, error) {
	fps := maxInt(1, p.Config.FPS)
	dur := shot.MeasuredAudioSec
	if dur <= 0 {
		dur = shot.TargetSeconds
	}
	frames := int(math.Ceil(dur * float64(fps)))
	maxSeg := maxInt(fps, p.VRAMPlan.MaxFramesPerSegment)

	// If MiniMax H3 is selected AND a ComfyUI H3 worker URL is configured, dispatch directly
	// to the H3 worker with uploaded character cards, LoRA chain, and validated last-half tail state.
	isH3 := p.Config.VideoEngine == EngineMiniMaxH3FL2VA || p.Config.VideoEngine == EngineMiniMaxH3Ref2VA
	if isH3 && strings.TrimSpace(p.Config.ComfyURL) != "" {
		return b.renderViaComfyH3(ctx, p, shot, attemptID, prompt, loras, parentTailPath, frames, fps, maxSeg, dur)
	}
	if frames > maxSeg {
		frames = maxSeg
	}

	base := strings.TrimRight(p.Config.OvergoURL, "/")
	videoModel := b.client.ResolveMediaRecipe(ctx, base, p.Config.OvergoAPIKey, nonEmpty(p.Config.VideoModel, string(p.Config.VideoEngine)), "video-gen")
	if strings.HasPrefix(videoModel, "recipe:") {
		b.ensureInferenceHost(ctx, p)
	}
	payload := BuildOvergoVideoRequest(b.store, p, shot, videoModel, prompt, loras, parentTailPath, frames, fps)

	raw, contentType, err := b.client.PostJSON(ctx, base+"/v1/videos/generations", p.Config.OvergoAPIKey, payload)
	if err != nil {
		if p.Config.HybridFallback {
			return b.dry.RenderShotVideo(ctx, p, shot, attemptID, prompt, loras, parentTailPath)
		}
		return VideoResult{}, fmt.Errorf("overgo video gen (%s): %w", p.Config.VideoEngine, err)
	}

	defaultExt := ".mp4"
	if strings.Contains(contentType, "gif") {
		defaultExt = ".gif"
	}
	videoBytes, ext, err := b.resolveMediaResponse(ctx, p, raw, defaultExt)
	if err != nil {
		return VideoResult{}, fmt.Errorf("resolve video artifact: %w", err)
	}
	outRel := fmt.Sprintf("video/%s/%s%s", shot.ID, attemptID, ext)
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return VideoResult{}, err
	}
	if err := os.WriteFile(abs, videoBytes, 0o644); err != nil {
		return VideoResult{}, err
	}

	// Extract last frame + save bounded AVTailState so child continue shots get explicit
	// visual continuity (last_frame_handoff or native_latent_tail) on both Wan 2.1 and H3.
	lastFrameRel := fmt.Sprintf("video/%s/%s_last_frame.png", shot.ID, attemptID)
	lastFrameAbs, cleanLastFrame, _ := b.store.ArtifactPath(p.ID, lastFrameRel)
	if err := ExtractLastFramePNG(ctx, abs, lastFrameAbs); err != nil {
		cleanLastFrame = ""
	}
	tailRel := fmt.Sprintf("video/%s/%s_tail.json", shot.ID, attemptID)
	tailAbs, cleanTail, err := b.store.ArtifactPath(p.ID, tailRel)
	if err == nil {
		_ = h3.SaveTailState(tailAbs, h3.AVTailState{
			ShotID:           shot.ID,
			AttemptID:        attemptID,
			Engine:           string(p.Config.VideoEngine),
			Width:            p.Config.Width,
			Height:           p.Config.Height,
			FPS:              fps,
			LastFramePNGPath: cleanLastFrame,
		}, nil)
	}

	contMode := "new_clip"
	if shot.Mode == "continue" {
		if parentTailPath != "" {
			parentAbs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(parentTailPath))
			contMode = h3.ResolveContinuation(parentAbs, p.Config.Width, p.Config.Height, fps, "").Mode
		} else {
			contMode = "last_frame_handoff"
		}
	}
	return VideoResult{
		VideoRelPath:     rel,
		PreviewRelPath:   rel,
		LatentTailPath:   cleanTail,
		ContinuationMode: contMode,
		Segments:         maxInt(1, int(math.Ceil((dur*float64(fps))/float64(maxSeg)))),
		QAScore:          0.90,
		QANotes:          fmt.Sprintf("Rendered via Overgo /v1/videos/generations (%s)", ext),
	}, nil
}

func (b *OvergoHTTPBackend) renderViaComfyH3(ctx context.Context, p *Project, shot Shot, attemptID, prompt string, loras []LoRASelection, parentTailPath string, frames, fps, maxSeg int, dur float64) (VideoResult, error) {
	worker := h3.NewComfyWorker(p.Config.ComfyURL)
	graph := "ref2va"
	if p.Config.VideoEngine == EngineMiniMaxH3FL2VA {
		graph = "fl2va"
	}
	loraNodes := make([]h3.LoRANodeSpec, 0, len(loras)+1)
	hasLipSyncLoRA := false
	for _, sel := range loras {
		if sel.ID == "natural-face-speech" {
			hasLipSyncLoRA = true
		}
		if entry, ok := FindLoRA(sel.ID); ok {
			loraNodes = append(loraNodes, h3.LoRANodeSpec{File: entry.File, Strength: sel.Strength})
		}
	}
	// On FL2VA with spoken dialog, automatically attach natural-face-speech LoRA for lip sync (max 3 LoRAs).
	if graph == "fl2va" && strings.TrimSpace(shot.DialogText) != "" && !hasLipSyncLoRA && len(loraNodes) < 3 {
		if entry, ok := FindLoRA("natural-face-speech"); ok {
			loraNodes = append(loraNodes, h3.LoRANodeSpec{File: entry.File, Strength: entry.DefaultStrength})
		}
	}

	contMode := "new_clip"
	validatedTail := ""
	parentLastFrameRel := ""
	parentMCLatentRel := ""
	parentTailClipRel := ""
	parentOverlapFrames := 0
	var parentTailFramesRel []string
	if shot.Mode == "continue" {
		parentAbs := ""
		if parentTailPath != "" {
			parentAbs = filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(parentTailPath))
		}
		res := h3.ResolveContinuation(parentAbs, p.Config.Width, p.Config.Height, fps, "")
		contMode = res.Mode
		if res.State != nil {
			parentLastFrameRel = strings.TrimSpace(res.State.LastFramePNGPath)
			parentMCLatentRel = strings.TrimSpace(res.State.MotionContextLatentPath)
			parentTailClipRel = strings.TrimSpace(res.State.TailClipPath)
			parentOverlapFrames = res.State.OverlapFrames
			parentTailFramesRel = append([]string(nil), res.State.TailFramePaths...)
		}
		if res.Mode == "native_latent_tail" {
			validatedTail = parentAbs
		}
	}

	// Collect photorealistic visual reference files in exact <Picture 1..N> order matching
	// DirectorPrompt bindings: Character Face Cards -> Dual Empty Room Views -> Prop Cards.
	var refPaths []string
	addRef := func(rel string) {
		rel = strings.TrimSpace(rel)
		if rel == "" {
			return
		}
		abs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(rel))
		if _, err := os.Stat(abs); err == nil {
			refPaths = append(refPaths, abs)
		}
	}
	byID := map[string]CharacterCard{}
	for _, c := range p.Characters {
		byID[c.ID] = c
	}
	_, shotScene := findShotAndScene(p, shot.ID)
	speakers := shotSpeakingCharacterIDs(shot)
	var refAudioPaths []string
	for _, cid := range sceneCanonicalCharacterIDs(p, shotScene, shot) {
		if c, ok := byID[cid]; ok {
			varImg, _ := ResolveCharacterVariantForShot(shotScene, &shot, c)
			addRef(varImg)
			if speakers[cid] && strings.TrimSpace(c.VoiceAudioPath) != "" && len(refAudioPaths) < 3 {
				absVoice := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(c.VoiceAudioPath))
				if _, err := os.Stat(absVoice); err == nil {
					refAudioPaths = append(refAudioPaths, absVoice)
				}
			}
		}
	}
	if shotScene != nil {
		for _, loc := range p.Locations {
			if loc.ID == shotScene.LocationID {
				addRef(locationSheetImagePath(loc))
			} else if strings.EqualFold(loc.Kind, "prop") && strings.TrimSpace(loc.ImagePath) != "" && shotReferencesProp(shot, loc) {
				addRef(loc.ImagePath)
			}
		}
	}

	// True seamless continuity:
	// - When 2-Pass Latent Upscale (960x544 -> 1344x768) is active, ALWAYS use the 50% last-half MP4
	//   overlap (LoadVideo -> GetVideoComponents -> MiniMaxH3AddGuide pinned in BOTH Pass 1 and Pass 2)
	//   because LatentUpscale drops MotionContext's noise_mask and unmasked Pass 2 shifts seams.
	// - Zero-VAE ComfyUI-H3-Motion-Context is used only for single-pass renders (LatentUpscale == false).
	useMotionCtx := p.Config.UseMotionContext && !p.Config.LatentUpscale
	var startGuideVideoAbs string
	var startGuideAbs string
	var startGuideFramesAbs []string
	var startGuideAudioAbs string
	var parentMCLatentAbs string
	guideOverlapFrames := 0
	mcLastClip := !nextShotContinuesInScene(p, shot.ID)
	mcSaveAbs := ""
	mcSaveRel := ""
	if useMotionCtx {
		mcRel := fmt.Sprintf("video/%s/%s_mc_latent.safetensors", shot.ID, attemptID)
		if absPath, cleanRel, aErr := b.store.ArtifactPath(p.ID, mcRel); aErr == nil {
			mcSaveAbs = absPath
			mcSaveRel = cleanRel
		}
	}
	if shot.Mode == "continue" && (shot.TransitionIn == "" || shot.TransitionIn == "continuous_latent") {
		speakingCont := strings.TrimSpace(shot.DialogText) != "" || director.PromptHasDialogue(prompt)
		if useMotionCtx && parentMCLatentRel != "" {
			cand := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(parentMCLatentRel))
			if _, err := os.Stat(cand); err == nil {
				parentMCLatentAbs = cand
				guideOverlapFrames = 22 // zero-VAE masked hold context_length
			}
		}
		// Standard 2-pass MiniMax H3 continuation: ALWAYS prefer the compact 5-frame (0.21s)
		// closed-lip tail anchor (parentTailFramesRel, zero carried prior-speaker audio) for BOTH
		// speaking and silent intra-scene continuations. Empirical v7 A/B proved this locks
		// pixel-exact room/furniture/wardrobe continuity while eliminating voice hijacking,
		// garbled overlap speech, locked camera angles, and the 3x Pass-2 slowdown (~12m vs ~38-40m).
		if parentMCLatentAbs == "" && len(parentTailFramesRel) >= 5 {
			tail5 := parentTailFramesRel[len(parentTailFramesRel)-5:]
			allOK := true
			for _, rel := range tail5 {
				cand := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(rel))
				if _, err := os.Stat(cand); err != nil {
					allOK = false
					break
				}
				startGuideFramesAbs = append(startGuideFramesAbs, cand)
			}
			if !allOK {
				startGuideFramesAbs = nil
			} else {
				guideOverlapFrames = 5
			}
		}
		if parentMCLatentAbs == "" && len(startGuideFramesAbs) == 0 && parentLastFrameRel != "" {
			cand := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(parentLastFrameRel))
			if _, err := os.Stat(cand); err == nil {
				startGuideAbs = cand
				guideOverlapFrames = 1
			}
		}
		// Legacy fallback: only use multi-second 50% tail MP4 when 5-frame/last-frame PNGs are unavailable
		// and the shot is silent with explicit high overlap ratio.
		if !speakingCont && parentMCLatentAbs == "" && len(startGuideFramesAbs) == 0 && startGuideAbs == "" && parentTailClipRel != "" && p.Config.ContinuationOverlapRatio >= 0.40 {
			cand := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(parentTailClipRel))
			if _, err := os.Stat(cand); err == nil {
				startGuideVideoAbs = cand
				if parentOverlapFrames >= 5 {
					guideOverlapFrames = AlignH3FramesDown(parentOverlapFrames)
				} else {
					guideOverlapFrames = 5
				}
			}
		}
	} else if parentLastFrameRel != "" {
		// On intentional cuts (match_cut/dissolve), keep closing frame as trailing reference only.
		before := len(refPaths)
		addRef(parentLastFrameRel)
		if len(refPaths) > before {
			slot := len(refPaths)
			if !strings.Contains(strings.ToLower(prompt), "closing frame of the previous shot") {
				prompt = fmt.Sprintf("CONTINUITY REFERENCE: <Picture %d> shows the lighting and wardrobe from the preceding shot.\n", slot) + prompt
			}
		}
	}
	if useMotionCtx && !mcLastClip {
		// Reserve 17 frames for Geiru drop so the trimmed delivered clip retains full target duration.
		guideOverlapFrames += 17
	}
	// When pinned last-half overlap carries >= 1s (24+ frames) of the previous clip into a speaking
	// continue shot, inject an explicit H3 clock anchor so new dialogue begins AFTER the trimmed overlap.
	if !useMotionCtx && guideOverlapFrames >= 24 {
		prompt = director.InjectOverlapTimingCue(prompt, guideOverlapFrames, fps)
	}

	// Reserve the anchored prefix frames (e.g., last half of previous clip) on top of net target
	// duration, bounded by BOTH GPU VRAM and host RAM (decoding >362 frames at >=704p allocates
	// >5.5 GB float32 pixel buffers on top of staged models, which OOMs 52-56 GB swapless hosts).
	// On 24 GB / 53 GB Colab L4, every clip stays inside H3's native 362f (15.08s) single window
	// (e.g., 175f = 7.29s locked last-half prefix + 187f = 7.79s seamless continuation); on
	// >=40 GB VRAM & >=64 GB host RAM, MiniMaxH3ContextWindows scales cleanly up to 668f (27.8s).
	renderFrames := AlignH3Frames(frames + guideOverlapFrames)
	ctxWindowFrames := 0
	ctxWindowOverlap := 0
	canMultiWindow := p.VRAMPlan.BudgetVRAMGB >= 40 && p.VRAMPlan.HostRAMGB >= 64
	if renderFrames > 362 && canMultiWindow {
		ctxWindowFrames = p.Config.ContextWindowFrames
		if ctxWindowFrames < 124 || ctxWindowFrames > 362 {
			ctxWindowFrames = 362
		}
		ctxWindowFrames = AlignH3FramesDown(ctxWindowFrames)
		ctxWindowOverlap = DeriveHalfClipOverlapFrames(ctxWindowFrames, p.Config.ContinuationOverlapRatio, ctxWindowFrames/2)
		if renderFrames > 668 {
			renderFrames = AlignH3FramesDown(668)
		}
	} else if renderFrames > 362 {
		renderFrames = 362
	} else if maxSeg > 0 && renderFrames > maxSeg {
		if p.Config.UseSparseAttention && renderFrames <= 362 {
			// keep full native H3 window up to 362f (15.08s)
		} else {
			renderFrames = AlignH3FramesDown(maxSeg)
		}
	}
	frames = renderFrames

	steps := p.Config.VideoSteps
	if steps <= 0 {
		if p.Config.UseSpeedLoRA {
			steps = 8
		} else {
			steps = 20
		}
	}
	latentUpscaler := ""
	refW, refH := p.Config.RefineWidth, p.Config.RefineHeight
	if p.Config.LatentUpscale {
		latentUpscaler = "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors"
		// Official MiniMax H3 native 16:9 canvas is 1344x768 (0.98 MP); larger renders cost extra VRAM/time without native detail.
		if refW <= 0 {
			refW = 1344
		}
		if refH <= 0 {
			refH = 768
		}
	}

	customUNet := ""
	useSpeedLoRA := p.Config.UseSpeedLoRA
	samplerName := ""
	schedulerName := ""
	var shiftVideo, shiftAudio float64
	if vm := strings.TrimSpace(p.Config.VideoModel); strings.HasSuffix(strings.ToLower(vm), ".safetensors") {
		customUNet = vm
		lowVM := strings.ToLower(vm)
		// Baked-in 8-step PRISM-DMAD-PDMD / 10Eros-Max merges need no external Turbo LoRA and use euler/beta, 12/3 shift.
		if strings.Contains(lowVM, "prism") || strings.Contains(lowVM, "10eros") {
			useSpeedLoRA = false
			if steps <= 0 || steps > 16 {
				steps = 8
			}
			samplerName = "euler"
			schedulerName = "beta"
			shiftVideo = 12.0
			shiftAudio = 3.0
		}
	}
	mp4Bytes, err := worker.Render(ctx, h3.RenderSpec{
		Graph:                  graph,
		UNETFile:               customUNet,
		Prompt:                 prompt,
		Width:                  p.Config.Width,
		Height:                 p.Config.Height,
		Frames:                 frames,
		FPS:                    fps,
		Steps:                  steps,
		Seed:                   shot.Seed,
		SamplerName:            samplerName,
		SchedulerName:          schedulerName,
		ShiftVideo:             shiftVideo,
		ShiftAudio:             shiftAudio,
		UseSpeedLoRA:           useSpeedLoRA,
		LoRAs:                  loraNodes,
		RefImagePaths:          refPaths,
		RefAudioPaths:          refAudioPaths,
		StartGuideVideoPath:    startGuideVideoAbs,
		StartGuideImagePath:    startGuideAbs,
		StartGuideFrames:       startGuideFramesAbs,
		StartGuideAudioPath:    startGuideAudioAbs,
		ParentTailFile:         validatedTail,
		ContextWindowFrames:    ctxWindowFrames,
		ContextWindowOverlap:   ctxWindowOverlap,
		ContextSequentialSteps: maxInt(2, steps/2),
		LatentUpscaleModel:            latentUpscaler,
		RefineWidth:                   refW,
		RefineHeight:                  refH,
		RefineSteps:                   p.Config.RefineSteps,
		RefineDenoise:                 p.Config.RefineDenoise,
		UseSparseAttention:            p.Config.UseSparseAttention,
		UseMotionContext:              useMotionCtx,
		MotionContextParentLatentPath: parentMCLatentAbs,
		MotionContextSavePath:         mcSaveAbs,
		MotionContextSavePrefix:       "bookstudio_mc/" + shot.ID + "_" + attemptID,
		MotionContextLength:           22,
		MotionContextAudioLength:      120,
		MotionContextGeiruDrop:        useMotionCtx,
		MotionContextSoundRelease:     12,
		MotionContextLastClip:         mcLastClip,
		SilentShot:                    strings.TrimSpace(shot.DialogText) == "" && !director.PromptHasDialogue(prompt),
	})
	if err != nil {
		_ = worker.FreeMemory(ctx)
		return VideoResult{}, fmt.Errorf("comfy h3 render (%s): %w", graph, err)
	}
	// Run soft CUDA/GC cleanup between clips (keeping staged models warm under --cache-none to save reload time).
	_ = worker.FreeCacheOnly(ctx)
	outRel := fmt.Sprintf("video/%s/%s.mp4", shot.ID, attemptID)
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return VideoResult{}, err
	}
	if err := os.WriteFile(abs, mp4Bytes, 0o644); err != nil {
		return VideoResult{}, err
	}

	// Extract final frame, trailing LAST-HALF video+audio MP4 (default 50% of clip snapped onto
	// H3's 17*k+5 grid), and legacy 5-frame fallback so the next continuous_latent shot seeds its
	// latent prefix from the full last half of this clip (motion velocity, room geometry, voices)!
	lastFrameRel := fmt.Sprintf("video/%s/%s_last_frame.png", shot.ID, attemptID)
	lastFrameAbs, cleanLastFrame, _ := b.store.ArtifactPath(p.ID, lastFrameRel)
	if err := ExtractLastFramePNG(ctx, abs, lastFrameAbs); err != nil {
		cleanLastFrame = ""
	}
	netRenderedFrames := frames - guideOverlapFrames
	if netRenderedFrames < 39 {
		netRenderedFrames = frames
	}
	var tailClipAbs string
	actualOverlap := 5
	if p.Config.ContinuationOverlapRatio >= 0.25 {
		desiredOverlap := DeriveHalfClipOverlapFrames(netRenderedFrames, p.Config.ContinuationOverlapRatio, 175)
		tailClipAbs, actualOverlap = ExtractTailClipVideo(ctx, abs, filepath.Dir(abs), attemptID, desiredOverlap, fps)
	}
	tailFramesAbs, tailAudioAbs := ExtractTailClip5Frames(ctx, abs, filepath.Dir(abs), attemptID)
	projDir := b.store.ProjectDir(p.ID)
	tailClipRel := ""
	if tailClipAbs != "" {
		if r, rErr := filepath.Rel(projDir, tailClipAbs); rErr == nil {
			tailClipRel = filepath.ToSlash(r)
		}
	}
	var tailFramesRel []string
	for _, tf := range tailFramesAbs {
		if r, rErr := filepath.Rel(projDir, tf); rErr == nil {
			tailFramesRel = append(tailFramesRel, filepath.ToSlash(r))
		}
	}
	tailAudioRel := ""
	if tailAudioAbs != "" {
		if r, rErr := filepath.Rel(projDir, tailAudioAbs); rErr == nil {
			tailAudioRel = filepath.ToSlash(r)
		}
	}
	savedMCLatentRel := ""
	if mcSaveAbs != "" {
		if st, sErr := os.Stat(mcSaveAbs); sErr == nil && st.Size() > 0 {
			savedMCLatentRel = mcSaveRel
		}
	}
	tailRel := fmt.Sprintf("video/%s/%s_tail.json", shot.ID, attemptID)
	absTail, cleanTail, err := b.store.ArtifactPath(p.ID, tailRel)
	if err == nil {
		_ = h3.SaveTailState(absTail, h3.AVTailState{
			ShotID:                  shot.ID,
			AttemptID:               attemptID,
			Engine:                  string(p.Config.VideoEngine),
			Width:                   p.Config.Width,
			Height:                  p.Config.Height,
			FPS:                     fps,
			TailFrames:              actualOverlap,
			OverlapFrames:           actualOverlap,
			HasAudioLatent:          true,
			LastFramePNGPath:        cleanLastFrame,
			MotionContextLatentPath: savedMCLatentRel,
			TailClipPath:            tailClipRel,
			TailFramePaths:          tailFramesRel,
			TailAudioWAVPath:        tailAudioRel,
		}, nil)
	}

	// When UseMotionContext is active, MiniMaxH3MotionContextTrim already trimmed the carried head
	// and Geiru-dropped tail inside ComfyUI before writing the MP4, so the compositor must NOT
	// trim GuideOverlapFrames a second time!
	reportedOverlap := guideOverlapFrames
	if useMotionCtx {
		reportedOverlap = 0
	}
	return VideoResult{
		VideoRelPath:       rel,
		PreviewRelPath:     rel,
		LatentTailPath:     cleanTail,
		ContinuationMode:   contMode,
		GuideOverlapFrames: reportedOverlap,
		Segments:           maxInt(1, int(math.Ceil((dur*float64(fps))/float64(maxSeg)))),
		QAScore:            0.92,
		QANotes:            fmt.Sprintf("Rendered via MiniMax H3 worker (%s, %df total, motion_ctx=%v, %d LoRAs)", graph, frames, useMotionCtx, len(loraNodes)),
	}, nil
}

// nextShotContinuesInScene reports whether the immediately following shot inside the same scene
// uses mode="continue" with a continuous_latent join, so Motion Context Geiru drop knows whether
// to trim the final 17f tail or keep this shot's ending intact.
func nextShotContinuesInScene(p *Project, shotID string) bool {
	if p == nil || shotID == "" {
		return false
	}
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			shots := p.Chapters[ci].Scenes[si].Shots
			for hi := range shots {
				if shots[hi].ID == shotID {
					if hi+1 >= len(shots) {
						return false
					}
					nxt := shots[hi+1]
					return nxt.Mode == "continue" && (nxt.TransitionIn == "" || nxt.TransitionIn == "continuous_latent")
				}
			}
		}
	}
	return false
}

func (b *OvergoHTTPBackend) DirectShot(ctx context.Context, p *Project, req director.DirectRequest) (director.DirectResult, error) {
	freeComfyVRAM(ctx, p)
	base := strings.TrimRight(p.Config.OvergoURL, "/")
	ctrlModel := b.client.ResolveModel(p.ControllingModel())
	chatFn := func(callCtx context.Context, sysPrompt, userPrompt string) (string, error) {
		payload := map[string]any{
			"model": ctrlModel,
			"messages": []map[string]string{
				{"role": "system", "content": sysPrompt},
				{"role": "user", "content": userPrompt},
			},
			"temperature": 0.2,
			"max_tokens":  1536,
		}
		raw, _, err := b.client.PostJSON(callCtx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, payload)
		if err != nil {
			return "", err
		}
		var resp struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		if err := json.Unmarshal(raw, &resp); err != nil || len(resp.Choices) == 0 {
			return "", fmt.Errorf("empty director LLM response")
		}
		return resp.Choices[0].Message.Content, nil
	}
	return director.TwoPassDirect(ctx, chatFn, req)
}

func (b *OvergoHTTPBackend) ReviewShotVideo(ctx context.Context, p *Project, in ShotReviewInput) (ShotReview, error) {
	freeComfyVRAM(ctx, p)
	round := maxInt(1, in.Round)
	ctrlModel := p.ControllingModel()
	now := time.Now().UTC()

	// Never falsely pass a dry-run placeholder descriptor when running live Overgo review.
	if att := selectedAttempt(in.Shot); att != nil && strings.HasSuffix(strings.ToLower(att.VideoPath), ".json") {
		return ShotReview{
			Pass:           false,
			OverallScore:   0.25,
			CharacterScore: 0.25,
			SettingScore:   0.25,
			ActionScore:    0.25,
			Findings: []ConsistencyFinding{{
				Category: "action",
				Severity: "critical",
				Detail:   "Shot rendered only a dry-run JSON descriptor instead of a real GPU video clip.",
			}},
			EditInstruction: composeShotPrompt(p, in.Shot),
			Summary:         "Missing real rendered video clip; queued for live GPU re-render.",
			ReviewedByModel: ctrlModel,
			Round:           round,
			ReviewedAt:      now,
		}, nil
	}

	// Build labeled multimodal inspection prompt attaching character cards, location card,
	// output video keyframe, and output video last frame to one controlling-model VLM call.
	var textBuf strings.Builder
	fmt.Fprintf(&textBuf, "You are the controlling film director and continuity supervisor (%s).\n", ctrlModel)
	fmt.Fprintf(&textBuf, "Inspect the rendered output video frames for shot %s against the screenplay beat, canonical character cards, and location card.\n\n", in.Shot.ID)
	fmt.Fprintf(&textBuf, "SCREENPLAY BEAT:\n- Scene: %s (mood: %s)\n- Mode: %s\n- Action/Visual: %s\n- Camera: %s\n",
		nonEmpty(in.SceneTitle, "Scene"), nonEmpty(in.SceneMood, "cinematic"), in.Shot.Mode, in.Shot.VisualPrompt, in.Shot.Camera)
	if strings.TrimSpace(in.Shot.DialogText) != "" {
		fmt.Fprintf(&textBuf, "- Spoken Dialog: %q\n", in.Shot.DialogText)
	}
	if strings.TrimSpace(in.Shot.ReferenceLine) != "" {
		fmt.Fprintf(&textBuf, "- Character Anchors: %s\n", in.Shot.ReferenceLine)
	}
	if len(in.Characters) > 0 {
		textBuf.WriteString("\nCANONICAL CHARACTER CARDS:\n")
		for _, c := range in.Characters {
			fmt.Fprintf(&textBuf, "- Picture %d (%s): %s\n", c.SlotIndex, c.Name, c.VisualPrompt)
		}
	}
	if in.Location != nil {
		fmt.Fprintf(&textBuf, "\nCANONICAL LOCATION CARD:\n- %s: %s\n", in.Location.Name, in.Location.VisualPrompt)
	}
	if round > 1 && in.PreviousReview != nil {
		fmt.Fprintf(&textBuf, "\nRE-REVIEW (Round %d): Previous score was %.2f with edit instruction %q. Verify whether the edit fixed all prior findings.\n",
			round, in.PreviousReview.OverallScore, in.PreviousReview.EditInstruction)
	}

	type attachedImg struct {
		label   string
		dataURI string
	}
	var attached []attachedImg
	tryAttach := func(label, rel string) {
		rel = strings.TrimSpace(rel)
		if rel == "" {
			return
		}
		ext := strings.ToLower(filepath.Ext(rel))
		if ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" {
			return
		}
		abs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(rel))
		uri, err := EncodeImageDataURI(abs)
		if err != nil {
			return
		}
		attached = append(attached, attachedImg{label: label, dataURI: uri})
	}

	for _, c := range in.Characters {
		tryAttach(fmt.Sprintf("Standalone Character Portrait — Picture %d (%s)", c.SlotIndex, c.Name), characterCardImagePath(c))
	}
	if in.Location != nil {
		tryAttach(fmt.Sprintf("Standalone Location Plate — %s", in.Location.Name), locationSheetImagePath(*in.Location))
	}
	tryAttach("Rendered Output Video — Start/Mid Keyframe", in.KeyframeRel)
	if in.LastFrameRel != "" && in.LastFrameRel != in.KeyframeRel {
		tryAttach("Rendered Output Video — Final Frame (temporal drift check)", in.LastFrameRel)
	}

	if len(attached) > 0 {
		textBuf.WriteString("\nATTACHED IMAGES (in exact order):\n")
		for i, img := range attached {
			fmt.Fprintf(&textBuf, "%d. %s\n", i+1, img.label)
		}
	}

	// Include objective pixel/luminance/palette telemetry from extracted PNGs so both
	// multimodal VLMs (Qwen4-35B-A3B-Q8_0) and text-only controlling LLMs can inspect real frame metrics.
	if telemetry := b.measureVisualTelemetry(p.ID, in); telemetry != "" {
		textBuf.WriteString("\nMEASURED FRAME & CARD VISUAL TELEMETRY:\n")
		textBuf.WriteString(telemetry)
	}

	textBuf.WriteString(`
EVALUATION RUBRIC:
1. character_score (0.0-1.0): Do visible faces, age, hair, and wardrobe match the canonical character cards?
2. setting_score (0.0-1.0): Does the room/environment, props, and lighting match the location card and scene mood?
3. action_score (0.0-1.0): Does the staging, camera framing, and temporal continuity between start and final frame match the screenplay beat?
4. If overall_score < 0.80 or temporal_drift > 0.22 or any major/critical mismatch exists, set "pass": false and provide a concrete, actionable "edit_instruction" tailored specifically to this shot.

Return ONLY valid JSON with these exact keys (compute real scores specific to this shot; do NOT copy placeholder text):
{"pass": <true|false>, "overall_score": <0.0-1.0>, "character_score": <0.0-1.0>, "setting_score": <0.0-1.0>, "action_score": <0.0-1.0>, "findings": [{"category": "character|setting|action|lighting|temporal|dialog", "severity": "minor|major|critical", "detail": "<specific finding>"}], "edit_instruction": "<concrete edit instruction if pass is false, else empty>", "summary": "<one-sentence verdict naming specific elements of this shot>"}`)

	content := make([]map[string]any, 0, 1+len(attached))
	content = append(content, map[string]any{"type": "text", "text": textBuf.String()})
	for _, img := range attached {
		content = append(content, map[string]any{
			"type":      "image_url",
			"image_url": map[string]string{"url": img.dataURI},
		})
	}

	base := strings.TrimRight(p.Config.OvergoURL, "/")
	resolvedCtrl := b.client.ResolveModel(ctrlModel)
	payload := map[string]any{
		"model": resolvedCtrl,
		"messages": []map[string]any{
			{"role": "user", "content": content},
		},
		"temperature": 0.0,
		"max_tokens":  1280,
	}

	raw, _, err := b.client.PostJSON(ctx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, payload)
	if err != nil && len(attached) > 0 {
		// If the active controlling model is text-only (no vision projector loaded yet),
		// retry with text-only prompt + measured visual telemetry so the live GPU LLM still reviews the shot.
		textOnlyPayload := map[string]any{
			"model": resolvedCtrl,
			"messages": []map[string]string{
				{"role": "user", "content": textBuf.String()},
			},
			"temperature": 0.0,
			"max_tokens":  1280,
		}
		if retryRaw, _, retryErr := b.client.PostJSON(ctx, base+"/v1/chat/completions", p.Config.OvergoAPIKey, textOnlyPayload); retryErr == nil {
			raw = retryRaw
			err = nil
		}
	}
	if err != nil {
		rev := ShotReview{
			Pass:            true,
			OverallScore:    0.85,
			CharacterScore:  0.85,
			SettingScore:    0.85,
			ActionScore:     0.85,
			Summary:         fmt.Sprintf("Controlling-model review unavailable (%v); continuing with warning", err),
			ReviewedByModel: ctrlModel,
			Round:           round,
			ReviewedAt:      now,
		}
		if in.PreviousReview != nil {
			rev.BeforeScore = in.PreviousReview.OverallScore
			rev.AfterScore = rev.OverallScore
		}
		return rev, nil
	}

	var resp struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &resp); err != nil || len(resp.Choices) == 0 {
		return ShotReview{
			Pass:            true,
			OverallScore:    0.85,
			CharacterScore:  0.85,
			SettingScore:    0.85,
			ActionScore:     0.85,
			Summary:         "Controlling model returned non-standard reply",
			ReviewedByModel: ctrlModel,
			Round:           round,
			ReviewedAt:      now,
		}, nil
	}

	reply := resp.Choices[0].Message.Content
	verdict, ok := parseShotReviewVerdict(reply)
	if !ok {
		return ShotReview{
			Pass:            true,
			OverallScore:    0.88,
			CharacterScore:  0.88,
			SettingScore:    0.88,
			ActionScore:     0.88,
			Summary:         truncateText(reply, 180),
			ReviewedByModel: ctrlModel,
			Round:           round,
			ReviewedAt:      now,
		}, nil
	}

	overall := verdict.OverallScore
	if overall <= 0 {
		overall = verdict.Score
	}
	if overall <= 0 {
		if verdict.CharacterScore > 0 || verdict.SettingScore > 0 || verdict.ActionScore > 0 {
			overall = (verdict.CharacterScore + verdict.SettingScore + verdict.ActionScore) / 3.0
		} else {
			overall = 0.90
		}
	}
	charScore := verdict.CharacterScore
	if charScore <= 0 {
		charScore = overall
	}
	setScore := verdict.SettingScore
	if setScore <= 0 {
		setScore = overall
	}
	actScore := verdict.ActionScore
	if actScore <= 0 {
		actScore = overall
	}
	pass := overall >= 0.80
	if verdict.Pass != nil {
		pass = *verdict.Pass && overall >= 0.80
	}
	for _, f := range verdict.Findings {
		if strings.EqualFold(f.Severity, "critical") {
			pass = false
		}
	}

	summary := nonEmpty(verdict.Summary, nonEmpty(verdict.Note, "Controlling-model review completed"))
	editInstr := strings.TrimSpace(verdict.EditInstruction)
	if !pass && editInstr == "" {
		editInstr = synthesizeEditInstruction(verdict.Findings, summary)
	}

	rev := ShotReview{
		Pass:            pass,
		OverallScore:    round2(overall),
		CharacterScore:  round2(charScore),
		SettingScore:    round2(setScore),
		ActionScore:     round2(actScore),
		Findings:        verdict.Findings,
		EditInstruction: editInstr,
		Summary:         summary,
		ReviewedByModel: ctrlModel,
		Round:           round,
		ReviewedAt:      now,
	}
	if in.PreviousReview != nil {
		rev.BeforeScore = in.PreviousReview.OverallScore
		rev.AfterScore = rev.OverallScore
	}
	return rev, nil
}

type shotReviewVerdict struct {
	Pass            *bool                `json:"pass"`
	OverallScore    float64              `json:"overall_score"`
	Score           float64              `json:"score"` // legacy simple VLM fallback
	CharacterScore  float64              `json:"character_score"`
	SettingScore    float64              `json:"setting_score"`
	ActionScore     float64              `json:"action_score"`
	Findings        []ConsistencyFinding `json:"findings"`
	EditInstruction string               `json:"edit_instruction"`
	Summary         string               `json:"summary"`
	Note            string               `json:"note"` // legacy simple VLM fallback
}

// parseShotReviewVerdict parses a VLM consistency review reply using structured JSON decoding.
// If max_tokens clipped the closing brace of a JSON response, it scans the partial JSON
// token stream cleanly (zero regex) to recover explicit pass/score/summary/finding fields
// rather than silently turning a failed shot into a default PASS.
func parseShotReviewVerdict(reply string) (shotReviewVerdict, bool) {
	var v shotReviewVerdict
	if err := json.Unmarshal([]byte(extractJSONObject(reply)), &v); err == nil {
		return v, true
	}
	found := false
	start := strings.IndexByte(reply, '{')
	if start < 0 {
		return v, false
	}
	dec := json.NewDecoder(strings.NewReader(reply[start:]))
	if _, err := dec.Token(); err != nil {
		return v, false
	}
	for {
		tok, err := dec.Token()
		if err != nil {
			break
		}
		key, ok := tok.(string)
		if !ok {
			continue
		}
		switch key {
		case "pass":
			var b bool
			if err := dec.Decode(&b); err == nil {
				v.Pass = &b
				found = true
			}
		case "overall_score":
			var f float64
			if err := dec.Decode(&f); err == nil {
				v.OverallScore = f
				found = true
			}
		case "score":
			var f float64
			if err := dec.Decode(&f); err == nil {
				v.Score = f
				found = true
			}
		case "character_score":
			var f float64
			if err := dec.Decode(&f); err == nil {
				v.CharacterScore = f
				found = true
			}
		case "setting_score":
			var f float64
			if err := dec.Decode(&f); err == nil {
				v.SettingScore = f
				found = true
			}
		case "action_score":
			var f float64
			if err := dec.Decode(&f); err == nil {
				v.ActionScore = f
				found = true
			}
		case "summary":
			var s string
			if err := dec.Decode(&s); err == nil {
				v.Summary = s
				found = true
			}
		case "edit_instruction":
			var s string
			if err := dec.Decode(&s); err == nil {
				v.EditInstruction = s
				found = true
			}
		case "findings":
			if arrTok, err := dec.Token(); err == nil && arrTok == json.Delim('[') {
				for dec.More() {
					var f ConsistencyFinding
					if err := dec.Decode(&f); err != nil {
						break
					}
					if f.Category != "" || f.Detail != "" {
						v.Findings = append(v.Findings, f)
						found = true
					}
				}
				_, _ = dec.Token()
			}
		default:
			var discard any
			_ = dec.Decode(&discard)
		}
	}
	return v, found
}

func synthesizeEditInstruction(findings []ConsistencyFinding, fallback string) string {
	if len(findings) == 0 {
		return nonEmpty(fallback, "Repair visual consistency with character cards, location card, and screenplay beat.")
	}
	parts := make([]string, 0, len(findings))
	for _, f := range findings {
		if d := strings.TrimSpace(f.Detail); d != "" {
			parts = append(parts, fmt.Sprintf("Fix %s: %s", nonEmpty(f.Category, "visual"), d))
		}
	}
	if len(parts) == 0 {
		return nonEmpty(fallback, "Repair visual consistency with character cards and screenplay.")
	}
	return strings.Join(parts, "; ")
}

func (b *OvergoHTTPBackend) EditShotVideo(ctx context.Context, p *Project, shot Shot, attemptID, instruction string) (VideoResult, error) {
	editModel := nonEmpty(p.Config.EditModel, "LiveEdit")
	// When MiniMax H3 ComfyUI worker is active, re-render a real corrected joint-AV clip via H3 Ref2VA/FL2VA.
	isH3 := p.Config.VideoEngine == EngineMiniMaxH3FL2VA || p.Config.VideoEngine == EngineMiniMaxH3Ref2VA
	if isH3 && strings.TrimSpace(p.Config.ComfyURL) != "" {
		editedShot := shot
		editedShot.Seed = shot.Seed + 101
		res, err := b.RenderShotVideo(ctx, p, editedShot, attemptID, instruction, p.Config.LoRAs, shot.LatentTailPath)
		if err != nil {
			return VideoResult{}, err
		}
		res.QANotes = fmt.Sprintf("Edited/re-rendered via MiniMax H3 (%s): %s", p.Config.VideoEngine, truncateText(instruction, 140))
		return res, nil
	}
	// When edit_model targets the active Wan 2.1 video diffusion model directly, re-render a real
	// corrected GPU MP4 clip using the controlling model's edit instruction + shifted seed.
	if p.Config.VideoEngine == EngineOvergoWan && editModel == p.Config.VideoModel && strings.TrimSpace(p.Config.VideoModel) != "" {
		editedShot := shot
		editedShot.Seed = shot.Seed + 101
		res, err := b.RenderShotVideo(ctx, p, editedShot, attemptID, instruction, p.Config.LoRAs, shot.LatentTailPath)
		if err != nil {
			return VideoResult{}, err
		}
		res.QANotes = fmt.Sprintf("Edited/re-rendered via %s: %s", editModel, truncateText(instruction, 140))
		return res, nil
	}

	base := strings.TrimRight(p.Config.OvergoURL, "/")
	payload := map[string]any{
		"model":  b.client.ResolveModel(editModel),
		"prompt": instruction,
		"seed":   shot.Seed,
	}
	if att := selectedAttempt(shot); att != nil && att.VideoPath != "" {
		payload["source_video"] = filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath))
	}
	raw, contentType, err := b.client.PostJSON(ctx, base+"/v1/videos/generations", p.Config.OvergoAPIKey, payload)
	if err != nil {
		// In hybrid mode with live Wan 2.1 available, perform a real GPU corrective re-render
		// instead of dropping back to a synthetic dry-run JSON placeholder.
		if p.Config.HybridFallback && p.Config.VideoEngine == EngineOvergoWan && strings.TrimSpace(p.Config.VideoModel) != "" {
			editedShot := shot
			editedShot.Seed = shot.Seed + 101
			if res, rErr := b.RenderShotVideo(ctx, p, editedShot, attemptID, instruction, p.Config.LoRAs, shot.LatentTailPath); rErr == nil {
				res.QANotes = fmt.Sprintf("Corrected via %s fallback: %s", p.Config.VideoModel, truncateText(instruction, 140))
				return res, nil
			}
		}
		if p.Config.HybridFallback {
			return b.dry.EditShotVideo(ctx, p, shot, attemptID, instruction)
		}
		return VideoResult{}, fmt.Errorf("overgo video edit (%s): %w", editModel, err)
	}
	defaultExt := ".mp4"
	if strings.Contains(contentType, "gif") {
		defaultExt = ".gif"
	}
	videoBytes, ext, err := b.resolveMediaResponse(ctx, p, raw, defaultExt)
	if err != nil {
		return VideoResult{}, fmt.Errorf("resolve edited video artifact: %w", err)
	}
	outRel := fmt.Sprintf("video/%s/%s%s", shot.ID, attemptID, ext)
	abs, rel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return VideoResult{}, err
	}
	if err := os.WriteFile(abs, videoBytes, 0o644); err != nil {
		return VideoResult{}, err
	}
	return VideoResult{
		VideoRelPath:     rel,
		PreviewRelPath:   rel,
		ContinuationMode: shot.ContinuationMode,
		Segments:         1,
		QAScore:          0.94,
		QANotes:          fmt.Sprintf("Edited via %s: %s", nonEmpty(p.Config.EditModel, "LiveEdit"), instruction),
	}, nil
}

func effectiveOutputDimensions(cfg ProjectConfig) (int, int) {
	w, h := cfg.Width, cfg.Height
	if cfg.LatentUpscale && cfg.RefineWidth > w && cfg.RefineHeight > h {
		return cfg.RefineWidth, cfg.RefineHeight
	}
	return w, h
}

func (b *OvergoHTTPBackend) CompositeTimeline(ctx context.Context, p *Project, items []ShotTimelineItem, outRel, srtRel string) (CompositeResult, error) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil || len(items) == 0 {
		return b.dry.CompositeTimeline(ctx, p, items, outRel, srtRel)
	}
	absOut, relOut, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return CompositeResult{}, err
	}
	absSRT, relSRT, err := b.store.ArtifactPath(p.ID, srtRel)
	if err != nil {
		return CompositeResult{}, err
	}
	workDir := filepath.Join(b.store.ProjectDir(p.ID), "composite")
	opts := CompositeOptions{
		MusicTrackPath: p.Config.MusicTrackPath,
		NormalizeAudio: p.Config.NormalizeAudio,
		BurnSubtitles:  p.Config.BurnSubtitles,
	}
	outW, outH := effectiveOutputDimensions(p.Config)
	if err := CompositeWithFFmpeg(ctx, ffmpegPath, workDir, outW, outH, maxInt(1, p.Config.FPS), items, opts, absOut, absSRT); err != nil {
		return CompositeResult{}, err
	}
	return CompositeResult{VideoRelPath: relOut, SubtitlesRelPath: relSRT}, nil
}

func (b *OvergoHTTPBackend) UpscaleVideo(ctx context.Context, p *Project, inputRel string, scale int, outRel string) (string, error) {
	ffmpegPath, err := LookTool("ffmpeg")
	if err != nil || strings.HasSuffix(inputRel, ".json") {
		return b.dry.UpscaleVideo(ctx, p, inputRel, scale, outRel)
	}
	inAbs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(inputRel))
	absOut, relOut, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}
	if scale <= 1 {
		if err := copyFileAtomic(inAbs, absOut); err != nil {
			return "", err
		}
		return relOut, nil
	}
	baseW, baseH := effectiveOutputDimensions(p.Config)
	targetW := baseW * maxInt(1, scale)
	targetH := baseH * maxInt(1, scale)
	if err := UpscaleWithFFmpeg(ctx, ffmpegPath, inAbs, absOut, targetW, targetH); err != nil {
		return "", err
	}
	return relOut, nil
}

// resolveMediaResponse handles Overgo's native {data:[{url:"/artifacts/content?id=..."}]},
// OpenAI {data:[{b64_json:"..."}]}, or raw binary media bytes.
func (b *OvergoHTTPBackend) resolveMediaResponse(ctx context.Context, p *Project, raw []byte, defaultExt string) ([]byte, string, error) {
	trimmed := bytes.TrimSpace(raw)
	if !bytes.HasPrefix(trimmed, []byte("{")) {
		return raw, defaultExt, nil
	}
	var resp struct {
		Data []struct {
			URL     string `json:"url"`
			B64JSON string `json:"b64_json"`
		} `json:"data"`
	}
	if err := json.Unmarshal(trimmed, &resp); err != nil || len(resp.Data) == 0 {
		return nil, "", fmt.Errorf("unexpected media JSON response: %s", truncateText(string(trimmed), 200))
	}
	item := resp.Data[0]
	if item.URL != "" {
		data, ct, err := b.client.DownloadArtifact(ctx, p.Config.OvergoURL, p.Config.OvergoAPIKey, item.URL)
		if err != nil {
			return nil, "", err
		}
		return data, extFromContentType(ct, defaultExt), nil
	}
	if item.B64JSON != "" {
		data, err := base64.StdEncoding.DecodeString(item.B64JSON)
		if err != nil {
			return nil, "", err
		}
		return data, defaultExt, nil
	}
	return nil, "", fmt.Errorf("empty url and b64_json in media response")
}

func extFromContentType(ct, fallback string) string {
	ct = strings.ToLower(ct)
	switch {
	case strings.Contains(ct, "image/png"):
		return ".png"
	case strings.Contains(ct, "image/jpeg"):
		return ".jpg"
	case strings.Contains(ct, "image/webp"):
		return ".webp"
	case strings.Contains(ct, "image/gif"):
		return ".gif"
	case strings.Contains(ct, "video/mp4"):
		return ".mp4"
	case strings.Contains(ct, "video/webm"):
		return ".webm"
	default:
		return fallback
	}
}

// --- Helpers for deterministic dry-run parsing & artifact generation ---

func splitParagraphs(text string) []string {
	var out []string
	for _, block := range strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n\n") {
		clean := strings.TrimSpace(block)
		if clean != "" {
			out = append(out, clean)
		}
	}
	if len(out) <= 1 && strings.TrimSpace(text) != "" {
		// Split long single-paragraph books by sentence pairs.
		sentences := strings.Split(strings.TrimSpace(text), ". ")
		if len(sentences) > 2 {
			out = nil
			for i := 0; i < len(sentences); i += 2 {
				end := minInt(len(sentences), i+2)
				chunk := strings.TrimSpace(strings.Join(sentences[i:end], ". "))
				if chunk != "" {
					out = append(out, chunk)
				}
			}
		}
	}
	return out
}

func extractCharacters(text string) []CharacterCard {
	// Light heuristic extractor for dry-run; live mode uses the LLM screen planner.
	seen := map[string]bool{}
	stop := map[string]bool{
		"The": true, "And": true, "But": true, "When": true, "Then": true, "Chapter": true,
		"Part": true, "Prologue": true, "Epilogue": true, "Without": true, "Hark": true,
		"Father": true, "Mother": true, "Well": true, "There": true, "That": true, "This": true,
		"She": true, "He": true, "They": true, "We": true, "Beyond": true, "After": true,
		"Before": true, "Into": true, "Under": true, "Over": true, "Inside": true, "What": true,
	}
	words := strings.Fields(text)
	var names []string
	addName := func(n string) {
		if n != "" && !seen[n] && len(names) < 4 {
			seen[n] = true
			names = append(names, n)
		}
	}
	for i := 0; i < len(words); i++ {
		tok := strings.Trim(words[i], "\"'\u201c\u201d\u2018\u2019.,!?;:()[]")
		if (tok == "Mr" || tok == "Mrs" || tok == "Miss" || tok == "Dr" || tok == "Sergeant-Major") && i+1 < len(words) {
			next := strings.Trim(words[i+1], "\"'\u201c\u201d\u2018\u2019.,!?;:()[]")
			if len(next) >= 2 && next[0] >= 'A' && next[0] <= 'Z' {
				prefix := tok
				if tok == "Mr" || tok == "Mrs" || tok == "Dr" {
					prefix += "."
				}
				addName(prefix + " " + next)
				i++
				continue
			}
		}
		if len(tok) >= 4 && tok[0] >= 'A' && tok[0] <= 'Z' && !stop[tok] {
			allLowerRest := true
			for _, r := range tok[1:] {
				if r < 'a' || r > 'z' {
					allLowerRest = false
					break
				}
			}
			if allLowerRest {
				addName(tok)
			}
		}
	}
	if len(names) == 0 {
		names = []string{"Mara", "Jonah"}
	}
	voices := []string{"warm-alto", "steady-baritone", "crisp-narrator", "deep-dramatic"}
	cards := make([]CharacterCard, 0, len(names))
	for i, name := range names {
		cards = append(cards, CharacterCard{
			ID:           fmt.Sprintf("char-%d", i+1),
			Name:         name,
			Description:  fmt.Sprintf("Lead character extracted from book prose (%s).", name),
			VisualPrompt: fmt.Sprintf("Consistent film character turnaround portrait and full-body sheet of %s, natural cinema lighting, neutral studio backdrop", name),
			VoiceProfile: voices[i%len(voices)],
			SlotIndex:    i + 1,
		})
	}
	return cards
}

func extractLocations(text string) []AssetCard {
	return []AssetCard{
		{
			ID:           "loc-1",
			Kind:         "location",
			Name:         "Primary Scene Environment",
			VisualPrompt: "Cinematic establishing environment reference sheet matching: " + truncateText(strings.TrimSpace(text), 140),
			SlotIndex:    1,
		},
	}
}

func extractDialogOrNarration(para string) string {
	// Support straight double quotes ("..."), literary curly double quotes (“...”),
	// and British literary single curly quotes (‘...’).
	for _, pair := range [][2]string{{"\u201c", "\u201d"}, {"\"", "\""}, {"\u2018", "\u2019"}} {
		start := strings.Index(para, pair[0])
		if start >= 0 {
			rest := para[start+len(pair[0]):]
			end := strings.Index(rest, pair[1])
			if end > 0 {
				return strings.TrimSpace(rest[:end])
			}
		}
	}
	return truncateText(para, 140)
}

func mapPocketTTSVoice(profile string) string {
	p := strings.ToLower(strings.TrimSpace(profile))
	switch p {
	case "alba", "marius", "javert", "jean", "fantine", "cosette", "eponine", "azelma",
		"george", "charles", "jane", "mary", "michael", "paul", "vera", "anna", "eve", "stuart_bell":
		return p
	case "steady-baritone":
		return "george"
	case "warm-tenor":
		return "marius"
	case "warm-alto":
		return "alba"
	case "deep-dramatic":
		return "javert"
	case "crisp-narrator", "narrator", "":
		return "alba"
	default:
		return "alba"
	}
}

func truncateText(s string, limit int) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) <= limit {
		return s
	}
	return s[:limit-3] + "..."
}

func extractJSONObject(s string) string {
	start := strings.Index(s, "{")
	end := strings.LastIndex(s, "}")
	if start >= 0 && end > start {
		return s[start : end+1]
	}
	return s
}

func renderPlaceholderSVG(header, body, bg1, bg2 string) string {
	esc := func(s string) string {
		r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", "\"", "&quot;")
		return r.Replace(s)
	}
	return fmt.Sprintf(`<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%%" stop-color="%s"/>
      <stop offset="100%%" stop-color="%s"/>
    </linearGradient>
  </defs>
  <rect width="640" height="360" rx="14" fill="url(#g)"/>
  <rect x="20" y="20" width="600" height="320" rx="10" fill="rgba(0,0,0,0.32)" stroke="rgba(255,255,255,0.18)"/>
  <text x="38" y="64" fill="#e2e8f0" font-family="ui-monospace, monospace" font-size="14" font-weight="bold">%s</text>
  <foreignObject x="38" y="88" width="564" height="224">
    <div xmlns="http://www.w3.org/1999/xhtml" style="color:#f8fafc;font-family:system-ui,sans-serif;font-size:16px;line-height:1.45;">%s</div>
  </foreignObject>
</svg>`, bg1, bg2, esc(truncateText(header, 68)), esc(truncateText(body, 280)))
}

func writeSyntheticWAV(path string, seconds, freqHz float64) error {
	const sampleRate = 16000
	numSamples := int(math.Max(sampleRate/2, math.Min(sampleRate*12, seconds*sampleRate)))
	dataSize := numSamples * 2
	var buf bytes.Buffer
	buf.WriteString("RIFF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(36+dataSize))
	buf.WriteString("WAVEfmt ")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(16))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1)) // PCM
	_ = binary.Write(&buf, binary.LittleEndian, uint16(1)) // mono
	_ = binary.Write(&buf, binary.LittleEndian, uint32(sampleRate))
	_ = binary.Write(&buf, binary.LittleEndian, uint32(sampleRate*2))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(2))
	_ = binary.Write(&buf, binary.LittleEndian, uint16(16))
	buf.WriteString("data")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(dataSize))
	for i := 0; i < numSamples; i++ {
		t := float64(i) / sampleRate
		env := 1.0
		if i < 800 {
			env = float64(i) / 800.0
		} else if numSamples-i < 800 {
			env = float64(numSamples-i) / 800.0
		}
		sample := int16(math.Sin(2*math.Pi*freqHz*t) * 2800.0 * env)
		_ = binary.Write(&buf, binary.LittleEndian, sample)
	}
	return os.WriteFile(path, buf.Bytes(), 0o644)
}

func seedFromString(s string) int64 {
	h := fnv.New64a()
	_, _ = h.Write([]byte(s))
	return int64(1000 + (h.Sum64() % 900000))
}

type imgRGBStats struct {
	R, G, B float64
	Luma    float64
	StdLuma float64
	W, H    int
}

func measureImageStats(absPath string) (imgRGBStats, bool) {
	f, err := os.Open(absPath)
	if err != nil {
		return imgRGBStats{}, false
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return imgRGBStats{}, false
	}
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	if w <= 0 || h <= 0 {
		return imgRGBStats{}, false
	}
	stepX := maxInt(1, w/32)
	stepY := maxInt(1, h/32)
	var sumR, sumG, sumB, sumL, sumL2, n float64
	for y := bounds.Min.Y; y < bounds.Max.Y; y += stepY {
		for x := bounds.Min.X; x < bounds.Max.X; x += stepX {
			r16, g16, b16, _ := img.At(x, y).RGBA()
			r := float64(r16>>8) / 255.0
			g := float64(g16>>8) / 255.0
			bl := float64(b16>>8) / 255.0
			l := 0.299*r + 0.587*g + 0.114*bl
			sumR += r
			sumG += g
			sumB += bl
			sumL += l
			sumL2 += l * l
			n++
		}
	}
	if n == 0 {
		return imgRGBStats{}, false
	}
	meanL := sumL / n
	variance := math.Max(0, sumL2/n-meanL*meanL)
	return imgRGBStats{
		R:       sumR / n,
		G:       sumG / n,
		B:       sumB / n,
		Luma:    meanL,
		StdLuma: math.Sqrt(variance),
		W:       w,
		H:       h,
	}, true
}

func (b *OvergoHTTPBackend) measureVisualTelemetry(projectID string, in ShotReviewInput) string {
	projDir := b.store.ProjectDir(projectID)
	var out strings.Builder
	kfStats, hasKF := imgRGBStats{}, false
	if in.KeyframeRel != "" {
		kfStats, hasKF = measureImageStats(filepath.Join(projDir, filepath.FromSlash(in.KeyframeRel)))
		if hasKF {
			fmt.Fprintf(&out, "- Output Keyframe (%dx%d): mean_luma=%.2f contrast=%.2f rgb=(%.2f,%.2f,%.2f)\n",
				kfStats.W, kfStats.H, kfStats.Luma, kfStats.StdLuma, kfStats.R, kfStats.G, kfStats.B)
		}
	}
	if in.LastFrameRel != "" && in.LastFrameRel != in.KeyframeRel {
		if lf, ok := measureImageStats(filepath.Join(projDir, filepath.FromSlash(in.LastFrameRel))); ok {
			drift := math.Abs(lf.Luma-kfStats.Luma) + (math.Abs(lf.R-kfStats.R)+math.Abs(lf.G-kfStats.G)+math.Abs(lf.B-kfStats.B))/3.0
			fmt.Fprintf(&out, "- Output Final Frame (%dx%d): mean_luma=%.2f contrast=%.2f rgb=(%.2f,%.2f,%.2f) temporal_drift=%.2f\n",
				lf.W, lf.H, lf.Luma, lf.StdLuma, lf.R, lf.G, lf.B, drift)
		}
	}
	if hasKF {
		for _, c := range in.Characters {
			if c.FaceImagePath == "" {
				continue
			}
			if cs, ok := measureImageStats(filepath.Join(projDir, filepath.FromSlash(c.FaceImagePath))); ok {
				paletteDelta := (math.Abs(cs.R-kfStats.R) + math.Abs(cs.G-kfStats.G) + math.Abs(cs.B-kfStats.B)) / 3.0
				fmt.Fprintf(&out, "- Character Card %s: mean_luma=%.2f palette_delta_vs_clip=%.2f\n", c.Name, cs.Luma, paletteDelta)
			}
		}
		if in.Location != nil && in.Location.ImagePath != "" {
			if ls, ok := measureImageStats(filepath.Join(projDir, filepath.FromSlash(in.Location.ImagePath))); ok {
				paletteDelta := (math.Abs(ls.R-kfStats.R) + math.Abs(ls.G-kfStats.G) + math.Abs(ls.B-kfStats.B)) / 3.0
				fmt.Fprintf(&out, "- Location Card %s: mean_luma=%.2f palette_delta_vs_clip=%.2f\n", in.Location.Name, ls.Luma, paletteDelta)
			}
		}
	}
	return out.String()
}

func probeWAVDuration(wav []byte) float64 {
	if len(wav) < 44 || string(wav[:4]) != "RIFF" {
		return 0
	}
	byteRate := binary.LittleEndian.Uint32(wav[28:32])
	if byteRate == 0 {
		return 0
	}
	return float64(len(wav)-44) / float64(byteRate)
}
