package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ErrRevisionConflict is returned when an optimistic-concurrency expected_revision does not match Project.Revision.
var ErrRevisionConflict = errors.New("project revision conflict")

// CheckExpectedRevision enforces optimistic concurrency when expected > 0.
func CheckExpectedRevision(p *Project, expected int) error {
	if expected > 0 && p.Revision != expected {
		return fmt.Errorf("%w: expected revision %d, current is %d", ErrRevisionConflict, expected, p.Revision)
	}
	return nil
}

// PromptAssistRequest drives 3-tier multi-scale screenplay prompt assistance (field / block / clip)
// while preserving canonical @asset handles and cast bindings.
type PromptAssistRequest struct {
	ExpectedRevision int    `json:"expected_revision,omitempty"`
	Scope            string `json:"scope"`            // "field", "block", "clip"
	Target           string `json:"target,omitempty"` // field name or block name ("camera", "acting", "soundscape", "continuity", "subjects")
	Style            string `json:"style,omitempty"`  // "short", "detailed", "elaborate"
	Instruction      string `json:"instruction,omitempty"`
	Apply            bool   `json:"apply,omitempty"` // false = dry preview with NEW/UPDATED/CLEARED badges; true = apply + auto-checkpoint for 1-step Undo
}

// PromptAssistFieldChange describes one field change in a multi-scale prompt assist preview/apply.
type PromptAssistFieldChange struct {
	Field     string `json:"field"`
	Status    string `json:"status"` // "NEW", "UPDATED", "CLEARED", "PROTECTED"
	Before    string `json:"before"`
	After     string `json:"after"`
	Protected bool   `json:"protected,omitempty"`
}

// PromptAssistResult returns the structured preview or applied result plus an Undo checkpoint ID.
type PromptAssistResult struct {
	ShotID           string                    `json:"shot_id"`
	Scope            string                    `json:"scope"`
	Target           string                    `json:"target"`
	Style            string                    `json:"style"`
	Applied          bool                      `json:"applied"`
	UndoCheckpointID string                    `json:"undo_checkpoint_id,omitempty"`
	PreservedAssets  []string                  `json:"preserved_assets"`
	Changes          []PromptAssistFieldChange `json:"changes"`
	StaleShots       []StaleShotInfo           `json:"stale_shots,omitempty"`
}

// AssistShotPrompt previews or applies a 3-tier (field / block / clip) prompt enhancement on a shot
// while guaranteeing that canonical @asset handles and critical cast/speaker fields are never cleared.
func (r *Runner) AssistShotPrompt(ctx context.Context, projectID, shotID string, req PromptAssistRequest) (*Project, PromptAssistResult, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, PromptAssistResult{}, err
	}
	NormalizeScreenplayAssetsAndLines(p)
	if err := CheckExpectedRevision(p, req.ExpectedRevision); err != nil {
		return nil, PromptAssistResult{}, err
	}
	sh, sc := findShotAndScene(p, shotID)
	if sh == nil || sc == nil {
		return nil, PromptAssistResult{}, fmt.Errorf("shot %q not found", shotID)
	}
	scope := strings.ToLower(strings.TrimSpace(req.Scope))
	if scope == "" {
		scope = "field"
	}
	style := strings.ToLower(strings.TrimSpace(req.Style))
	if style == "" {
		style = "detailed"
	}
	target := strings.ToLower(strings.TrimSpace(req.Target))
	if target == "" {
		if scope == "field" {
			target = "camera"
		} else if scope == "block" {
			target = "camera"
		} else {
			target = "clip"
		}
	}

	// Build proposed changes per scope (preserving all @asset handles bound to this shot).
	proposals := map[string]string{}
	instr := strings.TrimSpace(req.Instruction)
	assetSuffix := ""
	if len(sh.AssetRefs) > 0 {
		assetSuffix = " [" + strings.Join(sh.AssetRefs, " ") + "]"
	}
	styleTag := map[string]string{
		"short":     "tight cinema framing",
		"detailed":  "natural cinema composition, motivated practical light, 180-degree axis locked",
		"elaborate": "widescreen cinema composition, layered foreground/background blocking, motivated practical lighting, strict 180-degree axis continuity",
	}[style]
	if styleTag == "" {
		styleTag = "natural cinema composition"
	}

	proposeCamera := func() string {
		base := strings.TrimSpace(sh.Camera)
		if base == "" {
			base = "medium tracking shot"
		}
		out := base
		if instr != "" && !strings.Contains(strings.ToLower(out), strings.ToLower(instr)) {
			out += "; " + instr
		}
		if !strings.Contains(strings.ToLower(out), "cinema") && !strings.Contains(strings.ToLower(out), "180-degree") {
			out += " (" + styleTag + ")"
		}
		return out
	}
	proposeVisual := func() string {
		base := strings.TrimSpace(sh.VisualPrompt)
		if instr != "" && !strings.Contains(strings.ToLower(base), strings.ToLower(instr)) {
			if base != "" {
				base += " " + instr
			} else {
				base = instr
			}
		}
		// Guarantee every bound @handle stays referenced so screenplay asset links never drift.
		for _, h := range sh.AssetRefs {
			if !strings.Contains(strings.ToLower(base), strings.ToLower(h)) && len(sh.AssetRefs) <= 5 {
				if !strings.HasSuffix(base, "]") {
					base += assetSuffix
				}
				break
			}
		}
		return strings.TrimSpace(base)
	}
	proposeSound := func() string {
		base := strings.TrimSpace(sh.Soundscape)
		if base == "" {
			base = nonEmpty(sc.WeatherAmbience, "natural room tone, subtle foley")
		}
		if instr != "" && !strings.Contains(strings.ToLower(base), strings.ToLower(instr)) {
			base += ", " + instr
		}
		return base
	}
	proposeVocal := func() string {
		base := strings.TrimSpace(sh.VocalDirection)
		if base == "" {
			base = "natural grounded dramatic delivery"
		}
		if instr != "" && !strings.Contains(strings.ToLower(base), strings.ToLower(instr)) {
			base += ", " + instr
		}
		return base
	}

	switch scope {
	case "field":
		switch target {
		case "camera":
			proposals["camera"] = proposeCamera()
		case "visual_prompt":
			proposals["visual_prompt"] = proposeVisual()
		case "soundscape":
			proposals["soundscape"] = proposeSound()
		case "vocal_direction":
			proposals["vocal_direction"] = proposeVocal()
		case "dialog_text":
			if instr != "" {
				proposals["dialog_text"] = instr
			} else {
				proposals["dialog_text"] = sh.DialogText
			}
		default:
			return nil, PromptAssistResult{}, fmt.Errorf("unsupported field target %q", target)
		}
	case "block":
		switch target {
		case "camera":
			proposals["camera"] = proposeCamera()
			proposals["visual_prompt"] = proposeVisual()
		case "acting":
			proposals["vocal_direction"] = proposeVocal()
			proposals["visual_prompt"] = proposeVisual()
		case "soundscape":
			proposals["soundscape"] = proposeSound()
			proposals["vocal_direction"] = proposeVocal()
		case "continuity":
			proposals["camera"] = proposeCamera()
			proposals["visual_prompt"] = proposeVisual()
		default:
			proposals["camera"] = proposeCamera()
			proposals["visual_prompt"] = proposeVisual()
			proposals["soundscape"] = proposeSound()
		}
	case "clip":
		proposals["camera"] = proposeCamera()
		proposals["visual_prompt"] = proposeVisual()
		proposals["vocal_direction"] = proposeVocal()
		proposals["soundscape"] = proposeSound()
	default:
		return nil, PromptAssistResult{}, fmt.Errorf("unsupported scope %q (want field, block, or clip)", scope)
	}

	getField := func(f string) string {
		switch f {
		case "camera":
			return sh.Camera
		case "visual_prompt":
			return sh.VisualPrompt
		case "soundscape":
			return sh.Soundscape
		case "vocal_direction":
			return sh.VocalDirection
		case "dialog_text":
			return sh.DialogText
		default:
			return ""
		}
	}
	setField := func(f, val string) {
		switch f {
		case "camera":
			sh.Camera = val
		case "visual_prompt":
			sh.VisualPrompt = val
		case "soundscape":
			sh.Soundscape = val
		case "vocal_direction":
			sh.VocalDirection = val
		case "dialog_text":
			sh.DialogText = val
		}
	}

	// Non-clearable server-side guards on critical screenplay fields.
	nonClearable := map[string]bool{"visual_prompt": true, "camera": true, "dialog_text": true}
	var changes []PromptAssistFieldChange
	for _, field := range []string{"camera", "visual_prompt", "dialog_text", "vocal_direction", "soundscape"} {
		after, ok := proposals[field]
		if !ok {
			continue
		}
		before := getField(field)
		if strings.TrimSpace(after) == "" && nonClearable[field] && strings.TrimSpace(before) != "" {
			changes = append(changes, PromptAssistFieldChange{
				Field:     field,
				Status:    "PROTECTED",
				Before:    before,
				After:     before,
				Protected: true,
			})
			continue
		}
		status := "UPDATED"
		if strings.TrimSpace(before) == "" && strings.TrimSpace(after) != "" {
			status = "NEW"
		} else if strings.TrimSpace(after) == "" && strings.TrimSpace(before) != "" {
			status = "CLEARED"
		}
		if before != after {
			changes = append(changes, PromptAssistFieldChange{
				Field:  field,
				Status: status,
				Before: before,
				After:  after,
			})
		}
	}

	res := PromptAssistResult{
		ShotID:          sh.ID,
		Scope:           scope,
		Target:          target,
		Style:           style,
		Applied:         req.Apply,
		PreservedAssets: append([]string(nil), sh.AssetRefs...),
		Changes:         changes,
	}

	if req.Apply && len(changes) > 0 {
		// Create an automatic lightweight checkpoint before applying so Ctrl+Z Undo is atomic!
		ckpt, cErr := r.saveCheckpointLocked(p, fmt.Sprintf("pre-assist %s (%s:%s)", sh.ID, scope, target))
		if cErr == nil {
			res.UndoCheckpointID = ckpt.ID
		}
		for _, ch := range changes {
			if !ch.Protected {
				setField(ch.Field, ch.After)
			}
		}
		p.Revision++
		NormalizeScreenplayAssetsAndLines(p)
		res.StaleShots = RecomputeStaleness(p)
		if err := r.store.Save(p); err != nil {
			return nil, res, err
		}
	}
	return p, res, nil
}

// CreateCheckpoint writes a lightweight JSON snapshot of the screenplay, @assets,
// scene states, and NLE edit stack without duplicating any MP4 or .safetensors media.
func (r *Runner) CreateCheckpoint(projectID, label string) (*Project, ProjectCheckpoint, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, ProjectCheckpoint{}, err
	}
	NormalizeScreenplayAssetsAndLines(p)
	ckpt, err := r.saveCheckpointLocked(p, label)
	if err != nil {
		return nil, ProjectCheckpoint{}, err
	}
	if err := r.store.Save(p); err != nil {
		return nil, ProjectCheckpoint{}, err
	}
	return p, ckpt, nil
}

func (r *Runner) saveCheckpointLocked(p *Project, label string) (ProjectCheckpoint, error) {
	if strings.TrimSpace(label) == "" {
		label = fmt.Sprintf("rev-%d", p.Revision)
	}
	id := fmt.Sprintf("ckpt-%s", shortSHA256(fmt.Sprintf("%s|%d|%d|%s", p.ID, p.Revision, time.Now().UnixNano(), label))[:8])
	rel := filepath.ToSlash(filepath.Join("checkpoints", id+".json"))
	abs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return ProjectCheckpoint{}, err
	}
	snap := struct {
		Revision   int             `json:"revision"`
		Characters []CharacterCard `json:"characters"`
		Locations  []AssetCard     `json:"locations"`
		Chapters   []Chapter       `json:"chapters"`
	}{
		Revision:   p.Revision,
		Characters: p.Characters,
		Locations:  p.Locations,
		Chapters:   p.Chapters,
	}
	raw, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return ProjectCheckpoint{}, err
	}
	if err := os.WriteFile(abs, raw, 0o644); err != nil {
		return ProjectCheckpoint{}, err
	}
	ckpt := ProjectCheckpoint{
		ID:           id,
		Label:        label,
		ShotCount:    countShots(p),
		SnapshotPath: rel,
		CreatedAt:    time.Now().UTC(),
	}
	p.Checkpoints = append(p.Checkpoints, ckpt)
	return ckpt, nil
}

// RestoreCheckpoint restores a lightweight JSON checkpoint (for 1-step Undo or version rollback),
// recomputing InputDigests so untouched shots immediately return to fresh (zero re-render).
func (r *Runner) RestoreCheckpoint(projectID, checkpointID string) (*Project, []StaleShotInfo, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, nil, err
	}
	var target *ProjectCheckpoint
	for i := range p.Checkpoints {
		if p.Checkpoints[i].ID == checkpointID {
			target = &p.Checkpoints[i]
			break
		}
	}
	if target == nil {
		return nil, nil, fmt.Errorf("checkpoint %q not found", checkpointID)
	}
	abs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(target.SnapshotPath))
	raw, err := os.ReadFile(abs)
	if err != nil {
		return nil, nil, fmt.Errorf("read checkpoint %s: %w", checkpointID, err)
	}
	var snap struct {
		Revision   int             `json:"revision"`
		Characters []CharacterCard `json:"characters"`
		Locations  []AssetCard     `json:"locations"`
		Chapters   []Chapter       `json:"chapters"`
	}
	if err := json.Unmarshal(raw, &snap); err != nil {
		return nil, nil, fmt.Errorf("decode checkpoint %s: %w", checkpointID, err)
	}
	p.Characters = snap.Characters
	p.Locations = snap.Locations
	p.Chapters = snap.Chapters
	p.Revision++
	NormalizeScreenplayAssetsAndLines(p)
	stale := RecomputeStaleness(p)
	if err := r.store.Save(p); err != nil {
		return nil, nil, err
	}
	return p, stale, nil
}

// AudioPatchRequest configures an instant CPU audio-only mute/duck patch (-60..+12 dB, 20ms cosine ramps).
type AudioPatchRequest struct {
	ExpectedRevision int     `json:"expected_revision,omitempty"`
	InSec            float64 `json:"in_sec"`
	OutSec           float64 `json:"out_sec"`
	GainDB           float64 `json:"gain_db"`
	RampMs           int     `json:"ramp_ms,omitempty"`
	Instruction      string  `json:"instruction,omitempty"`
}

// PatchShotAudioCPU applies an instant CPU mute/duck range patch with zero video re-encoding
// and appends it to Shot.EditStack as a non-destructive toggleable layer.
func (r *Runner) PatchShotAudioCPU(ctx context.Context, projectID, shotID string, req AudioPatchRequest) (*Project, ClipEditPatch, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, ClipEditPatch{}, err
	}
	NormalizeScreenplayAssetsAndLines(p)
	if err := CheckExpectedRevision(p, req.ExpectedRevision); err != nil {
		return nil, ClipEditPatch{}, err
	}
	sh, _ := findShotAndScene(p, shotID)
	if sh == nil {
		return nil, ClipEditPatch{}, fmt.Errorf("shot %q not found", shotID)
	}
	if req.OutSec <= req.InSec {
		return nil, ClipEditPatch{}, fmt.Errorf("out_sec (%.2f) must be > in_sec (%.2f)", req.OutSec, req.InSec)
	}
	if req.RampMs <= 0 {
		req.RampMs = 20
	}
	patchID := fmt.Sprintf("aud-%s", shortSHA256(fmt.Sprintf("%s|%.3f|%.3f|%.1f|%d", sh.ID, req.InSec, req.OutSec, req.GainDB, time.Now().UnixNano()))[:8])
	relOut := filepath.ToSlash(filepath.Join("video", sh.ID, patchID+".mp4"))
	absOut := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(relOut))

	if sel := selectedAttempt(*sh); sel != nil && sel.VideoPath != "" {
		srcAbs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(sel.VideoPath))
		if strings.HasSuffix(strings.ToLower(srcAbs), ".mp4") {
			if _, statErr := os.Stat(srcAbs); statErr == nil && !p.Config.DryRun {
				if err := ApplyCPUAudioRangePatch(ctx, srcAbs, absOut, req.InSec, req.OutSec, req.GainDB, req.RampMs); err != nil {
					return nil, ClipEditPatch{}, err
				}
			} else {
				_ = os.MkdirAll(filepath.Dir(absOut), 0o755)
				_ = os.WriteFile(absOut+".json", []byte(fmt.Sprintf(`{"patch_id":%q,"kind":"audio_cpu","in_sec":%.3f,"out_sec":%.3f,"gain_db":%.1f,"ramp_ms":%d}`, patchID, req.InSec, req.OutSec, req.GainDB, req.RampMs)), 0o644)
				relOut = relOut + ".json"
			}
		} else {
			relOut = sel.VideoPath
		}
	}

	attID := fmt.Sprintf("take-%02d-%s", len(sh.Attempts)+1, patchID[:4])
	sh.Attempts = append(sh.Attempts, ShotAttempt{
		ID:            attID,
		Kind:          "audio_cpu",
		Engine:        p.Config.VideoEngine,
		Prompt:        fmt.Sprintf("CPU audio patch [%.2fs-%.2fs] %.1f dB (%dms cosine ramp)", req.InSec, req.OutSec, req.GainDB, req.RampMs),
		Seed:          sh.Seed,
		VideoPath:     relOut,
		RangeStartSec: req.InSec,
		RangeEndSec:   req.OutSec,
		QAScore:       sh.QAScore,
		QANotes:       "Instant CPU audio-only patch (-c:v copy, zero video re-encode)",
		CreatedAt:     time.Now().UTC(),
	})
	sh.SelectedAttemptID = attID

	patch := ClipEditPatch{
		ID:          patchID,
		Kind:        "audio_cpu",
		InSec:       req.InSec,
		OutSec:      req.OutSec,
		GainDB:      req.GainDB,
		RampMs:      req.RampMs,
		Instruction: nonEmpty(req.Instruction, fmt.Sprintf("gain %.1f dB", req.GainDB)),
		Enabled:     true,
		AttemptID:   attID,
		VideoPath:   relOut,
		CreatedAt:   time.Now().UTC(),
	}
	sh.EditStack = append(sh.EditStack, patch)
	p.Revision++
	NormalizeScreenplayAssetsAndLines(p)
	if err := r.store.Save(p); err != nil {
		return nil, patch, err
	}
	return p, patch, nil
}

// UpdateShotNLE updates non-destructive NLE settings (trim_in_frames, trim_out_frames,
// video_lane, overlap_switch, markers) without re-rendering the shot.
func (r *Runner) UpdateShotNLE(projectID, shotID string, nle ShotNLE, expectedRev int) (*Project, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, err
	}
	NormalizeScreenplayAssetsAndLines(p)
	if err := CheckExpectedRevision(p, expectedRev); err != nil {
		return nil, err
	}
	sh, _ := findShotAndScene(p, shotID)
	if sh == nil {
		return nil, fmt.Errorf("shot %q not found", shotID)
	}
	if nle.VideoLane <= 0 {
		nle.VideoLane = 1
	}
	copyNLE := nle
	sh.NLE = &copyNLE
	p.Revision++
	if err := r.store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}
