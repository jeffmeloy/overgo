package bookstudio

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/bookstudio/director"
	"overgo/internal/bookstudio/h3"
)

// OvergoMediaRef identifies one immutable local asset (character card, room plate, prop sheet,
// guide clip, or fix frame) passed to Overgo's native /v1/images/generations or /v1/videos/generations.
type OvergoMediaRef struct {
	Role   string `json:"role"` // "character", "location", "prop", "identity_ref", "guide_video", "guide_audio", "fix_frame"
	Label  string `json:"label,omitempty"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256,omitempty"`
}

// OvergoImageGenerationRequest is the typed Overgo-native /v1/images/generations contract
// supporting exact dimensions, deterministic seeds, and reference-guided identity locking
// (e.g. FLUX.1-Kontext portrait -> full-body or View A -> View B empty room) without ComfyUI.
type OvergoImageGenerationRequest struct {
	Model           string           `json:"model"`
	Prompt          string           `json:"prompt"`
	Size            string           `json:"size,omitempty"`
	Width           int              `json:"width,omitempty"`
	Height          int              `json:"height,omitempty"`
	Steps           int              `json:"steps,omitempty"`
	Guidance        float64          `json:"guidance,omitempty"`
	Seed            int64            `json:"seed,omitempty"`
	ResponseFormat  string           `json:"response_format"`
	ReferenceImages []OvergoMediaRef `json:"reference_images,omitempty"`
}

// OvergoRangePatchSpec describes a 17-frame-grid latent range edit request sent to Overgo's
// native video serving path (/v1/videos/generations).
type OvergoRangePatchSpec struct {
	SourceVideo  OvergoMediaRef  `json:"source_video"`
	SourceLatent string          `json:"source_latent,omitempty"`
	InFrame      int             `json:"in_frame"`
	OutFrame     int             `json:"out_frame"`
	ExitMode     string          `json:"exit_mode"` // "keep_ending" or "continue_to_end"
	FixFrame     *OvergoMediaRef `json:"fix_frame,omitempty"`
}

// OvergoFaceRefineSpec describes a targeted face-track redraw request sent to Overgo's
// native video serving path (/v1/videos/generations) to repair distorted distant faces.
type OvergoFaceRefineSpec struct {
	SourceVideo   OvergoMediaRef  `json:"source_video"`
	CharacterName string          `json:"character_name,omitempty"`
	FaceImage     *OvergoMediaRef `json:"face_image,omitempty"`
	Strength      float64         `json:"strength,omitempty"`
	UsePlus       bool            `json:"use_plus,omitempty"`
}

// OvergoVideoGenerationRequest is the typed Overgo-native /v1/videos/generations contract
// carrying full MiniMax H3 / Wan continuity, <Picture 1..N> reference cards, tail guides,
// silent-shot audio suppression, LoRAs, stage-2 refine geometry, range patches, and face refine.
type OvergoVideoGenerationRequest struct {
	Model              string                `json:"model"`
	Engine             string                `json:"engine,omitempty"`
	Mode               string                `json:"mode"` // "t2v", "i2v", "continue", "range_patch", "face_refine"
	Prompt             string                `json:"prompt"`
	Width              int                   `json:"width"`
	Height             int                   `json:"height"`
	Frames             int                   `json:"frames"`
	FPS                int                   `json:"fps,omitempty"`
	Steps              int                   `json:"steps,omitempty"`
	Seed               int64                 `json:"seed,omitempty"`
	Format             string                `json:"format"`
	SilentShot         bool                  `json:"silent_shot,omitempty"`
	UseSpeedLoRA       bool                  `json:"use_speed_lora,omitempty"`
	ReferenceImages    []OvergoMediaRef      `json:"reference_images,omitempty"`
	GuideVideo         *OvergoMediaRef       `json:"guide_video,omitempty"`
	GuideAudio         *OvergoMediaRef       `json:"guide_audio,omitempty"`
	GuideOverlapFrames int                   `json:"guide_overlap_frames,omitempty"`
	TailState          string                `json:"tail_state,omitempty"`
	LoRAs              []LoRASelection       `json:"loras,omitempty"`
	RefineWidth        int                   `json:"refine_width,omitempty"`
	RefineHeight       int                   `json:"refine_height,omitempty"`
	RefineSteps        int                   `json:"refine_steps,omitempty"`
	RefineDenoise      float64               `json:"refine_denoise,omitempty"`
	RangePatch         *OvergoRangePatchSpec `json:"range_patch,omitempty"`
	FaceRefine         *OvergoFaceRefineSpec `json:"face_refine,omitempty"`
}

func makeOvergoMediaRef(role, label, absPath string) OvergoMediaRef {
	ref := OvergoMediaRef{
		Role:  role,
		Label: label,
		Path:  absPath,
	}
	if raw, err := os.ReadFile(absPath); err == nil && len(raw) > 0 {
		sum := sha256.Sum256(raw)
		ref.SHA256 = hex.EncodeToString(sum[:])
	}
	return ref
}

// BuildOvergoImageRequest constructs a typed Overgo /v1/images/generations request with
// exact geometry, deterministic seed, and optional identity-locking reference image.
func BuildOvergoImageRequest(store *Store, p *Project, model, prompt, refRel, outRel string, width, height int) OvergoImageGenerationRequest {
	req := OvergoImageGenerationRequest{
		Model:          model,
		Prompt:         strings.TrimSpace(prompt),
		Width:          width,
		Height:         height,
		Seed:           seedFromString(outRel),
		ResponseFormat: "url",
	}
	if width > 0 && height > 0 {
		req.Size = fmt.Sprintf("%dx%d", width, height)
	}
	if strings.TrimSpace(refRel) != "" && store != nil && p != nil {
		refAbs := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(refRel))
		if _, err := os.Stat(refAbs); err == nil {
			req.ReferenceImages = append(req.ReferenceImages, makeOvergoMediaRef("identity_ref", filepath.Base(refRel), refAbs))
			req.Steps = 24
			req.Guidance = 2.5
		}
	} else if isFluxKreaImageModel(model) {
		req.Steps = 28
		req.Guidance = 3.5
	}
	return req
}

// BuildOvergoVideoRequest constructs a typed Overgo /v1/videos/generations request carrying
// bound <Picture 1..N> reference sheets, continuation tail guides, silent-shot audio suppression,
// LoRAs, and stage-2 refinement geometry so Overgo can serve full H3 parity with zero ComfyUI.
func BuildOvergoVideoRequest(store *Store, p *Project, shot Shot, model, prompt string, loras []LoRASelection, parentTailPath string, frames, fps int) OvergoVideoGenerationRequest {
	isWan := p.Config.VideoEngine == EngineOvergoWan
	isH3 := p.Config.VideoEngine == EngineMiniMaxH3FL2VA || p.Config.VideoEngine == EngineMiniMaxH3Ref2VA
	snappedFrames := frames
	if isWan {
		if snappedFrames < 5 {
			snappedFrames = 5
		}
		if p.Config.VRAMBudgetGB <= 24 && snappedFrames > 49 {
			snappedFrames = 49
		}
		snappedFrames = ((snappedFrames-1)/4)*4 + 1
	} else if isH3 && snappedFrames > 0 {
		snappedFrames = SnapToH3FrameGrid(snappedFrames)
		if snappedFrames == 0 {
			snappedFrames = 22
		}
	}

	silent := strings.TrimSpace(shot.DialogText) == "" && !director.PromptHasDialogue(prompt)
	cleanPrompt := prompt
	if silent && !isWan {
		cleanPrompt = director.SanitizeSilentShotPrompt(cleanPrompt)
	}

	mode := strings.TrimSpace(shot.Mode)
	if mode == "" {
		mode = "t2v"
	}
	req := OvergoVideoGenerationRequest{
		Model:         model,
		Engine:        string(p.Config.VideoEngine),
		Mode:          mode,
		Prompt:        cleanPrompt,
		Width:         p.Config.Width,
		Height:        p.Config.Height,
		Frames:        snappedFrames,
		FPS:           maxInt(1, fps),
		Steps:         p.VRAMPlan.RecommendedSteps,
		Seed:          shot.Seed,
		Format:        "mp4",
		SilentShot:    silent,
		UseSpeedLoRA: p.Config.UseSpeedLoRA,
		RefineWidth:  p.Config.RefineWidth,
		RefineHeight: p.Config.RefineHeight,
	}
	if req.RefineWidth > 0 && req.RefineHeight > 0 {
		req.RefineSteps = 4
		req.RefineDenoise = 0.50
	}

	if !isWan {
		if len(loras) > 0 {
			req.LoRAs = loras
		}
		if strings.TrimSpace(parentTailPath) != "" {
			req.TailState = parentTailPath
		}
		if store != nil {
			req.ReferenceImages = collectOvergoShotRefs(store, p, shot)
			if shot.Mode == "continue" && strings.TrimSpace(parentTailPath) != "" {
				parentAbs := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(parentTailPath))
				if resolved := h3.ResolveContinuation(parentAbs, p.Config.Width, p.Config.Height, maxInt(1, fps), ""); resolved.State != nil {
					if resolved.State.LastFramePNGPath != "" {
						frameAbs := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(resolved.State.LastFramePNGPath))
						if _, err := os.Stat(frameAbs); err == nil {
							ref := makeOvergoMediaRef("guide_video", filepath.Base(frameAbs), frameAbs)
							req.GuideVideo = &ref
							req.GuideOverlapFrames = maxInt(1, p.VRAMPlan.ContinuationOverlap)
						}
					}
				}
			}
			// Explicitly attach audio guide ONLY on non-silent shots to prevent phantom speech.
			if !silent && strings.TrimSpace(shot.AudioPath) != "" {
				audAbs := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(shot.AudioPath))
				if _, err := os.Stat(audAbs); err == nil {
					ref := makeOvergoMediaRef("guide_audio", filepath.Base(audAbs), audAbs)
					req.GuideAudio = &ref
				}
			}
		}
	}
	return req
}

func collectOvergoShotRefs(store *Store, p *Project, shot Shot) []OvergoMediaRef {
	var refs []OvergoMediaRef
	seen := map[string]bool{}
	add := func(role, label, rel string) {
		rel = strings.TrimSpace(rel)
		if rel == "" {
			return
		}
		abs := filepath.Join(store.ProjectDir(p.ID), filepath.FromSlash(rel))
		if seen[abs] {
			return
		}
		if st, err := os.Stat(abs); err != nil || st.IsDir() {
			return
		}
		seen[abs] = true
		refs = append(refs, makeOvergoMediaRef(role, label, abs))
	}

	_, sc := findShotAndScene(p, shot.ID)
	charByID := make(map[string]CharacterCard, len(p.Characters))
	for _, c := range p.Characters {
		charByID[c.ID] = c
	}
	allCharIDs := append(append([]string{}, shot.CharacterIDs...), shot.BackgroundCharacterIDs...)
	for _, cid := range allCharIDs {
		c, ok := charByID[cid]
		if !ok {
			continue
		}
		if c.TurnaroundSheetPath != "" {
			add("character", c.Name, c.TurnaroundSheetPath)
		} else {
			add("character", c.Name+" portrait", c.FaceImagePath)
			add("character", c.Name+" body", c.BodyImagePath)
		}
	}
	if sc != nil {
		for _, loc := range p.Locations {
			if loc.ID == sc.LocationID {
				if loc.GridSheetPath != "" {
					add("location", loc.Name, loc.GridSheetPath)
				} else {
					add("location", loc.Name, loc.ImagePath)
				}
				break
			}
		}
	}
	return refs
}

// RenderFaceRefineOvergo invokes Overgo's native /v1/videos/generations endpoint in face_refine mode
// (or falls back to ComfyUI FaceRefine when ComfyURL is configured and Overgo does not yet serve it).
func (b *OvergoHTTPBackend) RenderFaceRefineOvergo(ctx context.Context, p *Project, shot Shot, characterName, faceRel string, strength float64, usePlus bool) (string, error) {
	att := selectedAttempt(shot)
	if att == nil || strings.TrimSpace(att.VideoPath) == "" {
		return "", fmt.Errorf("shot %s has no rendered video to face-refine", shot.ID)
	}
	vidAbs := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath))
	if _, err := os.Stat(vidAbs); err != nil {
		return "", fmt.Errorf("shot %s video missing on disk: %w", shot.ID, err)
	}
	if strength <= 0 {
		strength = h3.FaceRefineNormal
	}
	faceAbs := ""
	if strings.TrimSpace(faceRel) != "" {
		cand := filepath.Join(b.store.ProjectDir(p.ID), filepath.FromSlash(faceRel))
		if _, err := os.Stat(cand); err == nil {
			faceAbs = cand
		}
	}

	outRel := fmt.Sprintf("video/%s/%s_facerefine.mp4", shot.ID, att.ID)
	outAbs, cleanRel, err := b.store.ArtifactPath(p.ID, outRel)
	if err != nil {
		return "", err
	}

	// Prefer native Overgo /v1/videos/generations when ComfyURL is unset.
	if strings.TrimSpace(p.Config.ComfyURL) == "" {
		base := strings.TrimRight(p.Config.OvergoURL, "/")
		videoModel := b.client.ResolveMediaRecipe(ctx, base, p.Config.OvergoAPIKey, nonEmpty(p.Config.VideoModel, string(p.Config.VideoEngine)), "video-gen")
		fr := &OvergoFaceRefineSpec{
			SourceVideo:   makeOvergoMediaRef("guide_video", filepath.Base(vidAbs), vidAbs),
			CharacterName: characterName,
			Strength:      strength,
			UsePlus:       usePlus,
		}
		if faceAbs != "" {
			ref := makeOvergoMediaRef("identity_ref", characterName, faceAbs)
			fr.FaceImage = &ref
		}
		req := OvergoVideoGenerationRequest{
			Model:      videoModel,
			Engine:     string(p.Config.VideoEngine),
			Mode:       "face_refine",
			Prompt:     h3.BuildFaceRefinePrompt(characterName, faceAbs != ""),
			Width:      p.Config.Width,
			Height:     p.Config.Height,
			FPS:        maxInt(1, p.Config.FPS),
			Seed:       shot.Seed,
			Format:     "mp4",
			FaceRefine: fr,
		}
		raw, _, err := b.client.PostJSON(ctx, base+"/v1/videos/generations", p.Config.OvergoAPIKey, req)
		if err != nil {
			return "", fmt.Errorf("overgo face_refine: %w", err)
		}
		mp4Bytes, _, err := b.resolveMediaResponse(ctx, p, raw, ".mp4")
		if err != nil {
			return "", fmt.Errorf("resolve overgo face_refine artifact: %w", err)
		}
		if err := os.WriteFile(outAbs, mp4Bytes, 0o644); err != nil {
			return "", err
		}
		return cleanRel, nil
	}

	worker := h3.NewComfyWorker(p.Config.ComfyURL)
	mp4Bytes, err := worker.RenderFaceRefine(ctx, h3.FaceRefineSpec{
		VideoPath:     vidAbs,
		FaceImagePath: faceAbs,
		CharacterName: characterName,
		Strength:      strength,
		Seed:          shot.Seed,
		FPS:           maxInt(1, p.Config.FPS),
		UsePlusNodes:  usePlus,
	})
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(outAbs, mp4Bytes, 0o644); err != nil {
		return "", err
	}
	return cleanRel, nil
}
