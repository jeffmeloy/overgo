package bookstudio

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"overgo/internal/bookstudio/action3d"
	"overgo/internal/bookstudio/director"
)

// Runner executes stage-batched book-to-video pipelines with pause/resume,
// single-shot regeneration, and live SSE event broadcasting.
type Runner struct {
	store *Store
	dry   Backend
	live  Backend

	mu          sync.Mutex
	active      map[string]context.CancelFunc
	subscribers map[string]map[chan TimelineEvent]struct{}
}

// NewRunner constructs a Runner over store.
func NewRunner(store *Store) *Runner {
	return &Runner{
		store:       store,
		dry:         NewDryRunBackend(store),
		live:        NewOvergoHTTPBackend(store),
		active:      make(map[string]context.CancelFunc),
		subscribers: make(map[string]map[chan TimelineEvent]struct{}),
	}
}

// Subscribe registers an SSE event channel for one project.
func (r *Runner) Subscribe(projectID string) (chan TimelineEvent, func()) {
	ch := make(chan TimelineEvent, 64)
	r.mu.Lock()
	if r.subscribers[projectID] == nil {
		r.subscribers[projectID] = make(map[chan TimelineEvent]struct{})
	}
	r.subscribers[projectID][ch] = struct{}{}
	r.mu.Unlock()
	return ch, func() {
		r.mu.Lock()
		delete(r.subscribers[projectID], ch)
		r.mu.Unlock()
		close(ch)
	}
}

func (r *Runner) emit(p *Project, stage Stage, shotID, level, msg string) {
	ev := TimelineEvent{
		Timestamp: time.Now().UTC(),
		Stage:     stage,
		ShotID:    shotID,
		Level:     level,
		Message:   msg,
	}
	p.Events = append(p.Events, ev)
	if len(p.Events) > 250 {
		p.Events = p.Events[len(p.Events)-250:]
	}
	r.mu.Lock()
	for ch := range r.subscribers[p.ID] {
		select {
		case ch <- ev:
		default:
		}
	}
	r.mu.Unlock()
}

func (r *Runner) backendFor(p *Project) Backend {
	if p.Config.DryRun {
		return r.dry
	}
	return r.live
}

// Pause stops an active pipeline run cleanly at the next safe stage/shot checkpoint.
func (r *Runner) Pause(projectID string) bool {
	r.mu.Lock()
	cancel, ok := r.active[projectID]
	r.mu.Unlock()
	if ok {
		cancel()
		return true
	}
	return false
}

// RunAsync launches the stage-batched pipeline in the background starting from startStage (or the first incomplete stage).
func (r *Runner) RunAsync(projectID string, startStage Stage) error {
	r.mu.Lock()
	if _, busy := r.active[projectID]; busy {
		r.mu.Unlock()
		return fmt.Errorf("project %s is already running", projectID)
	}
	ctx, cancel := context.WithCancel(context.Background())
	r.active[projectID] = cancel
	r.mu.Unlock()

	go func() {
		defer func() {
			r.mu.Lock()
			delete(r.active, projectID)
			r.mu.Unlock()
		}()
		_ = r.RunSync(ctx, projectID, startStage)
	}()
	return nil
}

// RunSync executes stages sequentially from startStage (empty = resume from first non-completed stage).
func (r *Runner) RunSync(ctx context.Context, projectID string, startStage Stage) error {
	p, err := r.store.Load(projectID)
	if err != nil {
		return err
	}
	p.VRAMPlan = DeriveVRAMPlan(p.Config)
	p.Status = StatusRunning
	p.LastError = ""
	if err := r.store.Save(p); err != nil {
		return err
	}

	started := startStage == ""
	for _, st := range AllStages {
		if !started {
			if st != startStage {
				continue
			}
			started = true
		} else if startStage == "" && p.StageStatus[st].Status == StatusCompleted {
			continue
		}

		if err := ctx.Err(); err != nil {
			p.Status = StatusPaused
			r.emit(p, st, "", "warn", "Pipeline paused cleanly at stage boundary; state saved for resume.")
			_ = r.store.Save(p)
			return err
		}

		p.CurrentStage = st
		r.emit(p, st, "", "info", fmt.Sprintf("Starting stage %s (stage-isolated VRAM peak <= %.2f GB)", st, p.VRAMPlan.PeakAcrossStagesGB))
		if err := r.runStage(ctx, p, st); err != nil {
			if ctx.Err() != nil {
				p.Status = StatusPaused
				r.emit(p, st, "", "warn", "Paused cleanly mid-stage; completed shots preserved.")
			} else {
				p.Status = StatusFailed
				p.LastError = err.Error()
				ss := p.StageStatus[st]
				ss.Status = StatusFailed
				ss.Note = err.Error()
				p.StageStatus[st] = ss
				r.emit(p, st, "", "error", err.Error())
			}
			_ = r.store.Save(p)
			return err
		}
		if err := r.store.Save(p); err != nil {
			return err
		}
	}

	p.Status = StatusCompleted
	p.CurrentStage = ""
	r.emit(p, "", "", "info", fmt.Sprintf("All %d stages completed.", len(AllStages)))
	return r.store.Save(p)
}

// ReviewShot runs the controlling model's multimodal consistency review on one shot
// against the screenplay beat, character cards, and location card.
func (r *Runner) ReviewShot(ctx context.Context, projectID, shotID string) (*Project, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, err
	}
	shotPtr, scenePtr := findShotAndScene(p, shotID)
	if shotPtr == nil {
		return nil, fmt.Errorf("shot %q not found", shotID)
	}
	att := selectedAttempt(*shotPtr)
	if att == nil {
		return nil, fmt.Errorf("shot %q has no rendered attempt yet", shotID)
	}
	backend := r.backendFor(p)
	ctrlModel := p.ControllingModel()
	if _, err := backend.EnsureStageModel(ctx, p, ctrlModel); err != nil {
		return nil, err
	}
	round := 1
	if shotPtr.Review != nil {
		round = shotPtr.Review.Round + 1
	}
	rev, err := r.executeShotReview(ctx, backend, p, scenePtr, shotPtr, round, shotPtr.Review)
	if err != nil {
		return nil, err
	}
	refreshReviewSummary(p)
	verdict := "PASS"
	if !rev.Pass {
		verdict = fmt.Sprintf("FLAGGED (%d findings)", len(rev.Findings))
	}
	r.emit(p, StageVideoReview, shotPtr.ID, "info", fmt.Sprintf("Controlling model %s reviewed %s: %.2f [%s]", ctrlModel, shotPtr.ID, rev.OverallScore, verdict))
	if err := r.store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

// DirectShot runs the controlling model's Two-Pass H3 Director (Analyst -> Composer ->
// Contract Validator & Repair) on one shot using its character cards, location card,
// 3D blocking stage, and neighboring cut continuity.
func (r *Runner) DirectShot(ctx context.Context, projectID, shotID string) (*Project, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, err
	}
	shotPtr, scenePtr := findShotAndScene(p, shotID)
	if shotPtr == nil {
		return nil, fmt.Errorf("shot %q not found", shotID)
	}
	backend := r.backendFor(p)
	ctrlModel := p.ControllingModel()
	if _, err := backend.EnsureStageModel(ctx, p, ctrlModel); err != nil {
		return nil, err
	}
	if shotPtr.StageBlocking == nil {
		shotPtr.StageBlocking = buildShotStageBlocking(p, shotPtr, nil)
	}
	if shotPtr.BlockingPasses == nil {
		_ = r.bakeShotBlocking(p, shotPtr)
	}
	req := buildDirectRequest(p, scenePtr, shotPtr)
	res, err := backend.DirectShot(ctx, p, req)
	if err != nil {
		return nil, err
	}
	an := res.Analysis
	val := res.Validation
	shotPtr.DirectorAnalysis = &an
	shotPtr.DirectorPrompt = res.PromptText
	shotPtr.DirectorValidation = &val
	r.emit(p, StageScreenPlan, shotPtr.ID, "info", fmt.Sprintf("Two-Pass H3 Director (%s) compiled %s [%s, %d pass(es)]", ctrlModel, shotPtr.ID, val.Status, res.PassCount))
	if err := r.store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

// UpdateShotBlocking persists interactive 3D Action Director scene edits, immediately
// re-bakes OpenPose/Depth/Shaded/End-Keyframe PNGs, and refreshes the shot's H3 prompt contract.
func (r *Runner) UpdateShotBlocking(ctx context.Context, projectID, shotID string, scene *action3d.StageScene) (*Project, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, err
	}
	shotPtr, scenePtr := findShotAndScene(p, shotID)
	if shotPtr == nil {
		return nil, fmt.Errorf("shot %q not found", shotID)
	}
	scene.ShotID = shotPtr.ID
	if scene.Width <= 0 {
		scene.Width = maxInt(320, p.Config.Width/2)
	}
	if scene.Height <= 0 {
		scene.Height = maxInt(180, p.Config.Height/2)
	}
	shotPtr.StageBlocking = scene
	if err := r.bakeShotBlocking(p, shotPtr); err != nil {
		return nil, err
	}
	// Deterministically refresh the 6-section H3 prompt with the updated 3D blocking description.
	req := buildDirectRequest(p, scenePtr, shotPtr)
	if res, err := director.TwoPassDirect(ctx, nil, req); err == nil {
		an := res.Analysis
		val := res.Validation
		shotPtr.DirectorAnalysis = &an
		shotPtr.DirectorPrompt = res.PromptText
		shotPtr.DirectorValidation = &val
	}
	r.emit(p, StageAssets, shotPtr.ID, "info", fmt.Sprintf("Updated 3D Action Director blocking & baked Pose/Depth/Shaded/End-Keyframe for %s", shotPtr.ID))
	if err := r.store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

// RegenerateShot re-renders (or edits) one specific shot without touching upstream stages or other shots.
func (r *Runner) RegenerateShot(ctx context.Context, projectID, shotID, editInstruction string, newSeed int64) (*Project, error) {
	p, err := r.store.Load(projectID)
	if err != nil {
		return nil, err
	}
	shotPtr, parentTail := findShotAndParentTail(p, shotID)
	if shotPtr == nil {
		return nil, fmt.Errorf("shot %q not found", shotID)
	}
	if newSeed > 0 {
		shotPtr.Seed = newSeed
	} else {
		shotPtr.Seed += 97
	}
	backend := r.backendFor(p)
	attemptID := fmt.Sprintf("take-%02d-%s", len(shotPtr.Attempts)+1, randomHex(2))
	isH3 := p.Config.VideoEngine == EngineMiniMaxH3Ref2VA || p.Config.VideoEngine == EngineMiniMaxH3FL2VA
	fullPrompt := composeShotPrompt(p, *shotPtr)
	if isH3 {
		if strings.TrimSpace(shotPtr.DirectorPrompt) == "" {
			_, scenePtr := findShotAndScene(p, shotPtr.ID)
			req := buildDirectRequest(p, scenePtr, shotPtr)
			if dres, derr := director.TwoPassDirect(ctx, nil, req); derr == nil && strings.TrimSpace(dres.PromptText) != "" {
				an := dres.Analysis
				val := dres.Validation
				shotPtr.DirectorAnalysis = &an
				shotPtr.DirectorPrompt = dres.PromptText
				shotPtr.DirectorValidation = &val
			}
		}
		if strings.TrimSpace(shotPtr.DirectorPrompt) != "" {
			fullPrompt = shotPtr.DirectorPrompt
		}
	}
	decorated, validLoRAs, err := ValidateAndDecoratePrompt(p.Config.VideoEngine, fullPrompt, p.Config.LoRAs)
	if err != nil {
		return nil, err
	}

	var res VideoResult
	kind := "render"
	if strings.TrimSpace(editInstruction) != "" {
		kind = "edit"
		shotPtr.EditInstruction = editInstruction
		if _, err := backend.EnsureStageModel(ctx, p, nonEmpty(p.Config.EditModel, "LiveEdit")); err != nil {
			return nil, err
		}
		res, err = backend.EditShotVideo(ctx, p, *shotPtr, attemptID, editInstruction)
	} else {
		if _, err := backend.EnsureStageModel(ctx, p, nonEmpty(p.Config.VideoModel, string(p.Config.VideoEngine))); err != nil {
			return nil, err
		}
		res, err = backend.RenderShotVideo(ctx, p, *shotPtr, attemptID, decorated, validLoRAs, parentTail)
	}
	if err != nil {
		return nil, err
	}
	attempt := ShotAttempt{
		ID:                 attemptID,
		Kind:               kind,
		Engine:             p.Config.VideoEngine,
		Prompt:             decorated,
		Seed:               shotPtr.Seed,
		LoRAs:              validLoRAs,
		Segments:           res.Segments,
		VideoPath:          res.VideoRelPath,
		PreviewPath:        res.PreviewRelPath,
		LatentTailPath:     res.LatentTailPath,
		ContinuationMode:   res.ContinuationMode,
		GuideOverlapFrames: res.GuideOverlapFrames,
		QAScore:            res.QAScore,
		QANotes:            res.QANotes,
		CreatedAt:          time.Now().UTC(),
	}
	shotPtr.Attempts = append(shotPtr.Attempts, attempt)
	shotPtr.SelectedAttemptID = attempt.ID
	shotPtr.LatentTailPath = res.LatentTailPath
	shotPtr.ContinuationMode = res.ContinuationMode
	shotPtr.QAScore = res.QAScore
	shotPtr.QANotes = res.QANotes
	shotPtr.NeedsEdit = res.QAScore < 0.80
	r.emit(p, StageVideoRender, shotID, "info", fmt.Sprintf("Created %s %s (seed %d, QA %.2f)", kind, attempt.ID, attempt.Seed, attempt.QAScore))
	if err := r.store.Save(p); err != nil {
		return nil, err
	}
	return p, nil
}

func (r *Runner) runStage(ctx context.Context, p *Project, st Stage) error {
	backend := r.backendFor(p)
	ss := StageSummary{Status: StatusRunning, StartedAt: time.Now().UTC(), ModelSwaps: 1}
	p.StageStatus[st] = ss

	switch st {
	case StageScreenPlan:
		ss.Total = 1
		if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.LLMModel); err != nil {
			return err
		} else if swapped {
			ss.ModelSwaps = 1
			r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to LLM: %s", p.Config.LLMModel))
		}
		res, err := backend.GenerateScreenPlan(ctx, p)
		if err != nil {
			return err
		}
		p.Characters = res.Characters
		p.Locations = res.Locations
		p.Chapters = res.Chapters
		assignReferenceLines(p)
		linkContinuousFlow(ctx, p)
		NormalizeScreenplayAssetsAndLines(p)
		// Run deterministic screenplay continuity audit right after StageScreenPlan so
		// vanishing cast, 180-degree flips, speaker mismatches, and rushed pacing are fixed before GPU render.
		if preRep := ValidateScreenplayContinuity(p); len(preRep.Issues) > 0 {
			_ = r.store.Save(p)
			if repaired, autoRes, aErr := r.AutoRepairScriptContinuity(ctx, p.ID); aErr == nil && len(autoRes.EditsApplied) > 0 {
				p.Chapters = repaired.Chapters
				r.emit(p, st, "", "info", fmt.Sprintf("Screenplay continuity gate auto-fixed %d issue(s) before asset generation", len(autoRes.EditsApplied)))
			}
		}
		ss.Completed = 1
		ss.Note = fmt.Sprintf("%d characters, %d locations, %d continuous-flow shots + continuity audit & H3 prompts planned", len(p.Characters), len(p.Locations), countShots(p))

	case StageAssets:
		NormalizeScreenplayAssetsAndLines(p)
		total := len(p.Characters) + len(p.Locations)
		ss.Total = total
		ss.ModelSwaps = 0
		done := 0
		// Batch 1: generate ONE 16:9 multi-view Character Turnaround Card per character
		// (2 portraits + 4 full-body views on neutral studio backdrop, zero weather/scenery)
		// and ONE 2x2 empty Location Reference Grid per set under one ImageModel residency.
		if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.ImageModel); err != nil {
			return err
		} else if swapped {
			ss.ModelSwaps++
			r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to Image model: %s", p.Config.ImageModel))
		}
		refBackend, hasRefBackend := backend.(RefImageBackend)
		useTwoPassCards := hasRefBackend && strings.TrimSpace(p.Config.ComfyURL) != "" && !p.Config.DryRun
		if useTwoPassCards {
			// Batch 1a (FLUX.1-Krea-dev loaded ONCE):
			// - 1024x1024 hero close-up portrait per character
			// - ONE single-room 1344x768 empty architectural plate per location (zero 2x2 room grids)
			// - ONE isolated 1344x768 product still per hero prop
			for i := range p.Characters {
				if err := ctx.Err(); err != nil {
					return err
				}
				c := &p.Characters[i]
				if c.FaceImagePath == "" {
					rel, err := refBackend.GenerateSizedImage(ctx, p, buildCharacterHeroPortraitPromptForStyle(p, *c), fmt.Sprintf("assets/%s_portrait.png", c.ID), 1024, 1024)
					if err != nil {
						return err
					}
					c.FaceImagePath = rel
					_ = r.store.Save(p)
				}
			}
			for i := range p.Locations {
				if err := ctx.Err(); err != nil {
					return err
				}
				loc := &p.Locations[i]
				if loc.ImagePath == "" {
					var locPrompt, outRel string
					if strings.EqualFold(loc.Kind, "prop") {
						locPrompt = loc.VisualPrompt
						outRel = fmt.Sprintf("assets/%s.png", loc.ID)
						loc.SheetLayout = "standalone_prop"
					} else {
						locPrompt = buildLocationEstablishingPromptForStyle(p, *loc)
						outRel = fmt.Sprintf("assets/%s.png", loc.ID)
						loc.SheetLayout = "single_room"
					}
					rel, err := refBackend.GenerateSizedImage(ctx, p, locPrompt, outRel, 1344, 768)
					if err != nil {
						return err
					}
					loc.ImagePath = rel
					loc.GridSheetPath = ""
					loc.ReverseImagePath = ""
				}
				done++
				ss.Completed = done
				p.StageStatus[st] = ss
				_ = r.store.Save(p)
			}
			// Batch 1b (FLUX.1-Kontext-dev loaded ONCE): identity-locked 768x1024 full-body
			// standing view conditioned on each character's verified portrait, then lossless
			// single-character diptych stitch (portrait + full-body pose of ONE character only).
			for i := range p.Characters {
				if err := ctx.Err(); err != nil {
					return err
				}
				c := &p.Characters[i]
				if (c.TurnaroundSheetPath == "" || c.TurnaroundSheetPath == c.FaceImagePath) && c.FaceImagePath != "" {
					bodyRel, err := refBackend.GenerateRefGuidedImage(ctx, p, buildCharacterFullBodyPromptForStyle(p, *c), c.FaceImagePath, fmt.Sprintf("assets/%s_fullbody.png", c.ID), 768, 1024)
					if err != nil {
						return err
					}
					c.BodyImagePath = bodyRel
					cardAbs, cardRel, err := r.store.ArtifactPath(p.ID, fmt.Sprintf("assets/%s_card.png", c.ID))
					if err != nil {
						return err
					}
					faceAbs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(c.FaceImagePath))
					bodyAbs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(bodyRel))
					if err := StitchCharacterDiptych(faceAbs, bodyAbs, cardAbs); err != nil {
						return err
					}
					c.TurnaroundSheetPath = cardRel
					c.SheetLayout = "portrait_fullbody"
				}
				done++
				ss.Completed = done
				p.StageStatus[st] = ss
				_ = r.store.Save(p)
			}
		} else {
			for i := range p.Characters {
				if err := ctx.Err(); err != nil {
					return err
				}
				c := &p.Characters[i]
				if c.TurnaroundSheetPath == "" {
					cardPrompt := buildCharacterTurnaroundPromptForStyle(p, *c)
					rel, err := backend.GenerateImage(ctx, p, cardPrompt, fmt.Sprintf("assets/%s_card.png", c.ID))
					if err != nil {
						return err
					}
					c.TurnaroundSheetPath = rel
					c.FaceImagePath = rel
					c.BodyImagePath = rel
				}
				done++
				ss.Completed = done
				p.StageStatus[st] = ss
				_ = r.store.Save(p)
			}
			for i := range p.Locations {
				if err := ctx.Err(); err != nil {
					return err
				}
				loc := &p.Locations[i]
				if loc.GridSheetPath == "" && loc.ImagePath == "" {
					var locPrompt, outRel string
					if strings.EqualFold(loc.Kind, "prop") {
						locPrompt = loc.VisualPrompt
						outRel = fmt.Sprintf("assets/%s.png", loc.ID)
					} else {
						locPrompt = buildLocationEstablishingPromptForStyle(p, *loc)
						outRel = fmt.Sprintf("assets/%s.png", loc.ID)
					}
					rel, err := backend.GenerateImage(ctx, p, locPrompt, outRel)
					if err != nil {
						return err
					}
					loc.ImagePath = rel
					if !strings.EqualFold(loc.Kind, "prop") {
						loc.GridSheetPath = rel
					}
				}
				done++
				ss.Completed = done
				p.StageStatus[st] = ss
				_ = r.store.Save(p)
			}
		}
		// Bake 3D Action Director spatial blocking passes (Pose, Depth, Shaded, End-Keyframe)
		// and compile deterministic baseline H3 prompts before Batch 2 VLM/Director pass.
		bakedShots := 0
		for ci := range p.Chapters {
			for si := range p.Chapters[ci].Scenes {
				sc := &p.Chapters[ci].Scenes[si]
				for hi := range sc.Shots {
					sh := &sc.Shots[hi]
					if err := r.bakeShotBlocking(p, sh); err == nil {
						bakedShots++
					}
					if strings.TrimSpace(sh.DirectorPrompt) == "" {
						req := buildDirectRequest(p, sc, sh)
						if res, dErr := director.TwoPassDirect(ctx, nil, req); dErr == nil {
							an := res.Analysis
							val := res.Validation
							sh.DirectorAnalysis = &an
							sh.DirectorPrompt = res.PromptText
							sh.DirectorValidation = &val
						}
					}
				}
			}
		}
		if bakedShots > 0 {
			r.emit(p, st, "", "info", fmt.Sprintf("Baked 3D Action Director passes (Pose/Depth/Shaded/End-Keyframe) for %d shot(s)", bakedShots))
		}
		// Batch 2: swap ONCE to VLM/Controlling model to verify all character cards
		// and (for live MiniMax H3 runs) execute Two-Pass Directing under the same model residency.
		// On single-GPU ComfyUI hosts where the LLM/VLM server is intentionally stopped during
		// ComfyUI asset generation to free VRAM, gracefully defer VLM QA & directing to the
		// dedicated directing/review stage rather than failing after rendering all asset cards.
		if len(p.Characters) > 0 && strings.TrimSpace(p.Config.VLMModel) != "" {
			swapped, swapErr := backend.EnsureStageModel(ctx, p, p.Config.VLMModel)
			if swapErr != nil && strings.TrimSpace(p.Config.ComfyURL) != "" {
				r.emit(p, st, "", "info", fmt.Sprintf("VLM endpoint offline during ComfyUI asset pass (%v); deferring card QA & directing to dedicated stage", swapErr))
			} else if swapErr != nil {
				return swapErr
			} else {
				if swapped {
					ss.ModelSwaps++
					r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to VLM QA: %s", p.Config.VLMModel))
				}
			var retryChars []int
			for i := range p.Characters {
				if err := ctx.Err(); err != nil {
					return err
				}
				c := &p.Characters[i]
				pass, score, note, err := backend.CheckConsistency(ctx, p, c.Name, c.FaceImagePath, c.VisualPrompt)
				if err != nil {
					return err
				}
				c.ConsistencyPass = pass
				c.ConsistencyNote = fmt.Sprintf("score %.2f: %s", score, note)
				if !p.Config.DryRun && (!pass || score < 0.85) {
					retryChars = append(retryChars, i)
				}
				r.emit(p, st, "", "info", fmt.Sprintf("Asset card verified: %s (Picture %d, consistency %.2f)", c.Name, c.SlotIndex, score))
			}
			if len(retryChars) > 0 {
				if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.ImageModel); err == nil && swapped {
					ss.ModelSwaps++
				}
				for _, idx := range retryChars {
					c := &p.Characters[idx]
					refinedPrompt := c.VisualPrompt + ", ultra-sharp studio cinema portrait, clear facial features, balanced three-point key lighting, clean background"
					if rel, err := backend.GenerateImage(ctx, p, refinedPrompt, fmt.Sprintf("assets/%s_face_v2.png", c.ID)); err == nil {
						c.FaceImagePath = rel
						r.emit(p, st, "", "info", fmt.Sprintf("Regenerated low-QA character card for %s -> %s", c.Name, rel))
					}
				}
				if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.VLMModel); err == nil && swapped {
					ss.ModelSwaps++
				}
				for _, idx := range retryChars {
					c := &p.Characters[idx]
					if pass, score, note, err := backend.CheckConsistency(ctx, p, c.Name, c.FaceImagePath, c.VisualPrompt); err == nil {
						c.ConsistencyPass = pass
						c.ConsistencyNote = fmt.Sprintf("retry score %.2f: %s", score, note)
					}
				}
			}
			isH3 := p.Config.VideoEngine == EngineMiniMaxH3Ref2VA || p.Config.VideoEngine == EngineMiniMaxH3FL2VA
			if !p.Config.DryRun && isH3 {
				directed := 0
				for ci := range p.Chapters {
					for si := range p.Chapters[ci].Scenes {
						sc := &p.Chapters[ci].Scenes[si]
						for hi := range sc.Shots {
							sh := &sc.Shots[hi]
							req := buildDirectRequest(p, sc, sh)
							if res, dErr := backend.DirectShot(ctx, p, req); dErr == nil {
								an := res.Analysis
								val := res.Validation
								sh.DirectorAnalysis = &an
								sh.DirectorPrompt = res.PromptText
								sh.DirectorValidation = &val
								directed++
							}
						}
					}
				}
				if directed > 0 {
					r.emit(p, st, "", "info", fmt.Sprintf("Live Two-Pass Director (%s) compiled %d H3 prompt(s)", p.ControllingModel(), directed))
				}
			}
			_ = r.store.Save(p)
			}
		}
		ss.Note = fmt.Sprintf("Batched %d images + %d 3D blocking sets then VLM QA (%d model swaps)", done, bakedShots, ss.ModelSwaps)

	case StageAudio:
		ss.Total = countShots(p)
		ss.ModelSwaps = 0
		if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.TTSModel); err != nil {
			return err
		} else if swapped {
			ss.ModelSwaps++
			r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to TTS: %s", p.Config.TTSModel))
		}
		voices := map[string]string{}
		for _, c := range p.Characters {
			voices[c.ID] = c.VoiceProfile
		}
		done := 0
		for ci := range p.Chapters {
			for si := range p.Chapters[ci].Scenes {
				for hi := range p.Chapters[ci].Scenes[si].Shots {
					if err := ctx.Err(); err != nil {
						return err
					}
					sh := &p.Chapters[ci].Scenes[si].Shots[hi]
					if sh.AudioPath == "" || !sh.Locked {
						res, err := backend.GenerateDialogAudio(ctx, p, *sh, nonEmpty(voices[sh.SpeakerID], "narrator"), fmt.Sprintf("audio/%s.wav", sh.ID))
						if err != nil {
							return err
						}
						sh.AudioPath = res.AudioRelPath
						sh.MeasuredAudioSec = res.DurationSec
						sh.AudioTranscript = res.Transcript
						if res.DurationSec > sh.TargetSeconds {
							sh.TargetSeconds = res.DurationSec
						}
					}
					done++
					ss.Completed = done
					p.StageStatus[st] = ss
					r.emit(p, st, sh.ID, "info", fmt.Sprintf("Audio synced for %s: %.2fs", sh.ID, sh.MeasuredAudioSec))
					_ = r.store.Save(p)
				}
			}
		}
		ss.Note = fmt.Sprintf("Synthesized & timed %d dialog clips", done)

	case StageVideoRender:
		ss.Total = countShots(p)
		ss.ModelSwaps = 0
		targetVideo := nonEmpty(p.Config.VideoModel, string(p.Config.VideoEngine))
		if swapped, err := backend.EnsureStageModel(ctx, p, targetVideo); err != nil {
			return err
		} else if swapped {
			ss.ModelSwaps++
			r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to Video engine: %s", targetVideo))
		}
		done := 0
		for ci := range p.Chapters {
			for si := range p.Chapters[ci].Scenes {
				prevTail := ""
				for hi := range p.Chapters[ci].Scenes[si].Shots {
					if err := ctx.Err(); err != nil {
						return err
					}
					sh := &p.Chapters[ci].Scenes[si].Shots[hi]
					if sh.Locked && sh.SelectedAttemptID != "" {
						prevTail = sh.LatentTailPath
						done++
						ss.Completed = done
						continue
					}
					attemptID := fmt.Sprintf("take-%02d-%s", len(sh.Attempts)+1, randomHex(2))
					isH3 := p.Config.VideoEngine == EngineMiniMaxH3Ref2VA || p.Config.VideoEngine == EngineMiniMaxH3FL2VA
					fullPrompt := composeShotPrompt(p, *sh)
					if isH3 {
						if strings.TrimSpace(sh.DirectorPrompt) == "" {
							req := buildDirectRequest(p, &p.Chapters[ci].Scenes[si], sh)
							if dres, derr := director.TwoPassDirect(ctx, nil, req); derr == nil && strings.TrimSpace(dres.PromptText) != "" {
								an := dres.Analysis
								val := dres.Validation
								sh.DirectorAnalysis = &an
								sh.DirectorPrompt = dres.PromptText
								sh.DirectorValidation = &val
							}
						}
						if strings.TrimSpace(sh.DirectorPrompt) != "" {
							fullPrompt = sh.DirectorPrompt
						}
					}
					decorated, validLoRAs, err := ValidateAndDecoratePrompt(p.Config.VideoEngine, fullPrompt, p.Config.LoRAs)
					if err != nil {
						return err
					}
					parentTail := ""
					if sh.Mode == "continue" {
						parentTail = prevTail
					}
					res, err := backend.RenderShotVideo(ctx, p, *sh, attemptID, decorated, validLoRAs, parentTail)
					if err != nil {
						return err
					}
					attempt := ShotAttempt{
						ID:                 attemptID,
						Kind:               "render",
						Engine:             p.Config.VideoEngine,
						Prompt:             decorated,
						Seed:               sh.Seed,
						LoRAs:              validLoRAs,
						Segments:           res.Segments,
						VideoPath:          res.VideoRelPath,
						PreviewPath:        res.PreviewRelPath,
						LatentTailPath:     res.LatentTailPath,
						ContinuationMode:   res.ContinuationMode,
						GuideOverlapFrames: res.GuideOverlapFrames,
						QAScore:            res.QAScore,
						QANotes:            res.QANotes,
						CreatedAt:          time.Now().UTC(),
					}
					sh.Attempts = append(sh.Attempts, attempt)
					sh.SelectedAttemptID = attempt.ID
					sh.LatentTailPath = res.LatentTailPath
					sh.ContinuationMode = res.ContinuationMode
					sh.QAScore = res.QAScore
					sh.QANotes = res.QANotes
					sh.InputDigest = ComputeShotInputDigest(p, &p.Chapters[ci].Scenes[si], sh)
					sh.RenderedDigest = sh.InputDigest
					sh.Stale = false
					sh.StaleReason = ""
					prevTail = res.LatentTailPath
					done++
					ss.Completed = done
					p.StageStatus[st] = ss
					r.emit(p, st, sh.ID, "info", fmt.Sprintf("Rendered %s (%s, %d seg, initial QA %.2f)", sh.ID, res.ContinuationMode, res.Segments, res.QAScore))
					_ = r.store.Save(p)
				}
			}
		}
		ss.Note = fmt.Sprintf("Rendered %d shots via %s (%d steps)", done, p.Config.VideoEngine, p.VRAMPlan.RecommendedSteps)

	case StageVideoReview:
		var targets []struct {
			scene *Scene
			shot  *Shot
		}
		for ci := range p.Chapters {
			for si := range p.Chapters[ci].Scenes {
				sc := &p.Chapters[ci].Scenes[si]
				for hi := range sc.Shots {
					sh := &sc.Shots[hi]
					if !sh.Locked && selectedAttempt(*sh) != nil {
						targets = append(targets, struct {
							scene *Scene
							shot  *Shot
						}{scene: sc, shot: sh})
					}
				}
			}
		}
		ss.Total = len(targets)
		ss.ModelSwaps = 0
		ctrlModel := p.ControllingModel()
		if len(targets) > 0 {
			if swapped, err := backend.EnsureStageModel(ctx, p, ctrlModel); err != nil {
				return err
			} else if swapped {
				ss.ModelSwaps++
				r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to controlling model (%s) for video consistency review", ctrlModel))
			}
		}
		done := 0
		flaggedCount := 0
		for _, tgt := range targets {
			if err := ctx.Err(); err != nil {
				return err
			}
			rev, err := r.executeShotReview(ctx, backend, p, tgt.scene, tgt.shot, 1, nil)
			if err != nil {
				return err
			}
			if tgt.shot.Review != nil {
				for fi := range tgt.shot.Review.Findings {
					tgt.shot.Review.Findings[fi] = ClassifyFinding(tgt.shot.Review.Findings[fi], tgt.shot)
				}
			}
			done++
			ss.Completed = done
			p.StageStatus[st] = ss
			level := "info"
			verdict := "PASS"
			if tgt.shot.NeedsEdit {
				flaggedCount++
				level = "warn"
				verdict = fmt.Sprintf("FLAGGED (%d findings)", len(rev.Findings))
			}
			r.emit(p, st, tgt.shot.ID, level, fmt.Sprintf("Review %s (%s): %.2f [char %.2f / set %.2f / act %.2f] %s — %s",
				tgt.shot.ID, ctrlModel, rev.OverallScore, rev.CharacterScore, rev.SettingScore, rev.ActionScore, verdict, rev.Summary))
			_ = r.store.Save(p)
		}
		refreshReviewSummary(p)
		ss.Note = fmt.Sprintf("Reviewed %d shot(s) via %s (%d passed, %d flagged for edit)", done, ctrlModel, done-flaggedCount, flaggedCount)

	case StageVideoEdit:
		type editTarget struct {
			scene      *Scene
			shot       *Shot
			prevReview *ShotReview
		}
		var targets []editTarget
		for ci := range p.Chapters {
			for si := range p.Chapters[ci].Scenes {
				sc := &p.Chapters[ci].Scenes[si]
				for hi := range sc.Shots {
					sh := &sc.Shots[hi]
					if sh.NeedsEdit && !sh.Locked {
						var prevCopy *ShotReview
						if sh.Review != nil {
							cp := *sh.Review
							prevCopy = &cp
						}
						targets = append(targets, editTarget{scene: sc, shot: sh, prevReview: prevCopy})
					}
				}
			}
		}
		ss.Total = len(targets)
		ss.ModelSwaps = 0
		editModel := nonEmpty(p.Config.EditModel, "LiveEdit")
		if len(targets) > 0 {
			if swapped, err := backend.EnsureStageModel(ctx, p, editModel); err != nil {
				return err
			} else if swapped {
				ss.ModelSwaps++
				r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to Edit model: %s", editModel))
			}
		}
		done := 0
		for _, tgt := range targets {
			if err := ctx.Err(); err != nil {
				return err
			}
			sh := tgt.shot
			// Script-Edit sub-step inside StageVideoEdit: if the controlling VLM flagged a
			// dialog/script/blocking defect, repair the shot's script & recompile its H3 prompt first.
			if tgt.prevReview != nil {
				var scriptFindings []string
				for _, f := range tgt.prevReview.Findings {
					cat := strings.ToLower(strings.TrimSpace(f.Category))
					if cat == "dialog" || cat == "script" || cat == "blocking" || (cat == "action" && strings.EqualFold(f.Severity, "major")) {
						scriptFindings = append(scriptFindings, f.Detail)
					}
				}
				if len(scriptFindings) > 0 {
					note := "SCRIPT REVISION: " + strings.Join(scriptFindings, "; ")
					if !strings.Contains(sh.VisualPrompt, "SCRIPT REVISION:") {
						sh.VisualPrompt = strings.TrimSpace(sh.VisualPrompt) + " (" + truncateText(note, 220) + ")"
					}
					req := buildDirectRequest(p, tgt.scene, sh)
					if dres, dErr := director.TwoPassDirect(ctx, nil, req); dErr == nil {
						an := dres.Analysis
						val := dres.Validation
						sh.DirectorAnalysis = &an
						sh.DirectorPrompt = dres.PromptText
						sh.DirectorValidation = &val
					}
					r.emit(p, st, sh.ID, "info", fmt.Sprintf("Applied script-edit revision on %s before visual re-render (%d finding(s))", sh.ID, len(scriptFindings)))
				}
			}
			attemptID := fmt.Sprintf("edit-%02d-%s", len(sh.Attempts)+1, randomHex(2))
			baseInstr := nonEmpty(sh.EditInstruction, "clean visual artifacts and preserve canonical character/location consistency")
			enrichedInstr := composeEditPrompt(p, *sh, baseInstr)
			res, err := backend.EditShotVideo(ctx, p, *sh, attemptID, enrichedInstr)
			if err != nil {
				return err
			}
			attempt := ShotAttempt{
				ID:               attemptID,
				Kind:             "edit",
				Engine:           p.Config.VideoEngine,
				Prompt:           enrichedInstr,
				Seed:             sh.Seed,
				Segments:         res.Segments,
				VideoPath:        res.VideoRelPath,
				PreviewPath:      res.PreviewRelPath,
				LatentTailPath:   res.LatentTailPath,
				ContinuationMode: res.ContinuationMode,
				QAScore:          res.QAScore,
				QANotes:          res.QANotes,
				CreatedAt:        time.Now().UTC(),
			}
			sh.Attempts = append(sh.Attempts, attempt)
			sh.SelectedAttemptID = attempt.ID
			sh.QAScore = res.QAScore
			sh.QANotes = res.QANotes
			sh.NeedsEdit = false
			done++
			ss.Completed = done
			p.StageStatus[st] = ss
			r.emit(p, st, sh.ID, "info", fmt.Sprintf("Edited %s via %s (%s)", sh.ID, editModel, truncateText(baseInstr, 120)))
			_ = r.store.Save(p)
		}

		// Closed-loop re-verification: swap ONCE back to the controlling model to verify
		// ONLY the edited clips resolved their consistency findings (bounded to 1 re-check round).
		reverifiedPass := 0
		if len(targets) > 0 {
			ctrlModel := p.ControllingModel()
			if swapped, err := backend.EnsureStageModel(ctx, p, ctrlModel); err == nil && swapped {
				ss.ModelSwaps++
				r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo back to controlling model (%s) to re-verify %d edited shot(s)", ctrlModel, len(targets)))
			}
			for _, tgt := range targets {
				if err := ctx.Err(); err != nil {
					return err
				}
				nextRound := 2
				if tgt.prevReview != nil && tgt.prevReview.Round >= 1 {
					nextRound = tgt.prevReview.Round + 1
				}
				reRev, err := r.executeShotReview(ctx, backend, p, tgt.scene, tgt.shot, nextRound, tgt.prevReview)
				if err != nil {
					continue
				}
				if reRev.Pass {
					reverifiedPass++
				}
				r.emit(p, st, tgt.shot.ID, "info", fmt.Sprintf("Re-verified %s via %s: %.2f -> %.2f (%s)",
					tgt.shot.ID, ctrlModel, reRev.BeforeScore, reRev.OverallScore, map[bool]string{true: "PASS", false: "STILL FLAGGED"}[reRev.Pass]))
				_ = r.store.Save(p)
			}
		}
		refreshReviewSummary(p)
		if done > 0 {
			ss.Note = fmt.Sprintf("Corrected %d flagged shot(s); %d/%d passed controlling-model re-review", done, reverifiedPass, done)
		} else {
			ss.Note = "0 shots flagged — all clips passed controlling-model consistency review"
		}

	case StageComposite:
		ss.Total = 1
		ss.ModelSwaps = 0
		var items []ShotTimelineItem
		for _, ch := range p.Chapters {
			for _, sc := range ch.Scenes {
				for _, sh := range sc.Shots {
					att := selectedAttempt(sh)
					if att == nil || att.VideoPath == "" {
						continue
					}
					dur := sh.MeasuredAudioSec
					if dur <= 0 {
						dur = sh.TargetSeconds
					}
					isH3NativeAV := (att.Engine == EngineMiniMaxH3Ref2VA || att.Engine == EngineMiniMaxH3FL2VA) && strings.HasSuffix(strings.ToLower(att.VideoPath), ".mp4")
					vidAbs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath))
					trimStart := 0.0
					if isH3NativeAV {
						if actualDur := probeMediaDuration(ctx, vidAbs); actualDur > 0.5 {
							dur = actualDur
						}
						if sh.Mode == "continue" && sh.TransitionIn == "continuous_latent" {
							// Trim the exact anchored overlap prefix frames (e.g. last-half overlap 90-175f, or legacy 5f)
							// so Shot N -> Shot N+1 plays seamlessly with zero repeated frames!
							overlapF := att.GuideOverlapFrames
							if overlapF <= 0 {
								overlapF = 5
							}
							trimStart = float64(overlapF) / float64(maxInt(1, p.Config.FPS))
							if dur > trimStart+0.5 {
								dur -= trimStart
							}
						}
					}
					trimEnd := 0.0
					overlapFade := 0.0
					fpsF := float64(maxInt(1, p.Config.FPS))
					if sh.NLE != nil {
						if sh.NLE.TrimInFrames > 0 {
							trimStart += float64(sh.NLE.TrimInFrames) / fpsF
							if dur > trimStart+0.5 {
								dur -= float64(sh.NLE.TrimInFrames) / fpsF
							}
						}
						if sh.NLE.TrimOutFrames > 0 {
							trimEnd = float64(sh.NLE.TrimOutFrames) / fpsF
						}
						if sh.NLE.OverlapSwitch != nil && sh.NLE.OverlapSwitch.Enabled && sh.NLE.OverlapSwitch.FadeFrames > 0 {
							overlapFade = float64(sh.NLE.OverlapSwitch.FadeFrames) / fpsF
						}
					}
					item := ShotTimelineItem{
						ShotID:             sh.ID,
						VideoAbs:           vidAbs,
						DialogText:         sh.DialogText,
						DurationSec:        dur,
						TransitionIn:       sh.TransitionIn,
						PreserveVideoAudio: isH3NativeAV,
						TrimStartSec:       trimStart,
						TrimEndSec:         trimEnd,
						OverlapFadeSec:     overlapFade,
					}
					if sh.AudioPath != "" && !isH3NativeAV {
						item.AudioAbs = filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(sh.AudioPath))
					}
					items = append(items, item)
				}
			}
		}
		compRes, err := backend.CompositeTimeline(ctx, p, items, "composite/master_cut.mp4", "composite/subtitles.srt")
		if err != nil {
			return err
		}
		p.CompositePath = compRes.VideoRelPath
		p.SubtitlesPath = compRes.SubtitlesRelPath
		ss.Completed = 1
		ss.Note = fmt.Sprintf("Composited %d shots + SRT -> %s", len(items), compRes.VideoRelPath)

	case StageUpscale:
		ss.Total = 1
		ss.ModelSwaps = 0
		scale := maxInt(1, p.Config.UpscaleScale)
		outPath, err := backend.UpscaleVideo(ctx, p, p.CompositePath, scale, fmt.Sprintf("upscale/final_%dx.mp4", scale))
		if err != nil {
			return err
		}
		p.UpscaledPath = outPath
		ss.Completed = 1
		ss.Note = fmt.Sprintf("Upscaled %dx -> %s", scale, outPath)
	}

	ss.Status = StatusCompleted
	ss.EndedAt = time.Now().UTC()
	p.StageStatus[st] = ss
	return nil
}

// shotAllCharacterIDs returns every character physically present in the shot
// (foreground CharacterIDs followed by BackgroundCharacterIDs, deduplicated) so
// EVERY person visible in the room receives their canonical Character Card reference!
func shotAllCharacterIDs(sh Shot) []string {
	seen := map[string]bool{}
	var out []string
	for _, cid := range sh.CharacterIDs {
		cid = strings.TrimSpace(cid)
		if cid != "" && !seen[cid] {
			seen[cid] = true
			out = append(out, cid)
		}
	}
	for _, cid := range sh.BackgroundCharacterIDs {
		cid = strings.TrimSpace(cid)
		if cid != "" && !seen[cid] {
			seen[cid] = true
			out = append(out, cid)
		}
	}
	return out
}

// sceneCanonicalCastOrder returns the deterministic, scene-wide cast ordering so
// <Picture 1..N> and <Subject 1..N> stay locked across every shot in a scene even
// when different characters take turns speaking first. It anchors on first appearance
// in sc.Shots (the scene's opening staging order) before falling back to
// SceneState.PresentCharacterIDs (which digest normalization sorts alphabetically)
// and Project.Characters.
func sceneCanonicalCastOrder(p *Project, sc *Scene) []string {
	seen := map[string]bool{}
	var order []string
	add := func(cid string) {
		cid = strings.TrimSpace(cid)
		if cid != "" && !seen[cid] {
			seen[cid] = true
			order = append(order, cid)
		}
	}
	if sc != nil {
		for _, candidate := range sc.Shots {
			for _, cid := range shotAllCharacterIDs(candidate) {
				add(cid)
			}
		}
		if sc.SceneState != nil {
			for _, cid := range sc.SceneState.PresentCharacterIDs {
				add(cid)
			}
		}
	}
	if p != nil {
		for _, c := range p.Characters {
			add(c.ID)
		}
	}
	return order
}

// sceneCanonicalCharacterIDs returns every character present in sh
// (CharacterIDs U BackgroundCharacterIDs) strictly in the scene's locked canonical
// order so <Picture N> / <Subject N> never reshuffle mid-scene on speaker switches.
func sceneCanonicalCharacterIDs(p *Project, sc *Scene, sh Shot) []string {
	raw := shotAllCharacterIDs(sh)
	if len(raw) <= 1 {
		return raw
	}
	present := make(map[string]bool, len(raw))
	for _, cid := range raw {
		present[cid] = true
	}
	emitted := make(map[string]bool, len(raw))
	out := make([]string, 0, len(raw))
	for _, cid := range sceneCanonicalCastOrder(p, sc) {
		if present[cid] && !emitted[cid] {
			emitted[cid] = true
			out = append(out, cid)
		}
	}
	for _, cid := range raw {
		if !emitted[cid] {
			emitted[cid] = true
			out = append(out, cid)
		}
	}
	return out
}

func characterCardImagePath(c CharacterCard) string {
	// Prefer one single-character portrait+fullbody card per character (locks both face & full
	// period wardrobe), falling back cleanly to standalone portrait when no full-body sheet exists.
	return nonEmpty(c.TurnaroundSheetPath, c.FaceImagePath)
}

func locationSheetImagePath(l AssetCard) string {
	// Prefer standalone single-view empty room plate over multi-panel 2x2 grids so H3 never
	// hallucinates split-screen framing or jumps between rooms mid-shot.
	return nonEmpty(l.ImagePath, l.GridSheetPath)
}

func cleanCharacterVisualPrompt(c CharacterCard) string {
	clean := strings.TrimSpace(c.VisualPrompt)
	for _, rm := range []string{
		", 35mm cinema portrait.", "35mm cinema portrait.", ", 35mm cinema portrait",
		"rain-slicked ", "rain-soaked ", "wet ",
		", knitting needles", "knitting needles,", "knitting needles",
		", chess board before him", "chess board before him", ", chess board", "chess board",
		", wing chair by the fire", "wing chair by the fire", ", armchair by fire", "armchair by fire",
		", standing stiffly in a small parlour", "standing stiffly in a small parlour",
		", seated by firelight", "seated by firelight", ", by the fire",
	} {
		clean = strings.ReplaceAll(clean, rm, "")
	}
	return strings.TrimRight(strings.TrimSpace(clean), ".,; ")
}

func isStylizedProject(p *Project) bool {
	if p == nil {
		return false
	}
	s := strings.ToLower(strings.TrimSpace(p.Config.FlavourSkill + " " + p.Config.VisualStyle))
	return strings.Contains(s, "cartoon") || strings.Contains(s, "anime") || strings.Contains(s, "cel") || strings.Contains(s, "animated") || strings.Contains(s, "comic")
}

func buildCharacterHeroPortraitPromptForStyle(p *Project, c CharacterCard) string {
	if isStylizedProject(p) {
		clean := cleanCharacterVisualPrompt(c)
		skill := director.FindFlavourSkill(p.Config.FlavourSkill)
		styleLead := nonEmpty(strings.TrimSpace(p.Config.VisualStyle), nonEmpty(skill.AssetStyleLead, "High-budget stylized adult-animated 2D/3D cartoon character model sheet art with crisp dark ink outlines and bold cel shading"))
		return fmt.Sprintf(
			"%s — close-up head-and-shoulders character portrait on a plain solid neutral mid-grey backdrop with clean even studio lighting, expressive face looking slightly off-camera: %s. Sharp clean ink lines, bold color blocking, zero photorealism.",
			styleLead, clean,
		)
	}
	return buildCharacterHeroPortraitPrompt(c)
}

func buildCharacterFullBodyPromptForStyle(p *Project, c CharacterCard) string {
	if isStylizedProject(p) {
		clean := cleanCharacterVisualPrompt(c)
		skill := director.FindFlavourSkill(p.Config.FlavourSkill)
		styleLead := nonEmpty(strings.TrimSpace(p.Config.VisualStyle), nonEmpty(skill.AssetStyleLead, "High-budget stylized adult-animated 2D/3D cartoon character model sheet art with crisp dark ink outlines and bold cel shading"))
		return fmt.Sprintf(
			"Keep the exact same stylized cartoon character, identical face, hair/fur, silhouette, and proportions from the reference portrait, now shown head-to-toe in a single full-body standing turnaround view centered on the exact same plain solid neutral mid-grey backdrop with clean cel-shaded lighting: %s. %s.",
			clean, styleLead,
		)
	}
	return buildCharacterFullBodyFromPortraitPrompt(c)
}

func buildCharacterTurnaroundPromptForStyle(p *Project, c CharacterCard) string {
	if isStylizedProject(p) {
		clean := cleanCharacterVisualPrompt(c)
		skill := director.FindFlavourSkill(p.Config.FlavourSkill)
		styleLead := nonEmpty(strings.TrimSpace(p.Config.VisualStyle), nonEmpty(skill.AssetStyleLead, "High-budget stylized adult-animated 2D/3D cartoon character model sheet art with crisp dark ink outlines and bold cel shading"))
		return fmt.Sprintf(
			"16:9 %s two-panel character reference sheet on a plain solid neutral mid-grey backdrop: left panel shows one large expressive close-up portrait, right panel shows one single full-body head-to-toe standing view of the exact same character wearing identical outfit: %s. Crisp ink linework, vibrant cel shading, zero photorealism.",
			styleLead, clean,
		)
	}
	return buildCharacterTurnaroundPrompt(c)
}

func buildLocationEstablishingPromptForStyle(p *Project, l AssetCard) string {
	if isStylizedProject(p) {
		clean := strings.TrimRight(strings.TrimSpace(l.VisualPrompt), ". ")
		skill := director.FindFlavourSkill(p.Config.FlavourSkill)
		styleLead := nonEmpty(strings.TrimSpace(p.Config.VisualStyle), nonEmpty(skill.AssetStyleLead, "High-budget stylized adult-animated 2D/3D cartoon background production art with crisp ink outlines and bold cel-shaded atmospheric lighting"))
		return fmt.Sprintf(
			"Single full-frame 16:9 wide-angle %s of ONE unified empty environment with zero people (never split-screen or multi-panel): %s. Crisp architectural ink lines, vivid dramatic color contrast, atmospheric lighting, zero photorealism.",
			styleLead, clean,
		)
	}
	return buildLocationEstablishingPrompt(l)
}

func buildCharacterHeroPortraitPrompt(c CharacterCard) string {
	clean := cleanCharacterVisualPrompt(c)
	return fmt.Sprintf(
		"Authentic 35mm film studio close-up head-and-shoulders portrait photograph on a plain solid neutral mid-grey studio cyclorama backdrop with soft balanced three-point key lighting, natural human skin pores and fine hair texture, eyes sharp in focus looking calmly slightly off-camera: %s. Shot on 85mm cinema prime lens, subtle Kodak 35mm film grain, realistic costume tailoring and fabric weave.",
		clean,
	)
}

func buildCharacterFullBodyFromPortraitPrompt(c CharacterCard) string {
	clean := cleanCharacterVisualPrompt(c)
	return fmt.Sprintf(
		"Keep the exact same person, identical face, hair, age, and facial features from the reference portrait, now photographed head-to-toe in a single full-body standing studio reference portrait centered on the exact same plain solid neutral mid-grey studio cyclorama backdrop with soft even studio lighting, wearing the complete matching period costume with period shoes visible on the studio floor: %s. Single standing person facing slightly three-quarters toward camera, relaxed natural posture, razor-sharp face and hands, authentic 35mm film photography.",
		clean,
	)
}

func buildCharacterTurnaroundPrompt(c CharacterCard) string {
	clean := cleanCharacterVisualPrompt(c)
	return fmt.Sprintf(
		"16:9 live-action film production two-panel character reference card on a plain solid neutral mid-grey studio cyclorama backdrop with soft balanced studio lighting: left panel shows one large close-up head-and-shoulders portrait, right panel shows one single full-body head-to-toe standing view of the exact same person wearing identical costume: %s. Authentic 35mm cinema photography.",
		clean,
	)
}

func buildLocationEstablishingPrompt(l AssetCard) string {
	clean := strings.TrimRight(strings.TrimSpace(l.VisualPrompt), ". ")
	return fmt.Sprintf(
		"Single full-frame 16:9 wide-angle 35mm cinema architectural establishing photograph of ONE unified empty film set space with zero people (never split-screen or multi-panel): %s. Authentic 1902 period craftsmanship, motivated practical lighting, natural shadow depth, shot on 28mm cinema prime lens with fine 35mm film grain.",
		clean,
	)
}

func buildLocationGridPrompt(l AssetCard) string {
	return buildLocationEstablishingPrompt(l)
}

func assignReferenceLines(p *Project) {
	byID := map[string]CharacterCard{}
	for _, c := range p.Characters {
		byID[c.ID] = c
	}
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			for hi := range p.Chapters[ci].Scenes[si].Shots {
				sh := &p.Chapters[ci].Scenes[si].Shots[hi]
				var parts []string
				for _, cid := range sceneCanonicalCharacterIDs(p, &p.Chapters[ci].Scenes[si], *sh) {
					if c, ok := byID[cid]; ok {
						if desc := strings.TrimSpace(c.VisualPrompt); desc != "" {
							parts = append(parts, fmt.Sprintf("Picture %d is %s (%s)", c.SlotIndex, c.Name, desc))
						} else {
							parts = append(parts, fmt.Sprintf("Picture %d is %s", c.SlotIndex, c.Name))
						}
					}
				}
				sh.ReferenceLine = strings.Join(parts, ". ")
			}
		}
	}
}

func composeShotPrompt(p *Project, sh Shot) string {
	var parts []string
	if sh.ReferenceLine != "" {
		parts = append(parts, sh.ReferenceLine)
	}
	// Inject canonical location card visual anchor for the shot's scene so setting & lighting stay consistent.
	locByID := map[string]AssetCard{}
	for _, l := range p.Locations {
		locByID[l.ID] = l
	}
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, candidate := range sc.Shots {
				if candidate.ID == sh.ID {
					if loc, ok := locByID[sc.LocationID]; ok && strings.TrimSpace(loc.VisualPrompt) != "" {
						parts = append(parts, fmt.Sprintf("Setting (%s): %s", loc.Name, loc.VisualPrompt))
					}
				}
			}
		}
	}
	parts = append(parts, sh.VisualPrompt)
	if strings.TrimSpace(sh.EntryState) != "" {
		parts = append(parts, "Continuity entry: "+sh.EntryState)
	}
	if len(sh.ActionBeats) > 0 {
		parts = append(parts, "Action sequence: "+strings.Join(sh.ActionBeats, " -> "))
	}
	if strings.TrimSpace(sh.ExitState) != "" {
		parts = append(parts, "Continuity exit: "+sh.ExitState)
	}
	if sh.StageBlocking != nil {
		if blk := sh.StageBlocking.DescribeBlocking(); blk != "" {
			parts = append(parts, blk)
		}
	}
	if sh.Camera != "" {
		parts = append(parts, "Camera: "+sh.Camera)
	}
	if sh.DialogText != "" {
		parts = append(parts, fmt.Sprintf("Spoken dialog: %q", sh.DialogText))
	}
	return strings.Join(parts, ". ")
}

// linkContinuousFlow enriches a newly planned screenplay so consecutive shots share
// EntryState <- ExitState handoffs, chained 3D spatial blocking (actors & camera start
// where the previous shot ended), and validated 6-section MiniMax H3 Director prompts.
func linkContinuousFlow(ctx context.Context, p *Project) {
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			if sc.LightingKey == "" {
				sc.LightingKey = nonEmpty(sc.Mood, "motivated practical cinema lighting")
			}
			// When a structured M5 SetLayout + per-shot Direction cues exist, compile them first
			// so independent per-actor movement, gaze, prop ownership, and full frame clock apply.
			if sc.SetLayout != nil {
				_, _ = CompileSceneDirection(p, sc)
			}
			var prevShot *Shot
			for hi := range sc.Shots {
				sh := &sc.Shots[hi]
				if sh.TransitionIn == "" {
					if hi == 0 {
						sh.TransitionIn = "dissolve"
					} else {
						sh.TransitionIn = "continuous_latent"
					}
				}
				if sh.TransitionOut == "" {
					if hi == len(sc.Shots)-1 {
						sh.TransitionOut = "dissolve"
					} else {
						sh.TransitionOut = "continuous_latent"
					}
				}
				if prevShot != nil && strings.TrimSpace(sh.EntryState) == "" {
					sh.EntryState = nonEmpty(prevShot.ExitState, "Continue smoothly from previous shot framing: "+prevShot.VisualPrompt)
				}
				if strings.TrimSpace(sh.ExitState) == "" {
					sh.ExitState = fmt.Sprintf("Hold final pose and lighting key (%s) ready for seamless cut into next beat", sc.LightingKey)
				}
				if len(sh.ActionBeats) == 0 && strings.TrimSpace(sh.VisualPrompt) != "" {
					sh.ActionBeats = []string{sh.VisualPrompt, "Carry physical gaze and motion seamlessly toward cut boundary"}
				}
				if sh.StageBlocking == nil {
					var prevBlocking *action3d.StageScene
					if prevShot != nil && sh.Mode == "continue" {
						prevBlocking = prevShot.StageBlocking
					}
					sh.StageBlocking = buildShotStageBlocking(p, sh, prevBlocking)
				}
				req := buildDirectRequest(p, sc, sh)
				if res, err := director.TwoPassDirect(ctx, nil, req); err == nil {
					an := res.Analysis
					val := res.Validation
					sh.DirectorAnalysis = &an
					sh.DirectorPrompt = res.PromptText
					sh.DirectorValidation = &val
				}
				prevShot = sh
			}
		}
	}
}

func buildShotStageBlocking(p *Project, sh *Shot, prev *action3d.StageScene) *action3d.StageScene {
	byID := map[string]CharacterCard{}
	for _, c := range p.Characters {
		byID[c.ID] = c
	}
	names := make([]string, len(sh.CharacterIDs))
	for i, cid := range sh.CharacterIDs {
		if c, ok := byID[cid]; ok {
			names[i] = c.Name
		}
	}
	w, h := maxInt(320, p.Config.Width/2), maxInt(180, p.Config.Height/2)
	if w > 640 {
		w, h = 640, 360
	}
	fps := maxInt(12, p.Config.FPS)
	frames := maxInt(25, int(sh.TargetSeconds*float64(fps)+0.5))
	scene := action3d.BuildDefaultScene(sh.ID, sh.VisualPrompt, sh.Camera, sh.CharacterIDs, names, sh.SpeakerID, w, h, fps, frames)
	// Chain actor positions & camera start from previous continuous shot's end state to eliminate spatial jumps!
	if prev != nil {
		prevByChar := map[string]action3d.ActorTrack{}
		for _, pa := range prev.Actors {
			prevByChar[pa.CharacterID] = pa
		}
		for i := range scene.Actors {
			if pa, ok := prevByChar[scene.Actors[i].CharacterID]; ok {
				scene.Actors[i].StartPos = pa.EndPos
				scene.Actors[i].YawDeg = pa.YawDeg
			}
		}
		scene.Camera.StartPos = prev.Camera.EndPos
		scene.Camera.StartTarget = prev.Camera.EndTarget
	}
	return scene
}

func (r *Runner) bakeShotBlocking(p *Project, sh *Shot) error {
	if sh.StageBlocking == nil {
		sh.StageBlocking = buildShotStageBlocking(p, sh, nil)
	}
	outDir := filepath.Join(r.store.ProjectDir(p.ID), "blocking")
	bakedAbs, err := action3d.BakePasses(sh.StageBlocking, outDir, sh.ID)
	if err != nil {
		return err
	}
	projDir := r.store.ProjectDir(p.ID)
	toRel := func(abs string) string {
		if abs == "" {
			return ""
		}
		if rel, err := filepath.Rel(projDir, abs); err == nil {
			return filepath.ToSlash(rel)
		}
		return filepath.ToSlash(abs)
	}
	sh.BlockingPasses = &action3d.BakedPasses{
		PosePath:        toRel(bakedAbs.PosePath),
		DepthPath:       toRel(bakedAbs.DepthPath),
		ShadedPath:      toRel(bakedAbs.ShadedPath),
		EndKeyframePath: toRel(bakedAbs.EndKeyframePath),
	}
	return nil
}

func shotSpeakingCharacterIDs(sh Shot) map[string]bool {
	out := map[string]bool{}
	if len(sh.DialogueTurns) > 0 {
		for _, t := range sh.DialogueTurns {
			if strings.TrimSpace(t.Line) != "" && strings.TrimSpace(t.SpeakerID) != "" {
				out[strings.TrimSpace(t.SpeakerID)] = true
			}
		}
		return out
	}
	if strings.TrimSpace(sh.DialogText) != "" && strings.TrimSpace(sh.SpeakerID) != "" {
		out[strings.TrimSpace(sh.SpeakerID)] = true
	}
	return out
}

func buildDirectRequest(p *Project, sc *Scene, sh *Shot) director.DirectRequest {
	byID := map[string]CharacterCard{}
	for _, c := range p.Characters {
		byID[c.ID] = c
	}
	speakers := shotSpeakingCharacterIDs(*sh)
	var bindings []director.ReferenceBinding
	picSlot := 0
	subSlot := 0
	audioSlot := 0
	charToSub := map[string]int{}
	charToAudio := map[string]int{}

	for _, cid := range sceneCanonicalCharacterIDs(p, sc, *sh) {
		if c, ok := byID[cid]; ok {
			picSlot++
			subSlot++
			charToSub[cid] = subSlot
			aSlot := 0
			aPath := ""
			if speakers[cid] && strings.TrimSpace(c.VoiceAudioPath) != "" && audioSlot < 3 {
				audioSlot++
				aSlot = audioSlot
				aPath = c.VoiceAudioPath
				charToAudio[cid] = aSlot
			}
			varImg, varPrompt := ResolveCharacterVariantForShot(sc, sh, c)
			bindings = append(bindings, director.ReferenceBinding{
				Picture:        picSlot,
				Subject:        subSlot,
				Audio:          aSlot,
				Role:           director.RoleCharacter,
				Label:          c.Name,
				IdentityPrompt: varPrompt,
				ImagePath:      varImg,
				AudioPath:      aPath,
				RequiredInShot: true,
			})
		}
	}
	var stagePositions []director.StageActorPosition
	for _, ap := range sh.ActorPositions {
		sub := charToSub[ap.ActorID]
		name := ap.ActorID
		if c, ok := byID[ap.ActorID]; ok {
			name = c.Name
		}
		stagePositions = append(stagePositions, director.StageActorPosition{
			SubjectIndex:  sub,
			CharacterName: name,
			Position:      ap.Position,
			Posture:       ap.Posture,
		})
	}
	var stageBeats []director.StagePerformanceBeat
	for _, pb := range sh.PerformanceBeats {
		sub := charToSub[pb.ActorID]
		name := pb.ActorID
		if c, ok := byID[pb.ActorID]; ok {
			name = c.Name
		}
		isOff := pb.Offscreen || IsOffscreenSpeakerID(pb.ActorID)
		audioIdx := charToAudio[pb.ActorID]
		if isOff {
			audioIdx = 0
		}
		stageBeats = append(stageBeats, director.StagePerformanceBeat{
			SubjectIndex:   sub,
			AudioIndex:     audioIdx,
			CharacterName:  name,
			PhysicalAction: pb.PhysicalAction,
			Emotion:        pb.Emotion,
			Dialog:         pb.Dialog,
			VocalTone:      pb.VocalTone,
			Offscreen:      isOff,
			OffscreenLabel: pb.OffscreenSpeaker,
		})
	}
	var sceneTitle, sceneMood string
	if sc != nil {
		sceneTitle = sc.Title
		if sc.World != nil && strings.TrimSpace(sc.World.LightingPhysics) != "" {
			sceneMood = strings.TrimSpace(sc.World.LightingPhysics)
		} else {
			sceneMood = strings.ReplaceAll(nonEmpty(sc.LightingKey, sc.Mood), "_", " ")
		}
		for _, loc := range p.Locations {
			if loc.ID == sc.LocationID {
				picSlot++
				subSlot++
				bindings = append(bindings, director.ReferenceBinding{
					Picture:        picSlot,
					Subject:        subSlot,
					Role:           director.RoleEnvironment,
					Label:          loc.Name,
					IdentityPrompt: loc.VisualPrompt,
					ImagePath:      locationSheetImagePath(loc),
					RequiredInShot: true,
				})
			} else if strings.EqualFold(loc.Kind, "prop") && strings.TrimSpace(loc.ImagePath) != "" && shotReferencesProp(*sh, loc) {
				picSlot++
				subSlot++
				bindings = append(bindings, director.ReferenceBinding{
					Picture:        picSlot,
					Subject:        subSlot,
					Role:           director.RoleObject,
					Label:          loc.Name,
					IdentityPrompt: loc.VisualPrompt,
					ImagePath:      loc.ImagePath,
					RequiredInShot: true,
				})
			}
		}
	}
	if sh.BlockingPasses != nil && sh.BlockingPasses.ShadedPath != "" && p.Config.VideoEngine != EngineMiniMaxH3Ref2VA {
		picSlot++
		bindings = append(bindings, director.ReferenceBinding{
			Picture:        picSlot,
			Subject:        0,
			Role:           director.RoleStoryboard,
			Label:          "3D Action Director Blocking Guide",
			ImagePath:      sh.BlockingPasses.ShadedPath,
			RequiredInShot: true,
		})
	}
	if sh.BlockingPasses != nil && sh.BlockingPasses.EndKeyframePath != "" && p.Config.VideoEngine == EngineMiniMaxH3FL2VA {
		picSlot++
		bindings = append(bindings, director.ReferenceBinding{
			Picture:        picSlot,
			Subject:        0,
			Role:           director.RoleEndKeyframe,
			Label:          "3D Action Director End Keyframe",
			ImagePath:      sh.BlockingPasses.EndKeyframePath,
			RequiredInShot: true,
		})
	}

	var dialogue []director.DialogueLine
	if len(sh.DialogueTurns) > 0 {
		// Official H3 prompt guide: speaker IDs (S1, S2, ...) index speakers strictly in
		// playback order rather than character slot numbers.
		subToSpeakerTag := map[int]string{}
		nextSpk := 0
		for _, turn := range sh.DialogueTurns {
			line := strings.TrimSpace(turn.Line)
			if line == "" {
				continue
			}
			spkID := strings.TrimSpace(turn.SpeakerID)
			spkSub := charToSub[spkID]
			if spkSub == 0 && len(sh.CharacterIDs) > 0 {
				spkSub = charToSub[sh.CharacterIDs[0]]
			}
			spkName := "Narrator"
			if c, ok := byID[spkID]; ok {
				spkName = c.Name
			}
			tag := subToSpeakerTag[spkSub]
			if tag == "" {
				nextSpk++
				tag = fmt.Sprintf("S%d", nextSpk)
				subToSpeakerTag[spkSub] = tag
			}
			dialogue = append(dialogue, director.DialogueLine{
				SpeakerTag:    tag,
				SubjectIndex:  spkSub,
				CharacterName: spkName,
				VocalCue:      nonEmpty(strings.TrimSpace(turn.VocalDirection), nonEmpty(sh.VocalDirection, "natural dramatic delivery, clear lip sync")),
				Text:          line,
				AudioPath:     sh.AudioPath,
			})
		}
	} else if strings.TrimSpace(sh.DialogText) != "" {
		spkSub := charToSub[sh.SpeakerID]
		if spkSub == 0 && len(sh.CharacterIDs) > 0 {
			spkSub = charToSub[sh.CharacterIDs[0]]
		}
		spkName := "Narrator"
		if c, ok := byID[sh.SpeakerID]; ok {
			spkName = c.Name
		}
		tag := "S1"
		dialogue = append(dialogue, director.DialogueLine{
			SpeakerTag:    tag,
			SubjectIndex:  spkSub,
			CharacterName: spkName,
			VocalCue:      nonEmpty(sh.VocalDirection, "natural dramatic delivery, clear lip sync"),
			Text:          strings.TrimSpace(sh.DialogText),
			AudioPath:     sh.AudioPath,
		})
	}

	contMode := "new_clip"
	if sh.Mode == "continue" {
		contMode = "extend"
	}
	blockingNote := ""
	if sh.StageBlocking != nil {
		blockingNote = sh.StageBlocking.DescribeBlockingCinematic()
	}
	// M5 structured screenplay & 180-degree screen-direction lock:
	// Compile shared world positions, prop ownership, and screen-left/right constraints across the scene
	// so characters never cross the 180-degree axis or swap seats across continuous_latent cuts.
	if sc != nil {
		if compiled, err := CompileSceneDirection(p, sc); err == nil {
			for _, cs := range compiled {
				if cs != nil && cs.ShotID == sh.ID {
					if desc := cs.DescribeBlockingCinematic(); desc != "" {
						blockingNote = desc
					}
					break
				}
			}
		}
		var axisLock []string
		for _, prev := range sc.Shots {
			if prev.ID == sh.ID {
				break
			}
			if len(prev.CharacterIDs) >= 2 && sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") {
				leftName, rightName := prev.CharacterIDs[0], prev.CharacterIDs[1]
				if c, ok := byID[leftName]; ok {
					leftName = c.Name
				}
				if c, ok := byID[rightName]; ok {
					rightName = c.Name
				}
				axisLock = append(axisLock, fmt.Sprintf("Keep %s anchored on screen-left and %s anchored on screen-right consistently with %s.", leftName, rightName, prev.ID))
			}
		}
		if len(axisLock) > 0 {
			if blockingNote != "" {
				blockingNote += "\n"
			}
			blockingNote += axisLock[len(axisLock)-1]
		}
	}
	if len(sh.BackgroundCharacterIDs) > 0 {
		var bgNames []string
		for _, cid := range sh.BackgroundCharacterIDs {
			if c, ok := byID[cid]; ok {
				bgNames = append(bgNames, c.Name)
			} else if cid != "" {
				bgNames = append(bgNames, cid)
			}
		}
		if len(bgNames) > 0 {
			if blockingNote != "" {
				blockingNote += "\n"
			}
			blockingNote += fmt.Sprintf("Room continuity: %s remain(s) visibly present in the room at their established mark.", strings.Join(bgNames, ", "))
		}
	}
	if worldBlock := FormatSceneWorldBlock(sc, byID); worldBlock != "" {
		if blockingNote != "" {
			blockingNote += "\n"
		}
		blockingNote += worldBlock
	}
	if roomPos := formatRoomPositionsBlock(byID, sc, sh); roomPos != "" {
		if blockingNote != "" {
			blockingNote += "\n"
		}
		blockingNote += roomPos
	}
	if sh.TransitionIn == "continuous_latent" || sh.Mode == "continue" {
		if blockingNote != "" {
			blockingNote += "\n"
		}
		blockingNote += "UNBROKEN CONTINUOUS SINGLE-TAKE [Shot 1]: Maintain one smooth, continuous camera motion from opening frame to closing frame, keeping every seated character and room fixture anchored at its fixed mark throughout."
	}
	dur := sh.MeasuredAudioSec
	if dur <= 0 {
		dur = sh.TargetSeconds
	}
	return director.DirectRequest{
		ShotID:           sh.ID,
		SceneTitle:       sceneTitle,
		SceneMood:        sceneMood,
		BeatPrompt:       sh.VisualPrompt,
		CameraHint:       sh.Camera,
		SoundscapeHint:   sh.Soundscape,
		BlockingNote:     blockingNote,
		DurationSec:      dur,
		FlavourSkillID:   nonEmpty(p.Config.FlavourSkill, "gothic_suspense"),
		VisualStyle:      strings.TrimSpace(p.Config.VisualStyle),
		Bindings:         bindings,
		Dialogue:         dialogue,
		ActorPositions:   stagePositions,
		PerformanceBeats: stageBeats,
		Continuity:       director.ContinuityContext{Mode: contMode, PreviousShotNote: sh.EntryState, NextShotNote: sh.ExitState},
		ControllingModel: p.ControllingModel(),
	}
}

func countShots(p *Project) int {
	n := 0
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			n += len(sc.Shots)
		}
	}
	return n
}

// formatRoomPositionsBlock compiles a crisp, natural-language room floorplan and per-person
// fixed position map from sc.SetLayout and sh.Direction.ActorCues so neither the director LLM
// nor MiniMax H3 ever teleports a seated character or rearranges furniture between shots.
func formatRoomPositionsBlock(byID map[string]CharacterCard, sc *Scene, sh *Shot) string {
	if sc == nil || sc.SetLayout == nil || sh == nil {
		return ""
	}
	marks := map[string]SetMark{}
	for _, m := range sc.SetLayout.Marks {
		marks[m.ID] = m
	}
	describePos := func(x, z float64) string {
		horiz := "center"
		if x <= -1.1 {
			horiz = "far-left"
		} else if x < -0.25 {
			horiz = "center-left"
		} else if x >= 1.1 {
			horiz = "far-right"
		} else if x > 0.25 {
			horiz = "center-right"
		}
		depth := "mid-room"
		if z <= -0.9 {
			depth = "rear"
		} else if z >= 0.7 {
			depth = "foreground"
		}
		return fmt.Sprintf("%s %s (x=%.2fm, z=%.2fm)", depth, horiz, x, z)
	}
	var lines []string
	if sh.Direction != nil {
		seen := map[string]bool{}
		for _, cue := range sh.Direction.ActorCues {
			if seen[cue.CharacterID] {
				continue
			}
			seen[cue.CharacterID] = true
			name := cue.CharacterID
			if c, ok := byID[cue.CharacterID]; ok {
				name = c.Name
			}
			markName := nonEmpty(cue.FromMark, cue.ToMark)
			locStr := markName
			if mk, ok := marks[markName]; ok {
				locStr = fmt.Sprintf("%s [%s]", markName, describePos(mk.Pos.X, mk.Pos.Z))
			}
			posture := nonEmpty(cue.Posture, cue.Action)
			gaze := ""
			if cue.GazeTarget != "" {
				gaze = ", facing " + cue.GazeTarget
			}
			lines = append(lines, fmt.Sprintf("- %s: %s at %s%s", name, posture, locStr, gaze))
		}
	}
	if len(lines) == 0 {
		return ""
	}
	return "FIXED ROOM POSITIONS OF EVERY PERSON (DO NOT CHANGE WALLS OR SEATS):\n" + strings.Join(lines, "\n")
}

func selectedAttempt(sh Shot) *ShotAttempt {
	for i := range sh.Attempts {
		if sh.Attempts[i].ID == sh.SelectedAttemptID {
			return &sh.Attempts[i]
		}
	}
	if len(sh.Attempts) > 0 {
		return &sh.Attempts[len(sh.Attempts)-1]
	}
	return nil
}

func findShotAndParentTail(p *Project, shotID string) (*Shot, string) {
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			prevTail := ""
			for hi := range p.Chapters[ci].Scenes[si].Shots {
				sh := &p.Chapters[ci].Scenes[si].Shots[hi]
				if sh.ID == shotID {
					return sh, prevTail
				}
				prevTail = sh.LatentTailPath
			}
		}
	}
	return nil, ""
}

func findShotAndScene(p *Project, shotID string) (*Shot, *Scene) {
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			for hi := range sc.Shots {
				if sc.Shots[hi].ID == shotID {
					return &sc.Shots[hi], sc
				}
			}
		}
	}
	return nil, nil
}

func (r *Runner) executeShotReview(ctx context.Context, backend Backend, p *Project, sc *Scene, sh *Shot, round int, prev *ShotReview) (ShotReview, error) {
	att := selectedAttempt(*sh)
	var kfRel, lastRel string
	if att != nil && att.VideoPath != "" {
		ext := strings.ToLower(filepath.Ext(att.VideoPath))
		if ext == ".mp4" || ext == ".mov" || ext == ".webm" || ext == ".mkv" || ext == ".gif" {
			vidAbs := filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath))
			kfCandidate := fmt.Sprintf("video/%s/%s_keyframe.png", sh.ID, att.ID)
			if kfAbs, cleanKF, err := r.store.ArtifactPath(p.ID, kfCandidate); err == nil {
				if ExtractKeyframePNG(ctx, vidAbs, kfAbs) == nil {
					kfRel = cleanKF
				}
			}
			lastCandidate := fmt.Sprintf("video/%s/%s_last_frame.png", sh.ID, att.ID)
			if lastAbs, cleanLast, err := r.store.ArtifactPath(p.ID, lastCandidate); err == nil {
				if ExtractLastFramePNG(ctx, vidAbs, lastAbs) == nil {
					lastRel = cleanLast
				}
			}
		}
	}

	charByID := map[string]CharacterCard{}
	for _, c := range p.Characters {
		charByID[c.ID] = c
	}
	var shotChars []CharacterCard
	for _, cid := range sceneCanonicalCharacterIDs(p, sc, *sh) {
		if c, ok := charByID[cid]; ok {
			shotChars = append(shotChars, c)
		}
	}
	var locPtr *AssetCard
	var sceneTitle, sceneMood string
	if sc != nil {
		sceneTitle = sc.Title
		sceneMood = sc.Mood
		for i := range p.Locations {
			if p.Locations[i].ID == sc.LocationID {
				locCopy := p.Locations[i]
				locPtr = &locCopy
				break
			}
		}
	}

	rev, err := backend.ReviewShotVideo(ctx, p, ShotReviewInput{
		Shot:           *sh,
		SceneTitle:     sceneTitle,
		SceneMood:      sceneMood,
		Characters:     shotChars,
		Location:       locPtr,
		KeyframeRel:    kfRel,
		LastFrameRel:   lastRel,
		Round:          round,
		PreviousReview: prev,
	})
	if err != nil {
		return ShotReview{}, err
	}

	revCopy := rev
	sh.Review = &revCopy
	sh.QAScore = rev.OverallScore
	sh.QANotes = rev.Summary
	sh.NeedsEdit = !rev.Pass || rev.OverallScore < 0.80
	if sh.NeedsEdit && strings.TrimSpace(rev.EditInstruction) != "" {
		sh.EditInstruction = strings.TrimSpace(rev.EditInstruction)
	}
	if att != nil {
		att.QAScore = rev.OverallScore
		att.QANotes = rev.Summary
	}
	return rev, nil
}

func composeEditPrompt(p *Project, sh Shot, instruction string) string {
	var parts []string
	parts = append(parts, "CORRECTION: "+strings.TrimSpace(instruction))
	if sh.ReferenceLine != "" {
		parts = append(parts, "Keep canonical identity: "+sh.ReferenceLine)
	}
	if sh.VisualPrompt != "" {
		parts = append(parts, "Original screenplay beat: "+sh.VisualPrompt)
	}
	return strings.Join(parts, ". ")
}

func refreshReviewSummary(p *Project) {
	sum := &ReviewSummary{
		ControllingModel: p.ControllingModel(),
		UpdatedAt:        time.Now().UTC(),
	}
	var totalScore float64
	for _, ch := range p.Chapters {
		for _, sc := range ch.Scenes {
			for _, sh := range sc.Shots {
				if sh.Review == nil {
					continue
				}
				sum.TotalReviewed++
				totalScore += sh.Review.OverallScore
				if sh.Review.Round <= 1 {
					if sh.Review.Pass {
						sum.PassedFirstPass++
					} else {
						sum.FlaggedForEdit++
					}
				} else {
					sum.FlaggedForEdit++
					sum.EditedShots++
					if sh.Review.Pass {
						sum.PassedAfterEdit++
					}
				}
			}
		}
	}
	if sum.TotalReviewed > 0 {
		sum.AverageScore = round2(totalScore / float64(sum.TotalReviewed))
	}
	p.ReviewSummary = sum
}
