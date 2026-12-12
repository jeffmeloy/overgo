package bookstudio

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Runner executes stage-batched book-to-video pipelines with pause/resume,
// single-shot regeneration, and live SSE event broadcasting.
type Runner struct {
	store   *Store
	dry     Backend
	live    Backend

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

// IsRunning reports whether a pipeline goroutine is active for projectID.
func (r *Runner) IsRunning(projectID string) bool {
	r.mu.Lock()
	_, ok := r.active[projectID]
	r.mu.Unlock()
	return ok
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
	fullPrompt := composeShotPrompt(p, *shotPtr)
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
		ID:               attemptID,
		Kind:             kind,
		Engine:           p.Config.VideoEngine,
		Prompt:           decorated,
		Seed:             shotPtr.Seed,
		LoRAs:            validLoRAs,
		Segments:         res.Segments,
		VideoPath:        res.VideoRelPath,
		PreviewPath:      res.PreviewRelPath,
		LatentTailPath:   res.LatentTailPath,
		ContinuationMode: res.ContinuationMode,
		QAScore:          res.QAScore,
		QANotes:          res.QANotes,
		CreatedAt:        time.Now().UTC(),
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
		ss.Completed = 1
		ss.Note = fmt.Sprintf("%d characters, %d locations, %d shots planned", len(p.Characters), len(p.Locations), countShots(p))

	case StageAssets:
		total := len(p.Characters)*2 + len(p.Locations)
		ss.Total = total
		ss.ModelSwaps = 0
		done := 0
		// Batch 1: generate ALL character & location images under one ImageModel residency.
		if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.ImageModel); err != nil {
			return err
		} else if swapped {
			ss.ModelSwaps++
			r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to Image model: %s", p.Config.ImageModel))
		}
		for i := range p.Characters {
			if err := ctx.Err(); err != nil {
				return err
			}
			c := &p.Characters[i]
			if c.FaceImagePath == "" {
				rel, err := backend.GenerateImage(ctx, p, c.VisualPrompt+", close-up face portrait", fmt.Sprintf("assets/%s_face.png", c.ID))
				if err != nil {
					return err
				}
				c.FaceImagePath = rel
			}
			done++
			if c.BodyImagePath == "" {
				rel, err := backend.GenerateImage(ctx, p, c.VisualPrompt+", full-body turnaround view", fmt.Sprintf("assets/%s_body.png", c.ID))
				if err != nil {
					return err
				}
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
			if loc.ImagePath == "" {
				rel, err := backend.GenerateImage(ctx, p, loc.VisualPrompt, fmt.Sprintf("assets/%s.png", loc.ID))
				if err != nil {
					return err
				}
				loc.ImagePath = rel
			}
			done++
			ss.Completed = done
			p.StageStatus[st] = ss
			_ = r.store.Save(p)
		}
		// Batch 2: swap ONCE to VLM and verify all character cards in one pass.
		if len(p.Characters) > 0 && strings.TrimSpace(p.Config.VLMModel) != "" {
			if swapped, err := backend.EnsureStageModel(ctx, p, p.Config.VLMModel); err != nil {
				return err
			} else if swapped {
				ss.ModelSwaps++
				r.emit(p, st, "", "info", fmt.Sprintf("Swapped Overgo to VLM QA: %s", p.Config.VLMModel))
			}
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
				r.emit(p, st, "", "info", fmt.Sprintf("Asset card verified: %s (Picture %d, consistency %.2f)", c.Name, c.SlotIndex, score))
			}
			_ = r.store.Save(p)
		}
		ss.Note = fmt.Sprintf("Batched %d images then VLM QA (%d model swaps)", done, ss.ModelSwaps)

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
					fullPrompt := composeShotPrompt(p, *sh)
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
						ID:               attemptID,
						Kind:             "render",
						Engine:           p.Config.VideoEngine,
						Prompt:           decorated,
						Seed:             sh.Seed,
						LoRAs:            validLoRAs,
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
					sh.LatentTailPath = res.LatentTailPath
					sh.ContinuationMode = res.ContinuationMode
					sh.QAScore = res.QAScore
					sh.QANotes = res.QANotes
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
					item := ShotTimelineItem{
						ShotID:      sh.ID,
						VideoAbs:    filepath.Join(r.store.ProjectDir(p.ID), filepath.FromSlash(att.VideoPath)),
						DialogText:  sh.DialogText,
						DurationSec: dur,
					}
					if sh.AudioPath != "" {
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
				for _, cid := range sh.CharacterIDs {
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
	if sh.Camera != "" {
		parts = append(parts, "Camera: "+sh.Camera)
	}
	if sh.DialogText != "" {
		parts = append(parts, fmt.Sprintf("Spoken dialog: %q", sh.DialogText))
	}
	return strings.Join(parts, ". ")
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
	for _, cid := range sh.CharacterIDs {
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
