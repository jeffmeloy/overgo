package bookstudio

import (
	"fmt"
	"strings"

	"overgo/internal/bookstudio/director"
)

// validTransitions is the strict allow-list of shot transitions implemented by the
// BookStudio compositor and H3 latent joiner. Unknown names fail loud in pre-GPU lint
// rather than silently falling back to a default cut or fade.
var validTransitions = map[string]bool{
	"continuous_latent": true,
	"match_cut":         true,
	"dissolve":          true,
	"j_cut":             true,
	"l_cut":             true,
	"cut":               true,
	"fade":              true,
	"reverse_angle":     true,
	"none":              true,
}

// validShotModes is the strict allow-list of shot generation modes.
var validShotModes = map[string]bool{
	"t2v":      true,
	"i2v":      true,
	"continue": true,
	"extend":   true,
}

// maxSubtitleSafeRunes caps burned-in broadcast subtitles to two comfortable lines (~46 chars/line).
const maxSubtitleSafeRunes = 92

// PreRenderGateReport aggregates both screenplay continuity validation and table-read checks
// into one deterministic pre-GPU gate.
type PreRenderGateReport struct {
	Pass         bool             `json:"pass"`
	ErrorCount   int              `json:"error_count"`
	WarningCount int              `json:"warning_count"`
	Continuity   ContinuityReport `json:"continuity"`
	TableRead    TableReadReport  `json:"table_read"`
}

// RunPreRenderGate validates screenplay continuity, transition/mode allow-lists, pacing bounds,
// subtitle safe-zones, and asset table-read integrity before burning any GPU time.
func RunPreRenderGate(p *Project) (PreRenderGateReport, error) {
	cont := ValidateScreenplayContinuity(p)
	tr := RunTableRead(p)
	gate := PreRenderGateReport{
		Pass:         cont.Pass && tr.Pass,
		ErrorCount:   cont.ErrorCount + tr.ErrorCount,
		WarningCount: cont.WarningCount + tr.WarningCount,
		Continuity:   cont,
		TableRead:    tr,
	}
	if !gate.Pass {
		return gate, fmt.Errorf("pre-render gate failed: %d error(s), %d warning(s)", gate.ErrorCount, gate.WarningCount)
	}
	return gate, nil
}

// ContinuityIssue describes one screenplay, cast-presence, screen-direction, or pacing
// problem detected before GPU rendering.
type ContinuityIssue struct {
	Code        string `json:"code"`     // "vanishing_character", "axis_flip", "speaker_not_in_shot", "rushed_pacing", "duration_overflow", "direction_violation"
	Severity    string `json:"severity"` // "error" or "warn"
	SceneID     string `json:"scene_id,omitempty"`
	ShotID      string `json:"shot_id,omitempty"`
	CharacterID string `json:"character_id,omitempty"`
	Detail      string `json:"detail"`
	Suggestion  string `json:"suggestion,omitempty"`
}

// SceneCastLedger summarizes every character's presence across a scene's shots.
type SceneCastLedger struct {
	SceneID     string              `json:"scene_id"`
	Title       string              `json:"title"`
	ActiveCast  []string            `json:"active_cast"`
	ShotCastMap map[string][]string `json:"shot_cast_map"`
}

// ContinuityReport aggregates screenplay cast continuity, 180-degree axis, pacing,
// and M5 direction checks for a Project.
type ContinuityReport struct {
	Pass          bool              `json:"pass"`
	ErrorCount    int               `json:"error_count"`
	WarningCount  int               `json:"warning_count"`
	TotalShots    int               `json:"total_shots"`
	TotalDuration float64           `json:"total_duration_sec"`
	AverageWPM    float64           `json:"average_wpm"`
	Ledgers       []SceneCastLedger `json:"ledgers"`
	Issues        []ContinuityIssue `json:"issues"`
}

// ValidateScreenplayContinuity audits a project's screenplay for:
//  1. Vanishing characters (a character established in a scene disappears from all remaining
//     shots without an explicit exit beat or background presence).
//  2. 180-degree screen-direction axis flips across continuous_latent cuts.
//  3. Speaker/cast mismatches (speaker missing from shot character_ids).
//  4. Rushed dialogue pacing or segment duration overflows via the single DeriveShotPacing /
//     DeriveSegmentLimitSeconds rule (measured speech first, single fallback rate).
//  5. M5 structured direction violations (unknown marks, overlapping cues, prop theft).
func ValidateScreenplayContinuity(p *Project) ContinuityReport {
	rep := ContinuityReport{Pass: true}
	if p == nil {
		return rep
	}
	charName := map[string]string{}
	for _, c := range p.Characters {
		charName[c.ID] = nonEmpty(c.Name, c.ID)
	}
	fps := maxInt(1, p.Config.FPS)
	totalWords := 0

	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			ledger := SceneCastLedger{
				SceneID:     sc.ID,
				Title:       sc.Title,
				ShotCastMap: map[string][]string{},
			}
			// Track which characters are physically on set in this scene.
			onSet := map[string]bool{}
			exited := map[string]bool{}
			firstSeenShot := map[string]int{}
			lastAccountedShot := map[string]int{}

			if sc.SetLayout != nil {
				for _, cp := range sc.SetLayout.InitialCast {
					if !strings.EqualFold(cp.Posture, "offscreen") {
						onSet[cp.CharacterID] = true
						firstSeenShot[cp.CharacterID] = 0
					}
				}
				// Run M5 structured direction validation too.
				_, dirIssues := CompileSceneDirection(p, sc)
				for _, di := range dirIssues {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:        "direction_" + di.Code,
						Severity:    "error",
						SceneID:     sc.ID,
						ShotID:      di.ShotID,
						CharacterID: di.CharacterID,
						Detail:      di.Message,
					})
				}
			}

			consecContinue := 0
			for hi, sh := range sc.Shots {
				rep.TotalShots++
				dur := sh.MeasuredAudioSec
				if dur <= 0 {
					dur = sh.TargetSeconds
				}
				if dur <= 0 {
					dur = 4.5
				}
				rep.TotalDuration += dur

				// Collect every character accounted for in this shot (foreground, background, or actor cues).
				present := map[string]bool{}
				var presentList []string
				addPresent := func(cid string) {
					cid = strings.TrimSpace(cid)
					if cid == "" || present[cid] {
						return
					}
					present[cid] = true
					presentList = append(presentList, cid)
					if !onSet[cid] && !exited[cid] {
						onSet[cid] = true
						firstSeenShot[cid] = hi
					}
					lastAccountedShot[cid] = hi
				}
				for _, cid := range sh.CharacterIDs {
					addPresent(cid)
				}
				for _, cid := range sh.BackgroundCharacterIDs {
					addPresent(cid)
				}
				for _, cid := range sh.ExitingCharacterIDs {
					cid = strings.TrimSpace(cid)
					if cid != "" {
						delete(onSet, cid)
						exited[cid] = true
						lastAccountedShot[cid] = hi
					}
				}
				if sh.Direction != nil {
					for _, cue := range sh.Direction.ActorCues {
						if strings.EqualFold(cue.Action, "exit") || strings.EqualFold(cue.Posture, "offscreen") {
							delete(onSet, cue.CharacterID)
							exited[cue.CharacterID] = true
							lastAccountedShot[cue.CharacterID] = hi
						} else {
							addPresent(cue.CharacterID)
						}
					}
				}
				// If a character present in the previous shot is dropped here and the previous shot's
				// visual_prompt / exit_state describes someone departing, treat them as exited rather
				// than vanishing so departed/deceased characters are never ghosted back into the room.
				if hi > 0 && shotTextIndicatesDeparture(sc.Shots[hi-1]) {
					for cid := range onSet {
						if !present[cid] {
							delete(onSet, cid)
							exited[cid] = true
						}
					}
				}
				ledger.ShotCastMap[sh.ID] = presentList

				// 1a. Loud validation of transition_in and mode (no silent fallback to fade/cut on typos).
				if tr := strings.TrimSpace(sh.TransitionIn); tr != "" && !validTransitions[tr] {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "invalid_transition",
						Severity:   "error",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s uses unknown transition_in %q.", sh.ID, tr),
						Suggestion: "Use one of: continuous_latent, match_cut, dissolve, j_cut, l_cut, cut, fade, reverse_angle, none.",
					})
				}
				if md := strings.TrimSpace(sh.Mode); md != "" && !validShotModes[md] {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "invalid_mode",
						Severity:   "error",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s uses unknown render mode %q.", sh.ID, md),
						Suggestion: "Use one of: t2v, i2v, continue, extend.",
					})
				}

				// 1b. Subtitle safe-zone line-length lint when burn-in subtitles are enabled.
				if p.Config.BurnSubtitles {
					dlg := strings.TrimSpace(sh.DialogText)
					if len([]rune(dlg)) > maxSubtitleSafeRunes {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:       "subtitle_overflow",
							Severity:   "warn",
							SceneID:    sc.ID,
							ShotID:     sh.ID,
							Detail:     fmt.Sprintf("Shot %s subtitle text is %d chars (> %d safe two-line broadcast limit).", sh.ID, len([]rune(dlg)), maxSubtitleSafeRunes),
							Suggestion: "Split dialogue across two beats or tighten phrasing so burned subtitles stay within two safe lines.",
						})
					}
				}

				// 1c. MiniMax H3 prompt hygiene: flag negative wording (H3 has no negative prompt),
				// diffusion filler buzzwords, and clips below H3's trained 124-frame (5.17s) floor.
				for _, neg := range director.LintH3NegativeWording(sh.VisualPrompt) {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "h3_negative_wording",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s visual prompt contains negative phrasing %q (MiniMax H3 has no negative prompt and may render the named object).", sh.ID, neg),
						Suggestion: "Describe what IS present in the frame positively instead of what is absent.",
					})
				}
				if _, fillers := director.StripDiffusionFiller(sh.VisualPrompt); len(fillers) > 0 {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "h3_diffusion_filler",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s visual prompt includes diffusion filler (%s).", sh.ID, strings.Join(fillers, ", ")),
						Suggestion: "Replace generic quality buzzwords with concrete lighting, lens, and action cues.",
					})
				}
				if fx := director.LintH3CleanFrameFX(sh.VisualPrompt + "\n" + sh.Soundscape); len(fx) > 0 {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "cfg1_clean_frame_fx",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s includes CFG=1 poison FX terms (%s) that trigger vignettes, grain, or crackle in Turbo H3.", sh.ID, strings.Join(fx, ", ")),
						Suggestion: "Use clean positive lighting/ambience wording (e.g., steady warm firelight, low fire whisper).",
					})
				}
				for _, stIssue := range director.LintH3PromptStructure(sh.VisualPrompt) {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "h3_prompt_structure",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s visual prompt structural issue: %s.", sh.ID, stIssue),
						Suggestion: "Keep spatial placement unambiguous, place <d> lines inline with action, and eliminate garbled or repeated wording.",
					})
				}
				if strings.TrimSpace(sh.DirectorPrompt) != "" {
					for _, stIssue := range director.LintH3PromptStructure(sh.DirectorPrompt) {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:       "h3_prompt_structure",
							Severity:   "warn",
							SceneID:    sc.ID,
							ShotID:     sh.ID,
							Detail:     fmt.Sprintf("Shot %s director prompt structural issue: %s.", sh.ID, stIssue),
							Suggestion: "Re-direct or repair the H3 prompt so every <Subject N> and <d> line is cleanly anchored before rendering.",
						})
					}
				}
				if hi > 0 && sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") {
					consecContinue++
					maxSafeHops := 3
					if p.Config.ContinuationOverlapRatio >= 0.25 {
						maxSafeHops = 2
					}
					if consecContinue > maxSafeHops {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:       "continue_chain_too_deep",
							Severity:   "warn",
							SceneID:    sc.ID,
							ShotID:     sh.ID,
							Detail:     fmt.Sprintf("Shot %s is consecutive continue hop #%d in scene %s (> %d chained continue clips compounds drift).", sh.ID, consecContinue, sc.ID, maxSafeHops),
							Suggestion: "Pack beats into fewer 11-15s clips or start a new scene with transition_in=dissolve at a natural time-skip.",
						})
					}
					if p.Config.ContinuationOverlapRatio >= 0.25 {
						prev := sc.Shots[hi-1]
						for _, exitCID := range prev.ExitingCharacterIDs {
							exitCID = strings.TrimSpace(exitCID)
							if exitCID != "" && !present[exitCID] {
								rep.Issues = append(rep.Issues, ContinuityIssue{
									Code:        "departed_actor_in_continue",
									Severity:    "warn",
									SceneID:     sc.ID,
									ShotID:      sh.ID,
									CharacterID: exitCID,
									Detail:      fmt.Sprintf("Shot %s continues via continuous_latent right after %s exited in %s with multi-second overlap, risking morphing the departed actor.", sh.ID, nonEmpty(charName[exitCID], exitCID), prev.ID),
									Suggestion:  "Use the 5-frame closed-lip tail anchor (continuation_overlap_ratio=0) or start a fresh t2v scene after a character exits.",
								})
							}
						}
					}
				} else {
					consecContinue = 0
				}
				if p.Config.VideoEngine != EngineOvergoWan && dur < 4.5 {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "h3_below_min_frames",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s duration %.2fs (%d frames) is below MiniMax H3's comfortable motion floor (~5s / %d frames).", sh.ID, dur, int(dur*float64(fps)+0.5), director.H3MinTrainedFrames),
						Suggestion: "Extend the beat to at least 5.0-5.5s or merge with an adjacent beat for natural H3 motion.",
					})
				}

				// 1. Speaker must appear in shot's foreground CharacterIDs (unless explicitly narrator/empty).
				// Validate every turn in DialogueTurns when populated; otherwise validate legacy SpeakerID.
				checkSpeaker := func(spk, text string) {
					spk = strings.TrimSpace(spk)
					if spk == "" || strings.TrimSpace(text) == "" || IsOffscreenSpeakerID(spk) {
						return
					}
					inFG := false
					for _, cid := range sh.CharacterIDs {
						if cid == spk {
							inFG = true
							break
						}
					}
					if !inFG {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:        "speaker_not_in_shot",
							Severity:    "error",
							SceneID:     sc.ID,
							ShotID:      sh.ID,
							CharacterID: spk,
							Detail:      fmt.Sprintf("Shot %s assigns dialogue to %s, who is not in character_ids %v.", sh.ID, nonEmpty(charName[spk], spk), sh.CharacterIDs),
							Suggestion:  fmt.Sprintf("Add %s to character_ids or reassign speaker_id to the on-screen speaker.", spk),
						})
					}
				}
				if strings.TrimSpace(sh.VisualPrompt) != "" && !DialogueEndsCleanly(sh.VisualPrompt) {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "truncated_visual_prompt",
						Severity:   "error",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s visual_prompt appears truncated mid-sentence: %q.", sh.ID, truncateText(sh.VisualPrompt, 90)),
						Suggestion: "Rewrite visual_prompt as 1-2 concise complete sentences ending with a period.",
					})
				}
				if len(sh.DialogueTurns) > 0 {
					for _, turn := range sh.DialogueTurns {
						checkSpeaker(turn.SpeakerID, turn.Line)
						if !DialogueEndsCleanly(turn.Line) {
							rep.Issues = append(rep.Issues, ContinuityIssue{
								Code:        "truncated_dialogue",
								Severity:    "error",
								SceneID:     sc.ID,
								ShotID:      sh.ID,
								CharacterID: turn.SpeakerID,
								Detail:      fmt.Sprintf("Shot %s dialogue turn appears truncated mid-sentence: %q.", sh.ID, truncateText(turn.Line, 90)),
								Suggestion:  "Rewrite the turn as a complete sentence ending in terminal punctuation (., ?, !).",
							})
						}
						if tag := HasProseNarrationTag(turn.Line); tag != "" {
							rep.Issues = append(rep.Issues, ContinuityIssue{
								Code:        "prose_narration_in_dialogue",
								Severity:    "error",
								SceneID:     sc.ID,
								ShotID:      sh.ID,
								CharacterID: turn.SpeakerID,
								Detail:      fmt.Sprintf("Shot %s dialogue turn includes book narration tag %q: %q.", sh.ID, tag, truncateText(turn.Line, 90)),
								Suggestion:  "Remove prose speech attributions (like 'she cried' or 'he said') so only spoken words remain in line.",
							})
						}
					}
				} else {
					checkSpeaker(sh.SpeakerID, sh.DialogText)
					if strings.TrimSpace(sh.DialogText) != "" && !DialogueEndsCleanly(sh.DialogText) {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:        "truncated_dialogue",
							Severity:    "error",
							SceneID:     sc.ID,
							ShotID:      sh.ID,
							CharacterID: sh.SpeakerID,
							Detail:      fmt.Sprintf("Shot %s dialog_text appears truncated mid-sentence: %q.", sh.ID, truncateText(sh.DialogText, 90)),
							Suggestion:  "Complete or split the dialogue so every shot ends cleanly on terminal punctuation.",
						})
					}
					if tag := HasProseNarrationTag(sh.DialogText); tag != "" {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:        "prose_narration_in_dialogue",
							Severity:    "error",
							SceneID:     sc.ID,
							ShotID:      sh.ID,
							CharacterID: sh.SpeakerID,
							Detail:      fmt.Sprintf("Shot %s dialog_text includes book narration tag %q.", sh.ID, tag),
							Suggestion:  "Remove prose speech attributions so only spoken dialogue remains.",
						})
					}
				}

				// 2. 180-degree screen-direction axis flip check across continuous_latent cuts.
				if hi > 0 && sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") {
					prev := sc.Shots[hi-1]
					if len(prev.CharacterIDs) >= 2 && len(sh.CharacterIDs) >= 2 &&
						prev.CharacterIDs[0] == sh.CharacterIDs[1] && prev.CharacterIDs[1] == sh.CharacterIDs[0] {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:     "axis_flip",
							Severity: "error",
							SceneID:  sc.ID,
							ShotID:   sh.ID,
							Detail: fmt.Sprintf("Continuous cut %s -> %s flips character order %v -> %v, crossing the 180-degree line.",
								prev.ID, sh.ID, prev.CharacterIDs[:2], sh.CharacterIDs[:2]),
							Suggestion: fmt.Sprintf("Keep character_ids in [%s, %s] order or mark transition_in as reverse_angle/match_cut.", prev.CharacterIDs[0], prev.CharacterIDs[1]),
						})
					}
				}

				// 3. Spoken dialogue pacing & breathing room check (single unified DeriveShotPacing rule).
				pacing := DeriveShotPacing(sh, p.Config, p.VRAMPlan)
				totalWords += pacing.WordCount
				hardPacingOverflow := pacing.WordCount > 34 || (pacing.EffectiveSec > 0 && float64(pacing.WordCount)/pacing.EffectiveSec > 2.65)
				if pacing.IsRushed || hardPacingOverflow {
					sev := "warn"
					if hardPacingOverflow {
						sev = "error"
					}
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "rushed_pacing",
						Severity:   sev,
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s has %d words in %.2fs (%.0f WPM); keep <= 32 words (<= 2.4 wps) for natural dramatic delivery on 11-15s clips.", sh.ID, pacing.WordCount, pacing.EffectiveSec, pacing.EffectiveWPM),
						Suggestion: fmt.Sprintf("Tighten or split dialogue to <= 32 spoken words (recommended >= %.2fs).", pacing.MinComfortableSec),
					})
				}

				// 4. Segment length overflow check against single derived H3 grid limit.
				if pacing.ExceedsRenderLimit {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:       "duration_overflow",
						Severity:   "warn",
						SceneID:    sc.ID,
						ShotID:     sh.ID,
						Detail:     fmt.Sprintf("Shot %s needs %.2fs (min %.2fs) which exceeds derived H3 segment limit %.2fs (%d frames @ %dfps).", sh.ID, pacing.EffectiveSec, pacing.MinComfortableSec, pacing.MaxSegmentSec, pacing.MaxSegmentFrames, fps),
						Suggestion: "Split into two continuous_latent beats rather than compressing dialogue.",
					})
				}
			}

			// 5. Vanishing-character check: if a character was established early in a multi-shot scene
			// (without exiting) and completely disappears for the last 2+ shots of the same room, flag it!
			if len(sc.Shots) >= 3 {
				lastIdx := len(sc.Shots) - 1
				for cid := range onSet {
					ledger.ActiveCast = append(ledger.ActiveCast, cid)
					if exited[cid] {
						continue
					}
					lastSeen, ok := lastAccountedShot[cid]
					if !ok {
						lastSeen = -1
					}
					if lastIdx-lastSeen >= 2 {
						name := nonEmpty(charName[cid], cid)
						firstMissing := sc.Shots[lastSeen+1].ID
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:        "vanishing_character",
							Severity:    "warn",
							SceneID:     sc.ID,
							ShotID:      firstMissing,
							CharacterID: cid,
							Detail:      fmt.Sprintf("%s is established in scene %s but disappears from %s through %s (%d consecutive shots) without an exit beat.", name, sc.ID, firstMissing, sc.Shots[lastIdx].ID, lastIdx-lastSeen),
							Suggestion:  fmt.Sprintf("Keep %s in background_character_ids / reacting actor_cues so they remain present in the room, or script an explicit exit cue.", name),
						})
					}
				}
			}
			rep.Ledgers = append(rep.Ledgers, ledger)
		}
	}

	// 6. C2 story-agnostic schema-driven continuity lints (exterior leak on closed interior,
	// held prop resting conflict, unsafe speaking continue overlap, canonical slot drift).
	rep.Issues = append(rep.Issues, LintSchemaContinuityRules(p)...)

	if rep.TotalDuration > 0 {
		rep.AverageWPM = round2((float64(totalWords) / rep.TotalDuration) * 60.0)
	}
	rep.TotalDuration = round2(rep.TotalDuration)
	for _, iss := range rep.Issues {
		if iss.Severity == "error" {
			rep.ErrorCount++
			rep.Pass = false
		} else {
			rep.WarningCount++
		}
	}
	return rep
}

// shotTextIndicatesDeparture checks whether a shot's visual_prompt, exit_state, or action_beats
// explicitly depict a character leaving the room/house so continuity validators do not mistakenly
// resurrect departed or deceased characters as background ghosts in later shots.
func shotTextIndicatesDeparture(sh Shot) bool {
	if len(sh.ExitingCharacterIDs) > 0 {
		return true
	}
	parts := []string{sh.VisualPrompt, sh.ExitState}
	parts = append(parts, sh.ActionBeats...)
	low := strings.ToLower(strings.Join(parts, " "))
	cues := []string{
		"leaving through", "leaves the", "leaves through", "exits the", "exits through",
		"walk down the", "walks down the", "walks out", "walked out", "departs",
		"goes upstairs", "go upstairs", "goes downstairs", "hurries downstairs",
		"runs from the room", "ran from the room", "breaks free and runs",
		"leaves for work", "departs for work", "steps outside", "shutting the door behind",
	}
	for _, c := range cues {
		if strings.Contains(low, c) {
			return true
		}
	}
	return false
}
