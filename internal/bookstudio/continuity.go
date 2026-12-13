package bookstudio

import (
	"fmt"
	"math"
	"strings"
)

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
//  4. Rushed dialogue pacing (>175 WPM or <0.30s/word + 1.0s breathing room) or L4 segment
//     duration overflows (shot duration exceeds MaxFramesPerSegment).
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
	maxSegFrames := p.VRAMPlan.MaxFramesPerSegment
	if maxSegFrames <= 0 {
		maxSegFrames = DeriveVRAMPlan(p.Config).MaxFramesPerSegment
	}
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
				ledger.ShotCastMap[sh.ID] = presentList

				// 1. Speaker must appear in shot's foreground CharacterIDs (unless explicitly narrator/empty).
				if spk := strings.TrimSpace(sh.SpeakerID); spk != "" && strings.TrimSpace(sh.DialogText) != "" {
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

				// 3. Spoken dialogue pacing & breathing room check.
				words := len(strings.Fields(sh.DialogText))
				totalWords += words
				if words > 0 {
					wpm := (float64(words) / dur) * 60.0
					minComfortable := math.Max(3.5, float64(words)*0.30+1.0)
					if wpm > 175 || dur+0.15 < minComfortable {
						rep.Issues = append(rep.Issues, ContinuityIssue{
							Code:     "rushed_pacing",
							Severity: "warn",
							SceneID:  sc.ID,
							ShotID:   sh.ID,
							Detail:   fmt.Sprintf("Shot %s has %d words in %.2fs (%.0f WPM); recommended >= %.2fs for natural dramatic delivery.", sh.ID, words, dur, wpm, minComfortable),
							Suggestion: fmt.Sprintf("Extend target_seconds to %.2fs or split the line across two beats.", round2(minComfortable)),
						})
					}
				}

				// 4. Segment length overflow check against VRAM plan.
				needFrames := int(math.Ceil(dur * float64(fps)))
				if sh.Mode == "continue" && (sh.TransitionIn == "" || sh.TransitionIn == "continuous_latent") {
					needFrames += 5
				}
				if maxSegFrames > 0 && needFrames > maxSegFrames {
					rep.Issues = append(rep.Issues, ContinuityIssue{
						Code:     "duration_overflow",
						Severity: "warn",
						SceneID:  sc.ID,
						ShotID:   sh.ID,
						Detail:   fmt.Sprintf("Shot %s needs %d frames (%.2fs @ %dfps) which exceeds VRAM plan max_frames_per_segment (%d).", sh.ID, needFrames, dur, fps, maxSegFrames),
						Suggestion: "Split into two continuous_latent beats or increase MaxFramesPerSegment for this GPU tier.",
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
