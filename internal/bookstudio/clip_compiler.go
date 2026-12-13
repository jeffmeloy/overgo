package bookstudio

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// ClipCompileReport summarizes how a hardware-agnostic continuous screenplay (Scene.World +
// Scene.Beats) was compiled into maximal continuous clips for the project's active VRAMPlan.
type ClipCompileReport struct {
	MaxSegmentFrames   int                 `json:"max_segment_frames"`
	MaxSegmentSec      float64             `json:"max_segment_sec"`
	OverlapFrames      int                 `json:"overlap_frames"`
	OverlapSec         float64             `json:"overlap_sec"`
	TotalBeats         int                 `json:"total_beats"`
	CompiledClips      int                 `json:"compiled_clips"`
	ContinuousJoins    int                 `json:"continuous_joins"`
	TotalDurationSec   float64             `json:"total_duration_sec"`
	SceneBreakdown     []SceneCompileStats `json:"scene_breakdown"`
}

// SceneCompileStats reports per-scene beat-to-clip packing results.
type SceneCompileStats struct {
	SceneID     string   `json:"scene_id"`
	BeatsIn     int      `json:"beats_in"`
	ClipsOut    int      `json:"clips_out"`
	DurationSec float64  `json:"duration_sec"`
	ClipIDs     []string `json:"clip_ids"`
}

// FormatSceneWorldBlock compiles Scene.World into a crisp, reusable world-building anchor block
// shared across every clip in the scene so architecture, lighting physics, period rules,
// ambient soundscape, and background character routines remain 100% consistent across seams.
func FormatSceneWorldBlock(sc *Scene, byID map[string]CharacterCard) string {
	if sc == nil || sc.World == nil {
		return ""
	}
	w := sc.World
	var lines []string
	if s := strings.TrimSpace(w.Architecture); s != "" {
		lines = append(lines, "Architecture & sightlines: "+s)
	}
	if s := strings.TrimSpace(w.LightingPhysics); s != "" {
		lines = append(lines, "Lighting physics: "+s)
	}
	if s := strings.TrimSpace(w.PeriodRules); s != "" {
		lines = append(lines, "Period guardrails: "+s)
	}
	if s := strings.TrimSpace(w.AmbientSoundscape); s != "" {
		lines = append(lines, "Persistent soundscape: "+s)
	}
	if s := strings.TrimSpace(w.AtmosphereArc); s != "" {
		lines = append(lines, "Atmosphere arc: "+s)
	}
	if len(w.SharedMotifs) > 0 {
		lines = append(lines, "Shared visual motifs: "+strings.Join(w.SharedMotifs, "; "))
	}
	if len(w.BackgroundRoutines) > 0 {
		keys := make([]string, 0, len(w.BackgroundRoutines))
		for k := range w.BackgroundRoutines {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var routines []string
		for _, cid := range keys {
			desc := strings.TrimSpace(w.BackgroundRoutines[cid])
			if desc == "" {
				continue
			}
			label := cid
			if c, ok := byID[cid]; ok && c.Name != "" {
				label = c.Name
			}
			routines = append(routines, fmt.Sprintf("%s: %s", label, desc))
		}
		if len(routines) > 0 {
			lines = append(lines, "Background character routines (keep active, never vanish): "+strings.Join(routines, "; "))
		}
	}
	if len(lines) == 0 {
		return ""
	}
	return "SHARED SCENE WORLD BIBLE (hold invariant across every clip in this scene):\n- " + strings.Join(lines, "\n- ")
}

// ExtractContinuousBeats converts an existing scene's legacy Shots into hardware-agnostic
// StoryBeats when Scene.Beats has not yet been authored explicitly, allowing any legacy
// screenplay to be re-compiled cleanly for larger/smaller GPU VRAM budgets.
func ExtractContinuousBeats(sc Scene) []StoryBeat {
	if len(sc.Beats) > 0 {
		out := make([]StoryBeat, len(sc.Beats))
		copy(out, sc.Beats)
		return out
	}
	beats := make([]StoryBeat, 0, len(sc.Shots))
	for i, sh := range sc.Shots {
		kind := "action"
		if strings.TrimSpace(sh.DialogText) != "" {
			kind = "dialogue"
		}
		dur := sh.TargetSeconds
		if dur <= 0 {
			dur = MinShotDurationSeconds
		}
		beats = append(beats, StoryBeat{
			ID:                     fmt.Sprintf("%s-beat%02d", sc.ID, i+1),
			Kind:                   kind,
			DurationSec:            dur,
			SpeakerID:              sh.SpeakerID,
			DialogText:             sh.DialogText,
			VocalDirection:         sh.VocalDirection,
			VisualBeat:             sh.VisualPrompt,
			CameraNote:             sh.Camera,
			SoundscapeCue:          sh.Soundscape,
			CharacterIDs:           append([]string(nil), sh.CharacterIDs...),
			BackgroundCharacterIDs: append([]string(nil), sh.BackgroundCharacterIDs...),
			AssetRefs:              append([]string(nil), sh.AssetRefs...),
			EntryState:             sh.EntryState,
			ExitState:              sh.ExitState,
		})
	}
	return beats
}

// CompileContinuousScenesToClips takes a fully defined sequential screenplay (Cast, Locations,
// Scene.World, and Scene.Beats) and slices every scene into maximal continuous clips sized to
// the project's available GPU memory (VRAMPlan.MaxFramesPerSegment), automatically wiring
// continuous_latent half-clip overlap chains across consecutive clips inside each scene.
func CompileContinuousScenesToClips(p *Project) ClipCompileReport {
	if p == nil {
		return ClipCompileReport{}
	}
	p.VRAMPlan = DeriveVRAMPlan(p.Config)
	maxFrames, maxSec := DeriveSegmentLimitSeconds(p.Config, p.VRAMPlan)
	fps := maxInt(1, p.Config.FPS)
	overlapFrames := p.VRAMPlan.ContinuationOverlap
	if overlapFrames <= 0 {
		overlapFrames = DeriveHalfClipOverlapFrames(maxFrames, p.Config.ContinuationOverlapRatio, maxFrames/2)
	}
	rep := ClipCompileReport{
		MaxSegmentFrames: maxFrames,
		MaxSegmentSec:    maxSec,
		OverlapFrames:    overlapFrames,
		OverlapSec:       round2(float64(overlapFrames) / float64(fps)),
	}

	byID := map[string]CharacterCard{}
	for _, c := range p.Characters {
		byID[c.ID] = c
	}

	globalShot := 0
	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			beats := ExtractContinuousBeats(*sc)
			if len(beats) == 0 {
				continue
			}
			// Persist extracted beats on the scene so future hardware re-compilations stay lossless!
			if len(sc.Beats) == 0 {
				sc.Beats = beats
			}
			rep.TotalBeats += len(beats)

			// On swapless <=56 GB hosts (e.g. Colab L4 53 GB), total rendered frames cap at 362f (15.08s),
			// so Clip 1 of each scene carries up to maxSec (15.08s) of new story while every subsequent
			// continuous_latent clip carries overlapSec (e.g. 7.29s last half) + (maxSec - overlapSec)
			// of brand-new story so no dialogue or choreography is ever compressed at the clip tail!
			firstClipBudgetSec := maxSec
			contClipBudgetSec := maxSec
			if !(p.VRAMPlan.BudgetVRAMGB >= 40 && p.VRAMPlan.HostRAMGB >= 64) && maxSec > rep.OverlapSec+3.5 {
				contClipBudgetSec = round2(maxSec - rep.OverlapSec)
			}

			// Normalize each beat's natural dramatic duration (never rushing dialogue).
			normBeats := make([]StoryBeat, len(beats))
			for i, b := range beats {
				words := len(strings.Fields(b.DialogText))
				minDur := b.DurationSec
				if words > 0 {
					speechMin := round2(float64(words)/DramaticSpeechWordsPerSecond + ActionBeatPadSeconds)
					if speechMin > minDur {
						minDur = speechMin
					}
				}
				if minDur < 1.5 {
					minDur = 2.5
				}
				if minDur > maxSec {
					minDur = maxSec
				}
				b.DurationSec = round2(minDur)
				normBeats[i] = b
			}

			// Greedily pack consecutive beats into maximal continuous clips respecting per-clip net budgets.
			var groups [][]StoryBeat
			var cur []StoryBeat
			curDur := 0.0
			for _, b := range normBeats {
				budget := firstClipBudgetSec
				if len(groups) > 0 {
					budget = contClipBudgetSec
				}
				if len(cur) > 0 && curDur+b.DurationSec > budget+0.05 {
					groups = append(groups, cur)
					cur = nil
					curDur = 0
				}
				cur = append(cur, b)
				curDur += b.DurationSec
			}
			if len(cur) > 0 {
				groups = append(groups, cur)
			}

			worldPrefix := ""
			if sc.World != nil {
				var wp []string
				if s := strings.TrimSpace(sc.World.LightingPhysics); s != "" {
					wp = append(wp, s)
				}
				if s := strings.TrimSpace(sc.World.PeriodRules); s != "" {
					wp = append(wp, s)
				}
				if len(wp) > 0 {
					worldPrefix = strings.Join(wp, " ") + " "
				}
			}

			compiled := make([]Shot, 0, len(groups))
			sceneStats := SceneCompileStats{
				SceneID: sc.ID,
				BeatsIn: len(normBeats),
			}
			for gi, grp := range groups {
				globalShot++
				shotID := fmt.Sprintf("%s-sh%02d", sc.ID, gi+1)
				totalDur := 0.0
				var dlgParts, vocalParts, visualParts, actionBeats, soundParts, camParts []string
				charSet := map[string]bool{}
				bgSet := map[string]bool{}
				refSet := map[string]bool{}
				var charIDs, bgIDs, assetRefs []string
				speakerID := ""

				for bi, b := range grp {
					totalDur += b.DurationSec

					for _, cid := range b.CharacterIDs {
						if cid != "" && !charSet[cid] {
							charSet[cid] = true
							charIDs = append(charIDs, cid)
						}
					}
					for _, cid := range b.BackgroundCharacterIDs {
						if cid != "" && !bgSet[cid] {
							bgSet[cid] = true
							bgIDs = append(bgIDs, cid)
						}
					}
					for _, ref := range b.AssetRefs {
						if ref != "" && !refSet[ref] {
							refSet[ref] = true
							assetRefs = append(assetRefs, ref)
						}
					}
					if speakerID == "" && b.SpeakerID != "" {
						speakerID = b.SpeakerID
					}
					if d := strings.TrimSpace(b.DialogText); d != "" {
						dlgParts = append(dlgParts, d)
						spkName := b.SpeakerID
						if c, ok := byID[b.SpeakerID]; ok && c.Name != "" {
							spkName = c.Name
						}
						vd := strings.TrimSpace(b.VocalDirection)
						if vd == "" {
							vd = fmt.Sprintf("%s speaks naturally", nonEmpty(spkName, "Speaker"))
						}
						vocalParts = append(vocalParts, fmt.Sprintf("%s (%s)", nonEmpty(spkName, "Speaker"), vd))
					}
					vb := strings.TrimSpace(b.VisualBeat)
					if wc := strings.TrimSpace(b.WorldCue); wc != "" {
						vb = strings.TrimSpace(vb + " " + wc)
					}
					if vb != "" {
						visualParts = append(visualParts, vb)
						actionBeats = append(actionBeats, fmt.Sprintf("Beat %d (%s): %s", bi+1, nonEmpty(b.Kind, "beat"), truncateText(vb, 140)))
					}
					if scue := strings.TrimSpace(b.SoundscapeCue); scue != "" {
						soundParts = append(soundParts, scue)
					}
					if cn := strings.TrimSpace(b.CameraNote); cn != "" {
						camParts = append(camParts, cn)
					}
				}
				// Ensure background list excludes characters already promoted to foreground.
				var cleanBG []string
				for _, cid := range bgIDs {
					if !charSet[cid] {
						cleanBG = append(cleanBG, cid)
					}
				}
				// Ensure scene ambient soundscape is always carried across every compiled clip.
				if sc.World != nil && strings.TrimSpace(sc.World.AmbientSoundscape) != "" {
					soundParts = append([]string{strings.TrimSpace(sc.World.AmbientSoundscape)}, soundParts...)
				}
				if speakerID == "" && len(charIDs) > 0 {
					speakerID = charIDs[0]
				}
				if totalDur < MinShotDurationSeconds {
					totalDur = MinShotDurationSeconds
				}
				totalDur = round2(math.Min(maxSec, totalDur))

				mode := "t2v"
				parentID := ""
				trIn := "dissolve"
				if gi > 0 {
					mode = "continue"
					parentID = compiled[gi-1].ID
					trIn = "continuous_latent"
					rep.ContinuousJoins++
				}
				trOut := "continuous_latent"
				if gi == len(groups)-1 {
					trOut = "match_cut"
				}
				cam := strings.Join(dedupeStrings(camParts), "; ")
				if cam == "" {
					cam = "The camera holds an eye-level tracking shot with small amplitude at slow speed across the room."
				}

				sh := Shot{
					ID:                     shotID,
					Index:                  globalShot,
					Mode:                   mode,
					ParentShotID:           parentID,
					TransitionIn:           trIn,
					TransitionOut:          trOut,
					VisualPrompt:           worldPrefix + strings.Join(visualParts, " Continuing smoothly in the same shot, "),
					ActionBeats:            actionBeats,
					EntryState:             grp[0].EntryState,
					ExitState:              grp[len(grp)-1].ExitState,
					Camera:                 cam,
					CharacterIDs:           charIDs,
					BackgroundCharacterIDs: cleanBG,
					AssetRefs:              assetRefs,
					SpeakerID:              speakerID,
					DialogText:             strings.Join(dlgParts, " "),
					VocalDirection:         strings.Join(vocalParts, "; "),
					Soundscape:             strings.Join(dedupeStrings(soundParts), "; "),
					TargetSeconds:          totalDur,
					Seed:                   int64(7000 + globalShot*17),
				}
				compiled = append(compiled, sh)
				sceneStats.ClipIDs = append(sceneStats.ClipIDs, shotID)
				sceneStats.DurationSec = round2(sceneStats.DurationSec + totalDur)
				rep.TotalDurationSec = round2(rep.TotalDurationSec + totalDur)
			}

			sc.Shots = compiled
			sceneStats.ClipsOut = len(compiled)
			rep.CompiledClips += len(compiled)
			rep.SceneBreakdown = append(rep.SceneBreakdown, sceneStats)
		}
	}

	assignReferenceLines(p)
	NormalizeScreenplayAssetsAndLines(p)
	return rep
}

func dedupeStrings(in []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(in))
	for _, s := range in {
		s = strings.TrimSpace(s)
		if s == "" || seen[s] {
			continue
		}
		seen[s] = true
		out = append(out, s)
	}
	return out
}
