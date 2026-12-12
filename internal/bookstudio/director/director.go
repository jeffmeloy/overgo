package director

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// ChatFunc invokes the controlling model (e.g. Qwen4-35B-A3B Q8_0) with a system & user prompt
// and returns raw assistant text. Keeping it as a function lets the director work identically
// over Overgo HTTP, direct local runners, or zero-GPU deterministic tests.
type ChatFunc func(ctx context.Context, systemPrompt, userPrompt string) (string, error)

// RecommendShotDuration computes a natural MiniMax H3 clip duration (snapped to the
// 17*k + 5 frame grid at 24 fps) from spoken dialogue word count (~0.32s/word + 1.35s reaction)
// so actors never speak a short line and freeze silently for several robotic seconds.
func RecommendShotDuration(dialogText string, baseSec float64) float64 {
	words := len(strings.Fields(strings.TrimSpace(dialogText)))
	target := baseSec
	if words > 0 {
		paced := float64(words)*0.32 + 1.35
		if paced < 3.75 {
			paced = 3.75
		}
		if paced > 7.30 {
			paced = 7.30
		}
		target = paced
	} else if target <= 0 {
		target = 4.46
	}
	frames := int(target*24.0 + 0.5)
	if frames < 90 {
		frames = 90 // 3.75s (17*5 + 5)
	}
	frames = frames + (5-(frames%17)+17)%17
	return float64(frames) / 24.0
}

// TwoPassDirect runs the complete Two-Pass Directing + Contract Validation pipeline:
//
//   Pass 1 (Analyst):  Inspects screenplay beat, cast/environment bindings, 3D blocking notes,
//                      and nonlinear continuity context -> structured SceneAnalysis JSON.
//   Pass 2 (Composer): Synthesizes the 6-section MiniMax H3 prompt (<Subject N>, <Picture N>,
//                      <d>[SN, vocal_cue] verbatim dialogue</d>) guided by FlavourSkill.
//   Pass 3 (Validate): Deterministically checks contracts; auto-repairs any binding or
//                      dialogue-authority drift before GPU rendering.
func TwoPassDirect(ctx context.Context, chat ChatFunc, req DirectRequest) (DirectResult, error) {
	if err := ctx.Err(); err != nil {
		return DirectResult{}, err
	}
	skill := FindFlavourSkill(req.FlavourSkillID)

	// --- Pass 1: Scene Analyst ---
	analysis := defaultSceneAnalysis(req)
	passes := 0
	if chat != nil {
		analystSys := `You are Pass 1 (Scene Analyst) of a MiniMax H3 Cinema Director.
Analyze the screenplay beat, character/room reference bindings, 3D spatial blocking, and cut continuity.
Apply disciplined filmmaking rules:
1. ACTING & CAUSE: Express emotion through visible physical micro-actions first (eyes shift -> breath/posture -> lip articulation -> voice), never generic labels like "sad" or "angry".
2. DIALOGUE RHYTHM: Fill every second before and after speech with motivated physical action or reaction so no actor stands frozen waiting for the clip to end.
3. ROOM GEOMETRY: Anchor actors cleanly inside the bound room views (<Picture N>), keeping furniture heights, hearth/window placement, and eyelines consistent across cuts.
4. AUDIO SEPARATION: Foreground speech belongs in <d> tags; diegetic foley/weather/room tone belongs ONLY in soundscape_cue; audience-only score belongs ONLY in music_cue.
Return ONLY valid JSON:
{"participating_subjects":[1],"blocking_summary":"...","camera_plan":"...","lighting_continuity":"...","action_beats":["[0.0s-1.5s] ...","[1.5s-3.5s] ...","[3.5s-end] ..."],"facial_performance":"...","soundscape_cue":"...","music_cue":"..."}`
		analystUser := buildAnalystPrompt(req, skill)
		if raw, err := chat(ctx, analystSys, analystUser); err == nil {
			passes++
			var parsed SceneAnalysis
			if json.Unmarshal([]byte(extractJSON(raw)), &parsed) == nil {
				if parsed.BlockingSummary != "" {
					analysis.BlockingSummary = parsed.BlockingSummary
				}
				if parsed.CameraPlan != "" {
					analysis.CameraPlan = parsed.CameraPlan
				}
				if parsed.LightingContinuity != "" {
					analysis.LightingContinuity = parsed.LightingContinuity
				}
				if len(parsed.ActionBeats) > 0 {
					analysis.ActionBeats = parsed.ActionBeats
				}
				if parsed.FacialPerformance != "" {
					analysis.FacialPerformance = parsed.FacialPerformance
				}
				if parsed.SoundscapeCue != "" {
					analysis.SoundscapeCue = parsed.SoundscapeCue
				}
				if parsed.MusicCue != "" {
					analysis.MusicCue = parsed.MusicCue
				}
				if len(parsed.ParticipatingSubjects) > 0 {
					analysis.ParticipatingSubjects = parsed.ParticipatingSubjects
				}
			}
		}
	}
	// Dialogue remains strictly authoritative from the screenplay/user.
	analysis.AuthoritativeDialogue = append([]DialogueLine(nil), req.Dialogue...)

	// --- Pass 2: H3 Prompt Composer ---
	var rawPrompt string
	if chat != nil {
		composerSys := fmt.Sprintf(`You are Pass 2 (MiniMax H3 Prompt Composer) operating under Flavour Skill "%s".
%s
Output EXACTLY the six canonical sections in order (no markdown fences, no extra preamble):
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

STRICT CONTRACTS:
- Every bound <Subject N> MUST be defined in subject_definitions citing its exact <Picture M>.
- Never invent extra <Subject K> indices beyond the provided bindings.
- Write detailed_description as a vivid 250-400 word second-by-second cinema choreography (35mm lens, motivated lighting, continuous motion from opening frame to closing frame, eyes/hands/breathing reactions) so no actor ever freezes silently.
- Every authoritative dialogue line MUST appear verbatim inside detailed_description as <d>[SN, vocal_cue] exact text</d> for accurate joint audio-video lip-sync.
- Keep diegetic room ambience & foley strictly in overall_soundscape, and audience-only score strictly in non_diegetic_music (or N/A if silent).`, skill.Label, skill.Directives)

		composerUser := buildComposerPrompt(req, analysis)
		if reply, err := chat(ctx, composerSys, composerUser); err == nil && strings.TrimSpace(reply) != "" {
			passes++
			rawPrompt = strings.TrimSpace(reply)
		}
	}

	// --- Pass 3: Deterministic Contract Validation & Repair ---
	if rawPrompt == "" {
		repaired, rep := RepairPrompt("", req, analysis)
		rep.AutoRepaired = false // deterministic direct composition
		return DirectResult{
			Analysis:   analysis,
			Sections:   repaired,
			PromptText: repaired.Render(),
			Validation: rep,
			PassCount:  passes,
		}, nil
	}

	val := ValidatePrompt(rawPrompt, req.Bindings, req.Dialogue)
	if val.Status == ValidationPass {
		sec := ParseSections(rawPrompt)
		return DirectResult{
			Analysis:   analysis,
			Sections:   sec,
			PromptText: sec.Render(),
			Validation: val,
			PassCount:  passes,
		}, nil
	}

	repaired, finalVal := RepairPrompt(rawPrompt, req, analysis)
	return DirectResult{
		Analysis:   analysis,
		Sections:   repaired,
		PromptText: repaired.Render(),
		Validation: finalVal,
		PassCount:  passes,
	}, nil
}

func defaultSceneAnalysis(req DirectRequest) SceneAnalysis {
	var subjects []int
	for _, b := range req.Bindings {
		if b.Subject > 0 && b.RequiredInShot {
			subjects = append(subjects, b.Subject)
		}
	}
	return SceneAnalysis{
		ParticipatingSubjects: subjects,
		BlockingSummary:       nonEmpty(req.BlockingNote, "Characters hold clear eye-line and spatial separation inside the scene location"),
		CameraPlan:            nonEmpty(req.CameraHint, "35mm medium tracking shot, natural cinema framing"),
		LightingContinuity:    nonEmpty(req.SceneMood, "consistent motivated practical lighting matching location card"),
		ActionBeats:           []string{strings.TrimSpace(req.BeatPrompt)},
		FacialPerformance:     "natural micro-expressions, attentive gaze, clear lip articulation on every spoken word",
		SoundscapeCue:         fmt.Sprintf("Diegetic ambience for %s with clear foreground voice and subtle movement foley", nonEmpty(req.SceneTitle, "scene")),
		MusicCue:              fmt.Sprintf("Subtle atmospheric underscore matching mood: %s", nonEmpty(req.SceneMood, "cinematic")),
		AuthoritativeDialogue: append([]DialogueLine(nil), req.Dialogue...),
	}
}

func buildAnalystPrompt(req DirectRequest, skill FlavourSkill) string {
	var b strings.Builder
	fmt.Fprintf(&b, "SHOT: %s | Scene: %s | Mood: %s | Duration: %.1fs | Flavour: %s\n",
		req.ShotID, req.SceneTitle, req.SceneMood, req.DurationSec, skill.Label)
	fmt.Fprintf(&b, "SCREENPLAY BEAT: %s\nCAMERA HINT: %s\n", req.BeatPrompt, req.CameraHint)
	if req.BlockingNote != "" {
		fmt.Fprintf(&b, "3D ACTION DIRECTOR BLOCKING: %s\n", req.BlockingNote)
	}
	if req.Continuity.Mode != "" {
		fmt.Fprintf(&b, "CONTINUITY MODE: %s (prev=%q, next=%q)\n", req.Continuity.Mode, req.Continuity.PreviousShotNote, req.Continuity.NextShotNote)
	}
	b.WriteString("\nREFERENCE BINDINGS:\n")
	for _, rb := range req.Bindings {
		if rb.Subject > 0 {
			fmt.Fprintf(&b, "- <Picture %d> -> <Subject %d> [%s] %s: %s\n", rb.Picture, rb.Subject, rb.Role, rb.Label, rb.IdentityPrompt)
		} else {
			fmt.Fprintf(&b, "- <Picture %d> [%s] %s\n", rb.Picture, rb.Role, rb.Label)
		}
	}
	if len(req.Dialogue) > 0 {
		b.WriteString("\nAUTHORITATIVE DIALOGUE:\n")
		for _, dl := range req.Dialogue {
			fmt.Fprintf(&b, "- [%s / <Subject %d> %s] (%s): %q\n", dl.SpeakerTag, dl.SubjectIndex, dl.CharacterName, dl.VocalCue, dl.Text)
		}
	}
	return b.String()
}

func buildComposerPrompt(req DirectRequest, analysis SceneAnalysis) string {
	anJSON, _ := json.MarshalIndent(analysis, "", "  ")
	var b strings.Builder
	fmt.Fprintf(&b, "FROZEN PASS-1 SCENE ANALYSIS:\n%s\n\n", string(anJSON))
	b.WriteString("REQUIRED REFERENCE BINDINGS:\n")
	for _, rb := range req.Bindings {
		if rb.Subject > 0 {
			fmt.Fprintf(&b, "- <Subject %d> is %s from <Picture %d> (role=%s, required=%v): %s\n",
				rb.Subject, rb.Label, rb.Picture, rb.Role, rb.RequiredInShot, rb.IdentityPrompt)
		} else {
			fmt.Fprintf(&b, "- <Picture %d> (role=%s, required=%v): %s\n", rb.Picture, rb.Role, rb.RequiredInShot, rb.Label)
		}
	}
	if len(req.Dialogue) > 0 {
		b.WriteString("\nAUTHORITATIVE VERBATIM DIALOGUE (MUST BE PRESERVED WORD-FOR-WORD IN <d> TAGS):\n")
		for _, dl := range req.Dialogue {
			fmt.Fprintf(&b, "- <d>[%s, %s] %s</d> spoken by <Subject %d> (%s)\n",
				dl.SpeakerTag, nonEmpty(dl.VocalCue, "natural dramatic delivery"), dl.Text, dl.SubjectIndex, dl.CharacterName)
		}
	}
	return b.String()
}

func extractJSON(s string) string {
	start := strings.Index(s, "{")
	end := strings.LastIndex(s, "}")
	if start >= 0 && end > start {
		return s[start : end+1]
	}
	return s
}
