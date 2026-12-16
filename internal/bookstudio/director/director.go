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

// TwoPassDirect runs the complete Two-Pass Directing + Contract Validation pipeline:
//
//	Pass 1 (Analyst):  Inspects screenplay beat, cast/environment bindings, 3D blocking notes,
//	                   and nonlinear continuity context -> structured SceneAnalysis JSON.
//	Pass 2 (Composer): Synthesizes the 6-section MiniMax H3 prompt (<Subject N>, <Picture N>,
//	                   <d>[SN, vocal_cue] verbatim dialogue</d>) guided by FlavourSkill.
//	Pass 3 (Validate): Deterministically checks contracts; auto-repairs any binding or
//	                   dialogue-authority drift before GPU rendering.
func TwoPassDirect(ctx context.Context, chat ChatFunc, req DirectRequest) (DirectResult, error) {
	if err := ctx.Err(); err != nil {
		return DirectResult{}, err
	}
	skill := FindFlavourSkill(req.FlavourSkillID)

	// --- Pass 1: Scene Analyst ---
	analysis := defaultSceneAnalysis(req)
	passes := 0
	if chat != nil {
		analystSys := `You are Pass 1 (Scene Analyst) of a MiniMax H3 Cinema Director following the official MiniMax H3 Prompt Guide.
Analyze the screenplay beat, character/room reference bindings, shared scene world bible, 3D spatial blocking, and continuity.
Apply disciplined H3 filmmaking rules:
1. POSITIVE-ONLY DESCRIPTIONS (cfg=1): BasicGuider has no negative branch. NEVER write negative ban lists ("no ...", "do not ...", "without ..."). State only what IS visibly present (e.g. "dim dark-plaster Victorian ceiling in warm shadow", "three distinct individuals clearly separated across the room").
2. ACTING & EVENT-ANCHORED CHOREOGRAPHY: Express emotion through visible physical micro-actions first (eyes shift -> breath/posture -> lip articulation -> voice). Tie actions and dialogue to visible physical events in chronological order — NEVER use time ranges like "[0.0s-1.5s]".
3. OFFICIAL H3 CAMERA VOCABULARY: Choose from H3's trained motion types (Push In, Pull Out, Pan Left/Right, Truck Left/Right, Tilt Up/Down, Pedestal Up/Down, Arc Shot, Tracking Shot, Static Shot, POV, Roll Clockwise/Counterclockwise, Shake Slightly/Strongly) plus optional "with small amplitude"/"with large amplitude" and "at slow speed"/"at fast speed" written naturally inside action sentences.
4. AUDIO SEPARATION: Spoken lines stay in verbatim <d>[English] ...</d> tags inside the shot; diegetic room tone/foley/weather goes in soundscape_cue (1-4 sentences); audience-only score goes in music_cue (1-3 sentences, or "N/A").
Return ONLY valid JSON:
{"participating_subjects":[1],"blocking_summary":"...","camera_plan":"...","lighting_continuity":"...","action_beats":["Opening posture & gaze...","Physical trigger & reaction...","Closing state & hold..."],"facial_performance":"...","soundscape_cue":"...","music_cue":"..."}`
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
		composerSys := fmt.Sprintf(`You are Pass 2 (MiniMax H3 Prompt Composer) operating under Flavour Skill "%s" and the official ComfyUI MiniMax H3 Prompt Guide.
%s
Output EXACTLY the six canonical sections in order (no markdown fences, no extra preamble):
subject_definitions:
summary:
retention_analysis:
detailed_description:
overall_soundscape:
non_diegetic_music:

STRICT OFFICIAL H3 R2V CONTRACTS (per bookstudio_skill.md):
- POSITIVE-ONLY & CLEAN-FRAME (cfg=1): BasicGuider has no negative branch. NEVER write ban lists ("no ...", "do not ..."). NEVER include unsolicited film/analog FX terms (35mm, 16mm, anamorphic, film grain, vignette, crackle, crackling, flicker, flickering, vintage, analog, lens flare, overlay) — use clean modern positive lighting and sound wording ("steady warm hearth firelight", "low fire whisper").
- SUBJECT & AUDIO DEFINITIONS: Each <Subject N> cites its exact <Picture M>. Give each <Audio K> its own line: "<Audio 1> is the voice-timbre reference for <Subject 1> (S1), containing a spoken English vocal layer." Speaker IDs (S1), (S2) index speakers strictly in playback order, NOT character numbers.
- SUMMARY: Open with square-bracketed task-type prefix ([reference generation + audio reference] or [video continuation + reference generation + audio reference]).
- RETENTION ANALYSIS: Use one line per label: "<Subject N> (appears in [Shot 1]): fully_preserved - ..." (partially_preserved for location plates) and "<Audio K>: reference - its vocal timbre guides the dialogue delivery of <Subject N> without copying the original signal." Write NO dialogue, NO lyrics, and NO (S1)/(S2) IDs in retention_analysis.
- DETAILED DESCRIPTION: Open with 1-2 sentences setting visual style & lighting BEFORE "[Shot 1]". Establish every actor's concrete position in the room first, then weave observable physical actions, facial emotions, and verbatim <d>[English] ...</d> dialogue in strict playback order. NEVER include literary narrator commentary (such as "makes a fatal mistake" or internal thoughts). Immediately after EVERY </d>, state that the speaker closes their lips so they never speak extra words between turns!
  Example: <Subject 1> (S1) leans forward with a sheepish expression and says in the voice timbre referenced from <Audio 1>, <d>[English] Hark at the wind.</d> <Subject 1> closes his lips and watches the board. <Subject 3> (S2) slides a black chess piece forward with a dry half-smile and replies in the voice timbre referenced from <Audio 2>, <d>[English] I'm listening. Check.</d> <Subject 3> closes his lips and meets his father's gaze.
- AUDIO SEPARATION: overall_soundscape = 1-3 sentences of diegetic ambience/foley/weather only; non_diegetic_music = N/A on dialogue shots (or 1-2 sentences of score only on silent beats).`, skill.Label, skill.Directives)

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
		CameraPlan:            nonEmpty(req.CameraHint, "medium tracking shot, natural cinema framing"),
		LightingContinuity:    nonEmpty(req.SceneMood, "consistent motivated practical lighting matching location card"),
		ActionBeats:           []string{strings.TrimSpace(req.BeatPrompt)},
		FacialPerformance:     "natural micro-expressions, attentive gaze, clear lip articulation on every spoken word",
		SoundscapeCue:         nonEmpty(strings.TrimSpace(req.SoundscapeHint), fmt.Sprintf("Diegetic ambience for %s with clear foreground voice and subtle movement foley", nonEmpty(req.SceneTitle, "scene"))),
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
			audioNote := ""
			if rb.Audio > 0 {
				audioNote = fmt.Sprintf(", voice_ref=<Audio %d>", rb.Audio)
			}
			fmt.Fprintf(&b, "- <Subject %d> is %s from <Picture %d> (role=%s, required=%v%s): %s\n",
				rb.Subject, rb.Label, rb.Picture, rb.Role, rb.RequiredInShot, audioNote, rb.IdentityPrompt)
		} else {
			fmt.Fprintf(&b, "- <Picture %d> (role=%s, required=%v): %s\n", rb.Picture, rb.Role, rb.RequiredInShot, rb.Label)
		}
	}
	if len(req.ActorPositions) > 0 {
		b.WriteString("\nACTOR POSITIONS IN ROOM (LOCK SPATIALLY):\n")
		for _, ap := range req.ActorPositions {
			fmt.Fprintf(&b, "- <Subject %d> (%s): %s (%s)\n", ap.SubjectIndex, ap.CharacterName, ap.Position, ap.Posture)
		}
	}
	if len(req.PerformanceBeats) > 0 {
		b.WriteString("\nCHRONOLOGICAL PERFORMANCE BEATS (OBSERVABLE ACTION + EMOTION + DIALOG):\n")
		for i, pb := range req.PerformanceBeats {
			audioNote := ""
			if pb.AudioIndex > 0 {
				audioNote = fmt.Sprintf(" [voice <Audio %d>]", pb.AudioIndex)
			}
			fmt.Fprintf(&b, "%d. <Subject %d> (%s)%s | action: %s | emotion: %s | dialog: %q (%s)\n",
				i+1, pb.SubjectIndex, pb.CharacterName, audioNote, pb.PhysicalAction, pb.Emotion, pb.Dialog, pb.VocalTone)
		}
	}
	if len(req.Dialogue) > 0 {
		b.WriteString("\nAUTHORITATIVE VERBATIM DIALOGUE (PUT (SN) AND VOICE DELIVERY OUTSIDE <d>; PUT ONLY [English] + VERBATIM WORDS INSIDE <d>):\n")
		for _, dl := range req.Dialogue {
			fmt.Fprintf(&b, "- <Subject %d> (%s), %s, says: <d>[English] %s</d>\n",
				dl.SubjectIndex, dl.SpeakerTag, nonEmpty(dl.VocalCue, "speaking with natural dramatic delivery"), SanitizeH3Dialogue(dl.Text))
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
