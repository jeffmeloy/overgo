package director

import (
	"fmt"
	"regexp"
	"strings"
)

var canonicalSections = []string{
	"subject_definitions",
	"summary",
	"retention_analysis",
	"detailed_description",
	"overall_soundscape",
	"non_diegetic_music",
}

var (
	dialogueTagRe         = regexp.MustCompile(`(?is)<d>\s*(?:\[([^\]]+)\]\s*)?(.*?)\s*</d>`)
	speakerTagRe          = regexp.MustCompile(`(?i)\bS([1-9]\d*)\b`)
	parenSpeakerRe        = regexp.MustCompile(`(?i)\(\s*(S[1-9]\d*(?:\s*,\s*S[1-9]\d*)*)\s*\)`)
	subjectTagRe          = regexp.MustCompile(`(?i)<Subject\s+(\d+)>`)
	shotHeaderRe          = regexp.MustCompile(`(?i)\[Shot\s+1\]`)
	repeatedPunctRe       = regexp.MustCompile(`[?!]{2,}`)
	ellipsisRe            = regexp.MustCompile(`(?:\.{2,}|…)`)
	trailingAfterCloseDRe = regexp.MustCompile(`(?i)</d>\s*[.!?]`)
)

// SanitizeH3Dialogue cleans spoken dialogue per the official MiniMax H3 Prompt Guide:
// removes ellipses (which hurt intelligibility), collapses repeated terminal marks ("?!?" -> "?"),
// and ensures a single terminal punctuation mark (. ? !) before </d>.
func SanitizeH3Dialogue(text string) string {
	s := strings.TrimSpace(text)
	if s == "" {
		return ""
	}
	s = ellipsisRe.ReplaceAllString(s, ", ")
	s = repeatedPunctRe.ReplaceAllStringFunc(s, func(tok string) string {
		if strings.Contains(tok, "?") {
			return "?"
		}
		return "!"
	})
	s = strings.Join(strings.Fields(s), " ")
	s = strings.TrimRight(s, " ,;:")
	if s == "" {
		return ""
	}
	last := s[len(s)-1]
	if last != '.' && last != '?' && last != '!' {
		s += "."
	}
	return s
}

// FormatCanonicalDialogueLine formats one spoken line using the official MiniMax H3 guide syntax:
// speaker ID (SN) + voice/action outside <d>, and only [English] + verbatim words inside <d>.
func FormatCanonicalDialogueLine(dl DialogueLine) string {
	speaker := fmt.Sprintf("<Subject %d>", dl.SubjectIndex)
	if dl.SubjectIndex <= 0 {
		speaker = nonEmpty(dl.CharacterName, "The speaker")
	}
	spTag := strings.TrimSpace(dl.SpeakerTag)
	if spTag == "" {
		spTag = "S1"
	}
	cue := strings.TrimSpace(dl.VocalCue)
	if cue == "" {
		cue = "speaking with natural dramatic delivery and clear lip articulation"
	}
	return fmt.Sprintf("%s (%s), %s, says: <d>[English] %s</d>", speaker, spTag, cue, SanitizeH3Dialogue(dl.Text))
}

// ParseSections splits a formatted 6-section H3 prompt into its structured sections.
func ParseSections(text string) PromptSections {
	return PromptSections{
		SubjectDefinitions:  extractSection(text, "subject_definitions"),
		Summary:             extractSection(text, "summary"),
		RetentionAnalysis:   extractSection(text, "retention_analysis"),
		DetailedDescription: extractSection(text, "detailed_description"),
		OverallSoundscape:   extractSection(text, "overall_soundscape"),
		NonDiegeticMusic:    extractSection(text, "non_diegetic_music"),
	}
}

func extractSection(text, section string) string {
	re := regexp.MustCompile(`(?im)^` + regexp.QuoteMeta(section) + `:\s*`)
	loc := re.FindStringIndex(text)
	if loc == nil {
		return ""
	}
	rest := text[loc[1]:]
	nextRe := regexp.MustCompile(`(?im)^(?:` + strings.Join(canonicalSections, "|") + `):\s*`)
	if next := nextRe.FindStringIndex(rest); next != nil {
		return strings.TrimSpace(rest[:next[0]])
	}
	return strings.TrimSpace(rest)
}

// ValidatePrompt runs deterministic structural, reference-binding, speaker-resolution,
// and verbatim dialogue-authority checks on a composed MiniMax H3 prompt.
func ValidatePrompt(prompt string, bindings []ReferenceBinding, dialogue []DialogueLine) ValidationReport {
	rep := ValidationReport{Status: ValidationPass}
	sec := ParseSections(prompt)

	// 1. Structural check: all 6 canonical sections must be present and non-empty.
	checkNonEmpty := func(name, val string, hard bool) {
		if strings.TrimSpace(val) == "" {
			if hard {
				rep.Errors = append(rep.Errors, fmt.Sprintf("missing required H3 section %q", name))
			} else {
				rep.Warnings = append(rep.Warnings, fmt.Sprintf("empty optional H3 section %q", name))
			}
		}
	}
	checkNonEmpty("subject_definitions", sec.SubjectDefinitions, true)
	checkNonEmpty("summary", sec.Summary, true)
	checkNonEmpty("retention_analysis", sec.RetentionAnalysis, true)
	checkNonEmpty("detailed_description", sec.DetailedDescription, true)
	checkNonEmpty("overall_soundscape", sec.OverallSoundscape, false)
	checkNonEmpty("non_diegetic_music", sec.NonDiegeticMusic, false)

	// 2. Reference-binding checks: every required <Subject M> must cite its exact <Picture N>.
	definedSubjects := map[int]bool{}
	for _, b := range bindings {
		picTag := fmt.Sprintf("<Picture %d>", b.Picture)
		if b.Role == RoleCharacter && b.Subject <= 0 {
			rep.Errors = append(rep.Errors, fmt.Sprintf("unresolved character reference: %s has no assigned <Subject N>", picTag))
			continue
		}
		if b.Subject > 0 {
			subTag := fmt.Sprintf("<Subject %d>", b.Subject)
			defRe := regexp.MustCompile(fmt.Sprintf(`(?im)^\s*<Subject\s+%d>\s+is\s+([^\n]*)`, b.Subject))
			m := defRe.FindStringSubmatch(sec.SubjectDefinitions)
			boundOK := m != nil && strings.Contains(m[0], picTag)
			if boundOK {
				definedSubjects[b.Subject] = true
			}
			if (b.RequiredInShot || m != nil) && !boundOK {
				rep.Errors = append(rep.Errors, fmt.Sprintf("reference binding missing: %s must cite %s in subject_definitions", subTag, picTag))
			}
			if b.RequiredInShot && !strings.Contains(sec.DetailedDescription, subTag) {
				if b.Role == RoleEnvironment {
					rep.Warnings = append(rep.Warnings, fmt.Sprintf("environment %s (%s) is defined but not cited in detailed_description", subTag, picTag))
				} else {
					rep.Errors = append(rep.Errors, fmt.Sprintf("participating %s (%s) missing from detailed_description", subTag, b.Label))
				}
			}
		} else if b.RequiredInShot && (b.Role == RoleStoryboard || b.Role == RoleEndKeyframe || b.Role == RoleTargetPerspective) {
			if !strings.Contains(sec.DetailedDescription, picTag) && !strings.Contains(sec.RetentionAnalysis, picTag) {
				rep.Warnings = append(rep.Warnings, fmt.Sprintf("%s reference %s not cited in detailed_description or retention_analysis", b.Role, picTag))
			}
		}
	}

	// 3. Dialogue authority, speaker resolution & retention-section hygiene checks:
	// Official H3 guide: retention_analysis must contain NO dialogue (<d>) and NO (Sx) speaker IDs.
	if strings.Contains(strings.ToLower(sec.RetentionAnalysis), "<d>") || parenSpeakerRe.MatchString(sec.RetentionAnalysis) {
		rep.Warnings = append(rep.Warnings, "retention_analysis must record reference retention only (no dialogue or (Sx) speaker IDs)")
	}
	if !shotHeaderRe.MatchString(sec.DetailedDescription) {
		rep.Warnings = append(rep.Warnings, "detailed_description should open with [Shot 1] per official MiniMax H3 prompt guide")
	}

	// Every authoritative script line must appear inside a <d>[English] ...</d> tag verbatim
	// with speaker ID (SN) outside the tag (also accepting legacy <d>[SN, ...] ...</d> for compatibility).
	foundTags := dialogueTagRe.FindAllStringSubmatchIndex(sec.DetailedDescription, -1)
	if len(dialogue) > 0 && len(foundTags) == 0 {
		rep.Errors = append(rep.Errors, fmt.Sprintf("dialogue authority violation: %d authoritative spoken line(s) missing <d>[English] ...</d> tags in detailed_description", len(dialogue)))
	}
	for _, dl := range dialogue {
		wantNorm := normalizeCompare(dl.Text)
		if wantNorm == "" {
			continue
		}
		matchedLine := false
		matchedSpeaker := false
		for _, idx := range foundTags {
			header := ""
			if idx[2] >= 0 && idx[3] >= 0 {
				header = sec.DetailedDescription[idx[2]:idx[3]]
			}
			spoken := normalizeCompare(sec.DetailedDescription[idx[4]:idx[5]])
			if strings.Contains(spoken, wantNorm) || spoken == wantNorm {
				matchedLine = true
				// Check canonical (SN) in the 200-char window immediately preceding <d>, OR legacy [SN, ...] header.
				winStart := idx[0] - 220
				if winStart < 0 {
					winStart = 0
				}
				prefix := sec.DetailedDescription[winStart:idx[0]]
				if dl.SpeakerTag != "" {
					if strings.Contains(strings.ToUpper(prefix), "("+strings.ToUpper(dl.SpeakerTag)+")") {
						matchedSpeaker = true
					} else if sp := speakerTagRe.FindString(header); strings.EqualFold(sp, dl.SpeakerTag) {
						matchedSpeaker = true
					}
				} else {
					matchedSpeaker = true
				}
				break
			}
		}
		if !matchedLine {
			rep.Errors = append(rep.Errors, fmt.Sprintf("dialogue drift: authoritative line %q (%s) not preserved verbatim inside <d>...</d>", dl.Text, dl.SpeakerTag))
		} else if !matchedSpeaker && dl.SpeakerTag != "" {
			rep.Warnings = append(rep.Warnings, fmt.Sprintf("speaker tag mismatch on line %q: expected (%s) outside <d>[English] ...</d>", dl.Text, dl.SpeakerTag))
		}
		if dl.SubjectIndex > 0 && !definedSubjects[dl.SubjectIndex] {
			rep.Errors = append(rep.Errors, fmt.Sprintf("speaker resolution error: %s maps to undefined <Subject %d>", dl.SpeakerTag, dl.SubjectIndex))
		}
	}

	// 4. Reject dangling undefined <Subject N> tags invented by the LLM.
	if len(bindings) > 0 {
		for _, m := range subjectTagRe.FindAllStringSubmatch(sec.DetailedDescription, -1) {
			var idx int
			fmt.Sscanf(m[1], "%d", &idx)
			known := false
			for _, b := range bindings {
				if b.Subject == idx {
					known = true
					break
				}
			}
			if !known {
				rep.Errors = append(rep.Errors, fmt.Sprintf("hallucinated subject: <Subject %d> used in detailed_description without any reference binding", idx))
			}
		}
	}

	switch {
	case len(rep.Errors) > 0:
		rep.Status = ValidationFail
	case len(rep.Warnings) > 0:
		rep.Status = ValidationWarning
	default:
		rep.Status = ValidationPass
	}
	return rep
}

// RepairPrompt deterministically repairs missing sections, broken <Subject N> <-> <Picture N>
// definitions, unreferenced participating cast/environment anchors, and missing verbatim
// <d>[SN, cue] ...</d> dialogue blocks without losing the LLM's creative prose.
func RepairPrompt(prompt string, req DirectRequest, analysis SceneAnalysis) (PromptSections, ValidationReport) {
	sec := ParseSections(prompt)

	// Rebuild canonical subject_definitions so every bound Subject cites its exact Picture N.
	var defLines []string
	var retParts []string
	for _, b := range req.Bindings {
		if b.Subject > 0 {
			desc := strings.TrimSpace(b.IdentityPrompt)
			if desc != "" {
				defLines = append(defLines, fmt.Sprintf("<Subject %d> is %s from <Picture %d> (%s).", b.Subject, b.Label, b.Picture, desc))
			} else {
				defLines = append(defLines, fmt.Sprintf("<Subject %d> is %s from <Picture %d>.", b.Subject, b.Label, b.Picture))
			}
			marker := "fully_preserved"
			if b.Role == RoleEnvironment {
				marker = "partially_preserved"
			}
			retParts = append(retParts, fmt.Sprintf("<Picture %d>: %s - preserve <Subject %d> (%s) identity and visual fidelity", b.Picture, marker, b.Subject, b.Label))
		} else if b.RequiredInShot && (b.Role == RoleStoryboard || b.Role == RoleEndKeyframe || b.Role == RoleTargetPerspective) {
			retParts = append(retParts, fmt.Sprintf("<Picture %d>: partially_preserved - follow %s composition", b.Picture, b.Role))
		}
	}
	if len(defLines) > 0 {
		sec.SubjectDefinitions = strings.Join(defLines, "\n")
	} else if sec.SubjectDefinitions == "" {
		sec.SubjectDefinitions = "No external picture references bound."
	}

	if strings.TrimSpace(sec.Summary) == "" {
		cam := strings.TrimSpace(analysis.CameraPlan)
		if cam == "" {
			cam = strings.TrimSpace(req.CameraHint)
		}
		if cam == "" {
			cam = "cinematic shot"
		}
		sec.Summary = fmt.Sprintf("[%s] %s", cam, strings.TrimSpace(req.BeatPrompt))
	}

	if strings.TrimSpace(sec.RetentionAnalysis) == "" || len(retParts) > 0 {
		baseRet := strings.Join(retParts, ". ")
		if strings.TrimSpace(analysis.LightingContinuity) != "" {
			if baseRet != "" {
				baseRet += ". "
			}
			baseRet += "Lighting continuity: " + strings.TrimSpace(analysis.LightingContinuity)
		}
		if strings.TrimSpace(sec.RetentionAnalysis) == "" {
			sec.RetentionAnalysis = baseRet
		} else {
			// Ensure every required picture tag is cited with an official R2V retention marker.
			for _, b := range req.Bindings {
				picTag := fmt.Sprintf("<Picture %d>", b.Picture)
				if b.RequiredInShot && !strings.Contains(sec.RetentionAnalysis, picTag) {
					marker := "fully_preserved"
					if b.Role == RoleEnvironment || b.Role == RoleStoryboard || b.Role == RoleEndKeyframe || b.Role == RoleTargetPerspective {
						marker = "partially_preserved"
					}
					sec.RetentionAnalysis = strings.TrimSpace(sec.RetentionAnalysis) + " " + fmt.Sprintf("%s: %s (%s).", picTag, marker, b.Role)
				}
			}
		}
	}

	// Ensure detailed_description exists, strips hallucinated subjects, cites all required subjects,
	// and preserves every authoritative spoken line inside <d>[SN, cue] ...</d>.
	if strings.TrimSpace(sec.DetailedDescription) == "" {
		sec.DetailedDescription = composeFallbackDescription(req, analysis)
	}
	// Strip unknown <Subject K> tokens if any were hallucinated.
	validSubjects := map[int]bool{}
	for _, b := range req.Bindings {
		if b.Subject > 0 {
			validSubjects[b.Subject] = true
		}
	}
	if len(validSubjects) > 0 {
		sec.DetailedDescription = subjectTagRe.ReplaceAllStringFunc(sec.DetailedDescription, func(tok string) string {
			var idx int
			fmt.Sscanf(tok, "<Subject %d>", &idx)
			if validSubjects[idx] {
				return tok
			}
			return "the figure"
		})
	}
	// Ensure participating required subjects & spatial blocking guides are referenced.
	var missingLead []string
	for _, b := range req.Bindings {
		if !b.RequiredInShot {
			continue
		}
		if b.Subject > 0 {
			subTag := fmt.Sprintf("<Subject %d>", b.Subject)
			if !strings.Contains(sec.DetailedDescription, subTag) {
				if b.Role == RoleEnvironment {
					missingLead = append(missingLead, fmt.Sprintf("Set inside %s.", subTag))
				} else {
					missingLead = append(missingLead, fmt.Sprintf("%s is clearly visible in frame.", subTag))
				}
			}
		} else if b.Role == RoleStoryboard || b.Role == RoleEndKeyframe || b.Role == RoleTargetPerspective {
			picTag := fmt.Sprintf("<Picture %d>", b.Picture)
			if !strings.Contains(sec.DetailedDescription, picTag) && !strings.Contains(sec.RetentionAnalysis, picTag) {
				sec.RetentionAnalysis = strings.TrimSpace(sec.RetentionAnalysis) + fmt.Sprintf(" Match %s framing from %s.", b.Role, picTag)
			}
		}
	}
	if len(missingLead) > 0 {
		sec.DetailedDescription = strings.Join(missingLead, " ") + " " + strings.TrimSpace(sec.DetailedDescription)
	}
	if !shotHeaderRe.MatchString(sec.DetailedDescription) {
		sec.DetailedDescription = "[Shot 1] " + strings.TrimSpace(sec.DetailedDescription)
	}
	// Official H3 guide: strip any stray punctuation immediately after </d> (e.g. "</d>.").
	sec.DetailedDescription = trailingAfterCloseDRe.ReplaceAllString(sec.DetailedDescription, "</d>")
	// Keep retention_analysis free of dialogue tags or (Sx) speaker IDs.
	sec.RetentionAnalysis = parenSpeakerRe.ReplaceAllString(sec.RetentionAnalysis, "")
	sec.RetentionAnalysis = dialogueTagRe.ReplaceAllString(sec.RetentionAnalysis, "")

	// Enforce verbatim dialogue authority for every authoritative script line in official H3 format.
	existingTags := dialogueTagRe.FindAllStringSubmatch(sec.DetailedDescription, -1)
	for _, dl := range req.Dialogue {
		wantNorm := normalizeCompare(dl.Text)
		if wantNorm == "" {
			continue
		}
		present := false
		for _, m := range existingTags {
			if strings.Contains(normalizeCompare(m[2]), wantNorm) {
				present = true
				break
			}
		}
		if !present {
			sec.DetailedDescription = strings.TrimSpace(sec.DetailedDescription) + " " + FormatCanonicalDialogueLine(dl)
		}
	}

	if strings.TrimSpace(sec.OverallSoundscape) == "" {
		sec.OverallSoundscape = nonEmpty(analysis.SoundscapeCue, "Natural diegetic room ambience matching the setting, subtle movement foley, clear foreground speech.")
	}
	if strings.TrimSpace(sec.NonDiegeticMusic) == "" {
		sec.NonDiegeticMusic = nonEmpty(analysis.MusicCue, "Restrained atmospheric underscore supporting the scene mood without masking dialogue.")
	}

	finalRep := ValidatePrompt(sec.Render(), req.Bindings, req.Dialogue)
	finalRep.AutoRepaired = true
	return sec, finalRep
}

func composeFallbackDescription(req DirectRequest, analysis SceneAnalysis) string {
	var parts []string
	for _, b := range req.Bindings {
		if b.Role == RoleEnvironment && b.Subject > 0 {
			parts = append(parts, fmt.Sprintf("Inside <Subject %d>,", b.Subject))
			break
		}
	}
	var castTags []string
	for _, b := range req.Bindings {
		if b.Role == RoleCharacter && b.Subject > 0 && b.RequiredInShot {
			castTags = append(castTags, fmt.Sprintf("<Subject %d>", b.Subject))
		}
	}
	if len(castTags) > 0 {
		parts = append(parts, strings.Join(castTags, " and ")+" perform the scene beat:")
	}
	parts = append(parts, strings.TrimSpace(req.BeatPrompt)+".")
	if strings.TrimSpace(analysis.BlockingSummary) != "" {
		parts = append(parts, "Blocking: "+strings.TrimSpace(analysis.BlockingSummary)+".")
	}
	if strings.TrimSpace(req.BlockingNote) != "" {
		parts = append(parts, strings.TrimSpace(req.BlockingNote)+".")
	}
	if strings.TrimSpace(analysis.CameraPlan) != "" {
		parts = append(parts, "Camera: "+strings.TrimSpace(analysis.CameraPlan)+".")
	} else if strings.TrimSpace(req.CameraHint) != "" {
		parts = append(parts, "Camera: "+strings.TrimSpace(req.CameraHint)+".")
	}
	if strings.TrimSpace(analysis.FacialPerformance) != "" {
		parts = append(parts, "Performance: "+strings.TrimSpace(analysis.FacialPerformance)+".")
	}
	return strings.Join(parts, " ")
}

func normalizeCompare(s string) string {
	s = strings.ToLower(s)
	var b strings.Builder
	prevSpace := true
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			b.WriteRune(r)
			prevSpace = false
		} else if !prevSpace {
			b.WriteByte(' ')
			prevSpace = true
		}
	}
	return strings.TrimSpace(b.String())
}

func nonEmpty(s, fallback string) string {
	if strings.TrimSpace(s) == "" {
		return fallback
	}
	return strings.TrimSpace(s)
}
