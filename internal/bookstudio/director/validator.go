package director

import (
	"fmt"
	"strconv"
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

type dialogueTagMatch struct {
	Start  int
	End    int
	Header string
	Body   string
}

type subjectTagMatch struct {
	Start int
	End   int
	Index int
}

// SanitizeH3Dialogue cleans spoken dialogue per the official MiniMax H3 Prompt Guide:
// removes ellipses (which hurt intelligibility), collapses repeated terminal marks ("?!?" -> "?"),
// and ensures a single terminal punctuation mark (. ? !) before </d>.
func SanitizeH3Dialogue(text string) string {
	s := strings.TrimSpace(text)
	if s == "" {
		return ""
	}
	s = replaceEllipses(s, ", ")
	s = collapseRepeatedTerminalPunct(s)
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

func replaceEllipses(s, repl string) string {
	s = strings.ReplaceAll(s, "…", repl)
	var b strings.Builder
	for i := 0; i < len(s); {
		if s[i] == '.' {
			j := i
			for j < len(s) && s[j] == '.' {
				j++
			}
			if j-i >= 2 {
				b.WriteString(repl)
			} else {
				b.WriteByte('.')
			}
			i = j
			continue
		}
		b.WriteByte(s[i])
		i++
	}
	return b.String()
}

func collapseRepeatedTerminalPunct(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); {
		if s[i] == '?' || s[i] == '!' {
			j := i
			hasQ := false
			for j < len(s) && (s[j] == '?' || s[j] == '!') {
				if s[j] == '?' {
					hasQ = true
				}
				j++
			}
			if j-i >= 2 {
				if hasQ {
					b.WriteByte('?')
				} else {
					b.WriteByte('!')
				}
			} else {
				b.WriteByte(s[i])
			}
			i = j
			continue
		}
		b.WriteByte(s[i])
		i++
	}
	return b.String()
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
	lines := strings.Split(text, "\n")
	wantPrefix := strings.ToLower(section) + ":"
	startLine := -1
	var firstRest string
	for i, ln := range lines {
		low := strings.ToLower(ln)
		if strings.HasPrefix(low, wantPrefix) {
			startLine = i
			firstRest = strings.TrimSpace(ln[len(wantPrefix):])
			break
		}
	}
	if startLine < 0 {
		return ""
	}
	var body []string
	if firstRest != "" {
		body = append(body, firstRest)
	}
	for i := startLine + 1; i < len(lines); i++ {
		low := strings.ToLower(lines[i])
		isNext := false
		for _, hdr := range canonicalSections {
			if strings.HasPrefix(low, hdr+":") {
				isNext = true
				break
			}
		}
		if isNext {
			break
		}
		body = append(body, lines[i])
	}
	return strings.TrimSpace(strings.Join(body, "\n"))
}

func findDialogueTags(s string) []dialogueTagMatch {
	low := strings.ToLower(s)
	var out []dialogueTagMatch
	pos := 0
	for pos < len(s) {
		openIdx := strings.Index(low[pos:], "<d>")
		if openIdx < 0 {
			break
		}
		start := pos + openIdx
		innerStart := start + 3
		closeRel := strings.Index(low[innerStart:], "</d>")
		if closeRel < 0 {
			break
		}
		innerEnd := innerStart + closeRel
		end := innerEnd + 4
		inner := strings.TrimSpace(s[innerStart:innerEnd])
		header := ""
		body := inner
		if strings.HasPrefix(inner, "[") {
			if rb := strings.IndexByte(inner, ']'); rb > 0 {
				header = strings.TrimSpace(inner[1:rb])
				body = strings.TrimSpace(inner[rb+1:])
			}
		}
		out = append(out, dialogueTagMatch{
			Start:  start,
			End:    end,
			Header: header,
			Body:   body,
		})
		pos = end
	}
	return out
}

func stripDialogueTags(s string) string {
	tags := findDialogueTags(s)
	if len(tags) == 0 {
		return s
	}
	var b strings.Builder
	prev := 0
	for _, m := range tags {
		b.WriteString(s[prev:m.Start])
		prev = m.End
	}
	b.WriteString(s[prev:])
	return b.String()
}

func stripTrailingAfterCloseD(s string) string {
	low := strings.ToLower(s)
	var b strings.Builder
	i := 0
	for i < len(s) {
		if i+4 <= len(s) && low[i:i+4] == "</d>" {
			b.WriteString(s[i : i+4])
			j := i + 4
			for j < len(s) && (s[j] == ' ' || s[j] == '\t') {
				j++
			}
			if j < len(s) && (s[j] == '.' || s[j] == '!' || s[j] == '?') {
				i = j + 1
				continue
			}
			i += 4
			continue
		}
		b.WriteByte(s[i])
		i++
	}
	return b.String()
}

func findSubjectTags(s string) []subjectTagMatch {
	low := strings.ToLower(s)
	var out []subjectTagMatch
	pos := 0
	for pos < len(s) {
		rel := strings.Index(low[pos:], "<subject")
		if rel < 0 {
			break
		}
		start := pos + rel
		j := start + len("<subject")
		if j >= len(s) || (s[j] != ' ' && s[j] != '\t') {
			pos = j
			continue
		}
		for j < len(s) && (s[j] == ' ' || s[j] == '\t') {
			j++
		}
		numStart := j
		for j < len(s) && s[j] >= '0' && s[j] <= '9' {
			j++
		}
		if j > numStart && j < len(s) && s[j] == '>' {
			if idx, err := strconv.Atoi(s[numStart:j]); err == nil {
				out = append(out, subjectTagMatch{Start: start, End: j + 1, Index: idx})
				pos = j + 1
				continue
			}
		}
		pos = start + 1
	}
	return out
}

func isSpeakerToken(tok string) bool {
	tok = strings.TrimSpace(tok)
	if len(tok) < 2 || (tok[0] != 'S' && tok[0] != 's') || tok[1] < '1' || tok[1] > '9' {
		return false
	}
	for i := 2; i < len(tok); i++ {
		if tok[i] < '0' || tok[i] > '9' {
			return false
		}
	}
	return true
}

func findSpeakerTagInHeader(header string) string {
	for _, field := range strings.FieldsFunc(header, func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9'))
	}) {
		if isSpeakerToken(field) {
			return field
		}
	}
	return ""
}

func isParenSpeakerGroup(inner string) bool {
	parts := strings.Split(inner, ",")
	if len(parts) == 0 {
		return false
	}
	for _, p := range parts {
		if !isSpeakerToken(p) {
			return false
		}
	}
	return true
}

func hasParenSpeaker(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] != '(' {
			continue
		}
		closeIdx := strings.IndexByte(s[i+1:], ')')
		if closeIdx < 0 {
			break
		}
		if isParenSpeakerGroup(s[i+1 : i+1+closeIdx]) {
			return true
		}
	}
	return false
}

func stripParenSpeakers(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); {
		if s[i] == '(' {
			if closeRel := strings.IndexByte(s[i+1:], ')'); closeRel >= 0 {
				if isParenSpeakerGroup(s[i+1 : i+1+closeRel]) {
					i = i + 1 + closeRel + 1
					continue
				}
			}
		}
		b.WriteByte(s[i])
		i++
	}
	return b.String()
}

func hasShotOneHeader(s string) bool {
	low := strings.ToLower(s)
	pos := 0
	for pos < len(low) {
		rel := strings.Index(low[pos:], "[shot")
		if rel < 0 {
			return false
		}
		j := pos + rel + len("[shot")
		if j < len(low) && (low[j] == ' ' || low[j] == '\t') {
			for j < len(low) && (low[j] == ' ' || low[j] == '\t') {
				j++
			}
			if j+2 <= len(low) && low[j:j+2] == "1]" {
				return true
			}
		}
		pos = pos + rel + 1
	}
	return false
}

func findSubjectDefinitionLine(defs string, subjectIdx int) (string, bool) {
	wantHead := fmt.Sprintf("<subject %d> is ", subjectIdx)
	for _, ln := range strings.Split(defs, "\n") {
		norm := strings.ToLower(strings.Join(strings.Fields(ln), " "))
		if strings.HasPrefix(norm, wantHead) {
			return ln, true
		}
	}
	return "", false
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
			defLine, hasDef := findSubjectDefinitionLine(sec.SubjectDefinitions, b.Subject)
			boundOK := hasDef && strings.Contains(defLine, picTag)
			if boundOK {
				definedSubjects[b.Subject] = true
			}
			if (b.RequiredInShot || hasDef) && !boundOK {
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
	if strings.Contains(strings.ToLower(sec.RetentionAnalysis), "<d>") || hasParenSpeaker(sec.RetentionAnalysis) {
		rep.Warnings = append(rep.Warnings, "retention_analysis must record reference retention only (no dialogue or (Sx) speaker IDs)")
	}
	if !hasShotOneHeader(sec.DetailedDescription) {
		rep.Warnings = append(rep.Warnings, "detailed_description should open with [Shot 1] per official MiniMax H3 prompt guide")
	}

	// Every authoritative script line must appear inside a <d>[English] ...</d> tag verbatim
	// with speaker ID (SN) outside the tag (also accepting legacy <d>[SN, ...] ...</d> for compatibility).
	foundTags := findDialogueTags(sec.DetailedDescription)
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
		for _, tag := range foundTags {
			spoken := normalizeCompare(tag.Body)
			if strings.Contains(spoken, wantNorm) || spoken == wantNorm {
				matchedLine = true
				winStart := tag.Start - 220
				if winStart < 0 {
					winStart = 0
				}
				prefix := sec.DetailedDescription[winStart:tag.Start]
				if dl.SpeakerTag != "" {
					if strings.Contains(strings.ToUpper(prefix), "("+strings.ToUpper(dl.SpeakerTag)+")") {
						matchedSpeaker = true
					} else if sp := findSpeakerTagInHeader(tag.Header); strings.EqualFold(sp, dl.SpeakerTag) {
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
		for _, m := range findSubjectTags(sec.DetailedDescription) {
			known := false
			for _, b := range bindings {
				if b.Subject == m.Index {
					known = true
					break
				}
			}
			if !known {
				rep.Errors = append(rep.Errors, fmt.Sprintf("hallucinated subject: <Subject %d> used in detailed_description without any reference binding", m.Index))
			}
		}
	}

	// 5. H3 negative-wording & diffusion filler lint (H3 has no negative prompt, so naming
	// forbidden objects summons them; buzzwords waste token budget).
	for _, neg := range LintH3NegativeWording(sec.DetailedDescription + "\n" + sec.Summary) {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("H3 negative wording %q may summon the unwanted object; rephrase positively", neg))
	}
	if _, fillers := StripDiffusionFiller(sec.DetailedDescription + "\n" + sec.Summary); len(fillers) > 0 {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("diffusion filler terms (%s) add noise in H3 prompts", strings.Join(fillers, ", ")))
	}
	if fx := LintH3CleanFrameFX(sec.DetailedDescription + "\n" + sec.Summary + "\n" + sec.OverallSoundscape); len(fx) > 0 {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("CFG=1 clean-frame FX terms (%s) can trigger vignettes, grain, or crackle in Turbo H3", strings.Join(fx, ", ")))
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

	// Build sequential global speaker ID map (S1, S2, ...) in playback order per official MiniMax H3 R2V guide.
	subToSpeakerTag := map[int]string{}
	nextSpk := 0
	for _, dl := range req.Dialogue {
		if dl.SubjectIndex > 0 && subToSpeakerTag[dl.SubjectIndex] == "" {
			nextSpk++
			tag := strings.TrimSpace(dl.SpeakerTag)
			if tag == "" {
				tag = fmt.Sprintf("S%d", nextSpk)
			}
			subToSpeakerTag[dl.SubjectIndex] = tag
		}
	}

	// Rebuild canonical subject_definitions & retention_analysis following bookstudio_skill.md:
	// - <Subject N> cites <Picture N> cleanly without spatial layout instructions (e.g. "portrait on the left"),
	//   which CFG-distilled H3 checkpoints like PRISM_DMAD_PDMD can misinterpret as scene composition (causing duplicate characters/ghost faces).
	// - <Audio K> gets its own line binding to <Subject N> (Sx).
	// - retention_analysis uses <Subject N> (appears in [Shot 1]): fully_preserved/partially_preserved
	//   and <Audio K>: reference - ... (with zero (Sx) speaker IDs).
	var defLines []string
	var audioDefLines []string
	var retLines []string
	hasAudioRef := false
	for _, b := range req.Bindings {
		if b.Subject > 0 {
			desc := strings.TrimSpace(b.IdentityPrompt)
			picCite := fmt.Sprintf("<Picture %d>", b.Picture)
			if desc != "" {
				defLines = append(defLines, fmt.Sprintf("<Subject %d> is %s from %s, %s.", b.Subject, b.Label, picCite, strings.TrimSuffix(desc, ".")))
			} else {
				defLines = append(defLines, fmt.Sprintf("<Subject %d> is %s from %s.", b.Subject, b.Label, picCite))
			}
			marker := "fully_preserved"
			if b.Role == RoleEnvironment {
				marker = "partially_preserved"
			}
			retLines = append(retLines, fmt.Sprintf("<Subject %d> (appears in [Shot 1]): %s - %s identity and visual details from <Picture %d> are retained.", b.Subject, marker, b.Label, b.Picture))
			if b.Audio > 0 {
				hasAudioRef = true
				spTag := subToSpeakerTag[b.Subject]
				if spTag == "" {
					nextSpk++
					spTag = fmt.Sprintf("S%d", nextSpk)
					subToSpeakerTag[b.Subject] = spTag
				}
				audioDefLines = append(audioDefLines, fmt.Sprintf("<Audio %d> is the voice-timbre reference for <Subject %d> (%s), containing a spoken English vocal layer.", b.Audio, b.Subject, spTag))
				retLines = append(retLines, fmt.Sprintf("<Audio %d>: reference - its vocal timbre guides the dialogue delivery of <Subject %d> without copying the original signal.", b.Audio, b.Subject))
			}
		} else if b.RequiredInShot && (b.Role == RoleStoryboard || b.Role == RoleEndKeyframe || b.Role == RoleTargetPerspective) {
			retLines = append(retLines, fmt.Sprintf("<Picture %d> ([Shot 1] anchor): partially_preserved - follow %s composition.", b.Picture, b.Role))
		}
	}
	defLines = append(defLines, audioDefLines...)
	if len(defLines) > 0 {
		sec.SubjectDefinitions = strings.Join(defLines, "\n")
	} else if sec.SubjectDefinitions == "" {
		sec.SubjectDefinitions = "No external picture references bound."
	}

	if strings.TrimSpace(sec.Summary) == "" {
		var tasks []string
		if req.Continuity.Mode == "extend" || req.Continuity.Mode == "continue_clip" {
			tasks = append(tasks, "video continuation")
		}
		tasks = append(tasks, "reference generation")
		if hasAudioRef {
			tasks = append(tasks, "audio reference")
		}
		sec.Summary = fmt.Sprintf("[%s] %s", strings.Join(tasks, " + "), strings.TrimSpace(req.BeatPrompt))
	}

	if strings.TrimSpace(sec.RetentionAnalysis) == "" || len(retLines) > 0 {
		baseRet := strings.Join(retLines, "\n")
		if strings.TrimSpace(analysis.LightingContinuity) != "" {
			if baseRet != "" {
				baseRet += "\n"
			}
			baseRet += "Lighting continuity: " + strings.TrimSpace(analysis.LightingContinuity)
		}
		if strings.TrimSpace(sec.RetentionAnalysis) == "" {
			sec.RetentionAnalysis = baseRet
		} else {
			for _, b := range req.Bindings {
				picTag := fmt.Sprintf("<Picture %d>", b.Picture)
				subTag := fmt.Sprintf("<Subject %d>", b.Subject)
				if b.RequiredInShot && !strings.Contains(sec.RetentionAnalysis, picTag) && (b.Subject == 0 || !strings.Contains(sec.RetentionAnalysis, subTag)) {
					marker := "fully_preserved"
					if b.Role == RoleEnvironment || b.Role == RoleStoryboard || b.Role == RoleEndKeyframe || b.Role == RoleTargetPerspective {
						marker = "partially_preserved"
					}
					sec.RetentionAnalysis = strings.TrimSpace(sec.RetentionAnalysis) + "\n" + fmt.Sprintf("<Subject %d> (appears in [Shot 1]): %s - %s from %s.", b.Subject, marker, b.Label, picTag)
				}
				if b.Audio > 0 {
					aTag := fmt.Sprintf("<Audio %d>", b.Audio)
					if !strings.Contains(sec.RetentionAnalysis, aTag) {
						sec.RetentionAnalysis = strings.TrimSpace(sec.RetentionAnalysis) + "\n" + fmt.Sprintf("%s: reference - its vocal timbre guides the dialogue delivery of <Subject %d> without copying the original signal.", aTag, b.Subject)
					}
				}
			}
		}
	}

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
		matches := findSubjectTags(sec.DetailedDescription)
		if len(matches) > 0 {
			var b strings.Builder
			prev := 0
			for _, m := range matches {
				b.WriteString(sec.DetailedDescription[prev:m.Start])
				if validSubjects[m.Index] {
					b.WriteString(sec.DetailedDescription[m.Start:m.End])
				} else {
					b.WriteString("the figure")
				}
				prev = m.End
			}
			b.WriteString(sec.DetailedDescription[prev:])
			sec.DetailedDescription = b.String()
		}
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
	if !hasShotOneHeader(sec.DetailedDescription) {
		sec.DetailedDescription = "[Shot 1] " + strings.TrimSpace(sec.DetailedDescription)
	}
	// Official H3 guide: strip any stray punctuation immediately after </d> (e.g. "</d>.").
	sec.DetailedDescription = stripTrailingAfterCloseD(sec.DetailedDescription)
	// Strip truncated trailing section-header stubs (e.g. "overall_s" or "non_diegetic_").
	sec.DetailedDescription = stripTruncatedSectionStub(sec.DetailedDescription)
	// Keep retention_analysis free of dialogue tags or (Sx) speaker IDs.
	sec.RetentionAnalysis = stripParenSpeakers(sec.RetentionAnalysis)
	sec.RetentionAnalysis = stripDialogueTags(sec.RetentionAnalysis)

	// Enforce verbatim dialogue authority and separate (S1)/(S2) turns for every authoritative
	// script line in official H3 format.
	sec.DetailedDescription = splitMergedMultiSpeakerTags(sec.DetailedDescription, req.Dialogue)
	existingTags := findDialogueTags(sec.DetailedDescription)
	for _, dl := range req.Dialogue {
		wantNorm := normalizeCompare(dl.Text)
		if wantNorm == "" {
			continue
		}
		present := false
		for _, m := range existingTags {
			if strings.Contains(normalizeCompare(m.Body), wantNorm) {
				present = true
				break
			}
		}
		if !present {
			sec.DetailedDescription = strings.TrimSpace(sec.DetailedDescription) + " " + FormatCanonicalDialogueLine(dl)
		}
	}
	// Ensure any spoken <d> block has an explicit (S1)/(S2) speaker anchor outside <d>.
	if strings.Contains(strings.ToLower(sec.DetailedDescription), "<d>") && !hasParenSpeaker(sec.DetailedDescription) {
		anchor := "<Subject 1> (S1) says: "
		if len(req.Dialogue) > 0 && req.Dialogue[0].SubjectIndex > 0 {
			spTag := strings.TrimSpace(req.Dialogue[0].SpeakerTag)
			if spTag == "" {
				spTag = "S1"
			}
			anchor = fmt.Sprintf("<Subject %d> (%s) says: ", req.Dialogue[0].SubjectIndex, spTag)
		}
		if idx := strings.Index(strings.ToLower(sec.DetailedDescription), "<d>"); idx >= 0 {
			sec.DetailedDescription = sec.DetailedDescription[:idx] + anchor + sec.DetailedDescription[idx:]
		}
	}

	if strings.TrimSpace(sec.OverallSoundscape) == "" {
		sec.OverallSoundscape = nonEmpty(analysis.SoundscapeCue, "Natural diegetic room ambience matching the setting, subtle movement foley, clear foreground speech.")
	}
	if len(req.Dialogue) > 0 {
		// Official H3 guidance: set non_diegetic_music to N/A on dialogue scenes so 100% of
		// H3's 32 kHz AudioVAE fidelity goes to crisp actor voices and realistic room foley.
		sec.NonDiegeticMusic = "N/A"
	} else if strings.TrimSpace(sec.NonDiegeticMusic) == "" {
		sec.NonDiegeticMusic = nonEmpty(analysis.MusicCue, "N/A")
	}

	finalRep := ValidatePrompt(sec.Render(), req.Bindings, req.Dialogue)
	finalRep.AutoRepaired = true
	return sec, finalRep
}

func composeFallbackDescription(req DirectRequest, analysis SceneAnalysis) string {
	// Structured PerformanceBeats path (bookstudio_skill.md §2-4):
	// Opens with 1-sentence clean visual style before [Shot 1], establishes concrete actor positions in the room,
	// then interleaves chronological observable physical actions, facial emotions, sequential (S1)/(S2)
	// voice-referenced <d>[English] ...</d> dialogue, and explicit mouth-closing pauses after each </d>.
	if len(req.PerformanceBeats) > 0 {
		mood := nonEmpty(strings.TrimSpace(req.SceneMood), "natural low-key lighting")
		mood = strings.TrimSuffix(mood, ".")
		stylePhrase := strings.TrimSpace(req.VisualStyle)
		if stylePhrase == "" {
			skill := FindFlavourSkill(req.FlavourSkillID)
			stylePhrase = nonEmpty(strings.TrimSpace(skill.VisualStyleLead), "a realistic live-action period cinema style")
		} else if !strings.HasPrefix(strings.ToLower(stylePhrase), "a ") && !strings.HasPrefix(strings.ToLower(stylePhrase), "an ") {
			stylePhrase = "a " + stylePhrase
		}
		var styleLead string
		if len(mood) > 0 && (strings.HasPrefix(mood, "Lit ") || strings.HasPrefix(mood, "Clean ") || strings.HasPrefix(mood, "Cold ") || strings.HasPrefix(mood, "Pale ") || strings.HasPrefix(mood, "Steady ") || strings.HasPrefix(mood, "Vivid ") || strings.HasPrefix(mood, "Neon ") || strings.HasPrefix(mood, "High-contrast ")) {
			styleLead = fmt.Sprintf("The target video uses %s with crisp visual clarity. %s.", stylePhrase, mood)
		} else {
			styleLead = fmt.Sprintf("The target video uses %s with %s and crisp visual clarity.", stylePhrase, mood)
		}

		var parts []string
		parts = append(parts, "[Shot 1]")
		switch req.Continuity.Mode {
		case "continue_clip", "extend":
			parts = append(parts, fmt.Sprintf("Continuing seamlessly from %s with matching lighting, wardrobe, and camera momentum.", nonEmpty(req.Continuity.PreviousShotNote, "the previous shot")))
		case "bridge_clip":
			parts = append(parts, "Bridging smoothly from the opening anchor frame toward the target end frame.")
		}
		cam := nonEmpty(strings.TrimSpace(analysis.CameraPlan), strings.TrimSpace(req.CameraHint))
		envSub := 0
		for _, b := range req.Bindings {
			if b.Role == RoleEnvironment && b.Subject > 0 {
				envSub = b.Subject
				break
			}
		}
		if cam != "" && envSub > 0 {
			parts = append(parts, fmt.Sprintf("%s inside <Subject %d>.", strings.TrimSuffix(cam, "."), envSub))
		} else if envSub > 0 {
			parts = append(parts, fmt.Sprintf("A medium shot establishes <Subject %d>.", envSub))
		}
		if len(req.ActorPositions) > 0 {
			var posParts []string
			for _, ap := range req.ActorPositions {
				if ap.SubjectIndex <= 0 {
					continue
				}
				s := fmt.Sprintf("<Subject %d> is %s", ap.SubjectIndex, strings.TrimSpace(ap.Position))
				if p := strings.TrimSpace(ap.Posture); p != "" {
					s += ", " + strings.TrimSuffix(p, ".")
				}
				posParts = append(posParts, s)
			}
			if len(posParts) > 0 {
				parts = append(parts, strings.Join(posParts, "; ")+".")
			}
		}
		// Bind any hero prop (<Subject K>) without saying it "rests in frame" (which causes H3
		// to spawn a second duplicate copy resting on a table while an actor also holds the prop).
		for _, b := range req.Bindings {
			if b.Role == RoleObject && b.Subject > 0 && b.RequiredInShot {
				lbl := strings.TrimSpace(b.Label)
				if strings.HasPrefix(strings.ToLower(lbl), "the ") {
					lbl = strings.TrimSpace(lbl[4:])
				}
				parts = append(parts, fmt.Sprintf("The single %s appearing in this shot is <Subject %d>.", lbl, b.Subject))
			}
		}

		// Assign sequential speaker IDs (S1, S2, ...) strictly in playback order, keeping
		// off-screen/disembodied voices (AI announcers, narrators, intercoms) completely separate
		// from on-screen <Subject K> actors so on-screen lips NEVER move during voiceover!
		spkKeyToTag := map[string]string{}
		spkCount := 0
		nextSpkTag := func(key string) string {
			if tag := spkKeyToTag[key]; tag != "" {
				return tag
			}
			spkCount++
			tag := fmt.Sprintf("S%d", spkCount)
			spkKeyToTag[key] = tag
			return tag
		}
		for _, pb := range req.PerformanceBeats {
			subj := pb.CharacterName
			if pb.SubjectIndex > 0 {
				subj = fmt.Sprintf("<Subject %d>", pb.SubjectIndex)
			}
			act := strings.TrimSuffix(strings.TrimSpace(pb.PhysicalAction), ".")
			emo := strings.TrimSuffix(strings.TrimSpace(pb.Emotion), ".")
			dlg := strings.TrimSpace(pb.Dialog)
			tone := strings.TrimSuffix(strings.TrimSpace(pb.VocalTone), ".")

			var beat strings.Builder
			if dlg != "" && (pb.Offscreen || pb.SubjectIndex <= 0) {
				// Disembodied / off-screen voiceover: first describe any on-screen listener reaction
				// with an explicit closed-mouth lock, then attach (SN) strictly to the off-screen voice
				// (NEVER prefixing <Subject K> before (SN)!).
				if pb.SubjectIndex > 0 && act != "" {
					fmt.Fprintf(&beat, "%s %s", subj, act)
					if emo != "" {
						fmt.Fprintf(&beat, ", showing vivid %s while keeping their lips completely closed listening silently.", emo)
					} else {
						beat.WriteString(", keeping their lips completely closed while listening silently.")
					}
					beat.WriteByte(' ')
				}
				offLbl := nonEmpty(strings.TrimSpace(pb.OffscreenLabel), "disembodied off-screen voice")
				spTag := nextSpkTag("off:" + strings.ToLower(offLbl))
				cleanDlg := SanitizeH3Dialogue(dlg)
				if tone != "" {
					fmt.Fprintf(&beat, "An off-screen %s (%s) echoes overhead (%s) while every on-screen character keeps their mouth shut listening in silence: <d>[English] %s</d>", offLbl, spTag, tone, cleanDlg)
				} else {
					fmt.Fprintf(&beat, "An off-screen %s (%s) echoes overhead while every on-screen character keeps their mouth shut listening in silence: <d>[English] %s</d>", offLbl, spTag, cleanDlg)
				}
			} else if dlg != "" {
				spTag := nextSpkTag(fmt.Sprintf("sub:%d", pb.SubjectIndex))
				fmt.Fprintf(&beat, "%s (%s)", subj, spTag)
				if act != "" {
					fmt.Fprintf(&beat, " %s", act)
				}
				if emo != "" {
					fmt.Fprintf(&beat, ", showing vivid %s across their face and eyes,", emo)
				}
				voiceClause := ""
				if pb.AudioIndex > 0 {
					voiceClause = fmt.Sprintf(" in the voice timbre referenced from <Audio %d>", pb.AudioIndex)
				}
				cleanDlg := SanitizeH3Dialogue(dlg)
				if tone != "" {
					fmt.Fprintf(&beat, " and speaks expressively%s with dynamic emotional delivery (%s): <d>[English] %s</d> %s closes their lips.", voiceClause, tone, cleanDlg, subj)
				} else {
					fmt.Fprintf(&beat, " and speaks expressively%s: <d>[English] %s</d> %s closes their lips.", voiceClause, cleanDlg, subj)
				}
			} else {
				beat.WriteString(subj)
				if act != "" {
					fmt.Fprintf(&beat, " %s", act)
				}
				if emo != "" {
					fmt.Fprintf(&beat, " with a %s expression", emo)
				}
				beat.WriteString(".")
			}
			parts = append(parts, beat.String())
		}
		if len(req.Dialogue) == 0 {
			parts = append(parts, "No one speaks.")
		}
		if nextNote := strings.TrimSuffix(strings.TrimSpace(req.Continuity.NextShotNote), "."); nextNote != "" {
			parts = append(parts, fmt.Sprintf("By the closing frame, %s.", nextNote))
		}
		return styleLead + "\n" + strings.Join(parts, " ")
	}

	var parts []string
	parts = append(parts, "[Shot 1]")
	switch req.Continuity.Mode {
	case "continue_clip", "extend":
		parts = append(parts, fmt.Sprintf("Continuing seamlessly from %s with matching lighting, wardrobe, and camera momentum,", nonEmpty(req.Continuity.PreviousShotNote, "the previous shot")))
	case "bridge_clip":
		parts = append(parts, "Bridging smoothly from the opening anchor frame toward the target end frame,")
	}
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
	blkSum := strings.TrimSpace(analysis.BlockingSummary)
	blkNote := strings.TrimSpace(req.BlockingNote)
	if blkSum != "" {
		parts = append(parts, "Staging: "+strings.TrimSuffix(blkSum, ".")+".")
	} else if blkNote != "" {
		parts = append(parts, "Staging: "+strings.TrimSuffix(blkNote, ".")+".")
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

// stripTruncatedSectionStub removes partial trailing section header fragments (such as
// "overall_s" or "non_diegetic_") that appear when an LLM truncates right before the next header.
func stripTruncatedSectionStub(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	for _, hdr := range []string{"overall_soundscape", "non_diegetic_music"} {
		for n := len(hdr) - 1; n >= 6; n-- {
			stub := hdr[:n]
			if strings.HasSuffix(strings.ToLower(s), stub) {
				s = strings.TrimSpace(s[:len(s)-len(stub)])
				break
			}
			if idx := strings.Index(strings.ToLower(s), stub+" <subject "); idx >= 0 {
				s = strings.TrimSpace(s[:idx]) + " " + strings.TrimSpace(s[idx+len(stub):])
				break
			}
		}
	}
	return strings.TrimSpace(s)
}

// splitMergedMultiSpeakerTags detects any single <d>...</d> block that absorbed two or more
// authoritative dialogue lines belonging to distinct speakers and replaces it with properly
// alternating canonical <Subject N> (S1)/(S2) turns.
func splitMergedMultiSpeakerTags(desc string, dialogue []DialogueLine) string {
	if len(dialogue) < 2 {
		return desc
	}
	tags := findDialogueTags(desc)
	if len(tags) == 0 {
		return desc
	}
	var b strings.Builder
	prev := 0
	for _, m := range tags {
		b.WriteString(desc[prev:m.Start])
		innerNorm := normalizeCompare(m.Body)
		var matched []DialogueLine
		speakers := map[string]bool{}
		if innerNorm != "" {
			for _, dl := range dialogue {
				wantNorm := normalizeCompare(dl.Text)
				if wantNorm != "" && strings.Contains(innerNorm, wantNorm) {
					matched = append(matched, dl)
					spKey := strings.TrimSpace(dl.SpeakerTag)
					if spKey == "" {
						spKey = fmt.Sprintf("sub-%d-%s", dl.SubjectIndex, dl.CharacterName)
					}
					speakers[spKey] = true
				}
			}
		}
		if len(matched) >= 2 && len(speakers) >= 2 {
			var parts []string
			for i, dl := range matched {
				if i == 0 {
					parts = append(parts, fmt.Sprintf("<d>[English] %s</d>", SanitizeH3Dialogue(dl.Text)))
				} else {
					parts = append(parts, FormatCanonicalDialogueLine(dl))
				}
			}
			b.WriteString(strings.Join(parts, " "))
		} else {
			b.WriteString(desc[m.Start:m.End])
		}
		prev = m.End
	}
	b.WriteString(desc[prev:])
	return b.String()
}
