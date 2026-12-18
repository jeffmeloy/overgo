package director

import (
	"fmt"
	"strings"
)

// H3MinTrainedFrames is MiniMax H3's trained lower floor (124 frames = 5.17s at 24fps).
// Clips shorter than this still render but exhibit degraded motion dynamics.
const H3MinTrainedFrames = 124

var diffusionFillerPhrases = []string{
	"trending on artstation",
	"ultra-detailed",
	"ultra detailed",
	"highly detailed",
	"hyper-realistic",
	"hyper realistic",
	"award-winning",
	"award winning",
	"best quality",
	"high quality",
	"masterpiece",
	"breathtaking",
	"stunning",
	"gorgeous",
	"8k",
	"4k",
	"uhd",
}

// cfg1PoisonFXTerms trigger dark corner vignettes, grain/crackle spikes, or analog artifacts
// under MiniMax H3 Turbo CFG=1 (which has no negative prompt). Keep clean modern positive wording
// unless film FX is explicitly requested (see bookstudio_skill.md §4).
var cfg1PoisonFXTerms = []string{
	"35mm",
	"16mm",
	"anamorphic",
	"film grain",
	"vignette",
	"crackling",
	"crackle",
	"flickering",
	"flicker",
	"vintage",
	"analog",
	"scratches",
	"light leak",
	"lens flare",
	"letterbox",
	"vhs",
	"crt",
	"overlay",
}

// LintH3CleanFrameFX detects unsolicited film/analog FX poison words outside <d> dialogue
// that induce vignettes, grain, or audio/visual crackle under MiniMax H3 CFG=1.
func LintH3CleanFrameFX(text string) []string {
	clean := stripDialogueForLint(text)
	low := strings.ToLower(clean)
	var findings []string
	seen := map[string]bool{}
	for _, term := range cfg1PoisonFXTerms {
		pos := 0
		for pos < len(low) {
			rel := strings.Index(low[pos:], term)
			if rel < 0 {
				break
			}
			idx := pos + rel
			leftOK := idx == 0 || !isWordByte(low[idx-1])
			rightOK := idx+len(term) == len(low) || !isWordByte(low[idx+len(term)])
			if leftOK && rightOK {
				if !seen[term] {
					seen[term] = true
					findings = append(findings, term)
				}
				break
			}
			pos = idx + 1
		}
	}
	return findings
}

// houseNegativeExceptions are MiniMax-H3-tested negative phrases that suppress hallucinated
// speech or text overlays without summoning forbidden visual props.
var houseNegativeExceptions = []string{
	"no one speaks",
	"nobody speaks",
	"nobody says",
	"no dialogue",
	"no speech",
	"no spoken",
	"no narration",
	"no voiceover",
	"no music",
	"no score",
	"no non-diegetic",
	"there is no writing",
	"no writing",
	"no text",
	"no subtitles",
	"no captions",
	"does not speak",
	"do not speak",
	"not speaking",
	"without speaking",
	"without dialogue",
	"without sound",
	"without music",
	"without cutting",
	"without a cut",
	"without flipping",
	"without crossing",
	"without breaking",
	"no cut",
	"no cuts",
	"no jump cut",
}

// PromptHasDialogue reports whether text contains a non-empty <d>...</d> spoken line.
func PromptHasDialogue(text string) bool {
	for _, m := range findDialogueTags(text) {
		if strings.TrimSpace(m.Body) != "" {
			return true
		}
	}
	return false
}

// stripDialogueForLint removes <d>...</d> spans so visual prompt lint never flags words
// spoken by characters inside dialogue.
func stripDialogueForLint(text string) string {
	tags := findDialogueTags(text)
	if len(tags) == 0 {
		return text
	}
	var b strings.Builder
	prev := 0
	for _, m := range tags {
		b.WriteString(text[prev:m.Start])
		b.WriteByte(' ')
		prev = m.End
	}
	b.WriteString(text[prev:])
	return b.String()
}

// LintH3NegativeWording detects non-house negative constructions ("no ...", "without ...",
// "never ...") outside <d> dialogue. MiniMax H3 has no negative prompt, so naming forbidden
// visual nouns ("no photographs on the wall") actively causes H3 to render them.
func LintH3NegativeWording(text string) []string {
	clean := stripDialogueForLint(text)
	clauses := splitLintClauses(clean)
	var findings []string
	seen := map[string]bool{}
	for _, cl := range clauses {
		low := strings.ToLower(strings.TrimSpace(cl))
		if low == "" {
			continue
		}
		if matchesAnySubstring(low, houseNegativeExceptions) {
			continue
		}
		words := strings.Fields(low)
		for i, w := range words {
			normW := strings.Trim(w, ",.;:!?\"'()-")
			if normW != "no" && normW != "without" && normW != "never" {
				continue
			}
			if i+1 >= len(words) {
				continue
			}
			nextW := strings.Trim(words[i+1], ",.;:!?\"'()-")
			if nextW == "" || nextW == "longer" || nextW == "more" || nextW == "one" {
				continue
			}
			end := i + 4
			if end > len(words) {
				end = len(words)
			}
			phrase := strings.Trim(strings.Join(words[i:end], " "), ",.;:!?\"'")
			if matchesAnySubstring(phrase, houseNegativeExceptions) {
				continue
			}
			if !seen[phrase] {
				seen[phrase] = true
				findings = append(findings, phrase)
			}
			break
		}
	}
	return findings
}

// StripDiffusionFiller removes diffusion-era buzzwords ("masterpiece", "8k", "ultra-detailed",
// etc.) outside <d> dialogue spans, returning the cleaned prompt and the list of removed terms.
func StripDiffusionFiller(text string) (string, []string) {
	tags := findDialogueTags(text)
	var out strings.Builder
	var removed []string
	seen := map[string]bool{}

	cleanSpan := func(span string) string {
		cur := span
		for _, phrase := range diffusionFillerPhrases {
			var hit bool
			cur, hit = removeCaseInsensitivePhrase(cur, phrase)
			if hit && !seen[phrase] {
				seen[phrase] = true
				removed = append(removed, phrase)
			}
		}
		return collapseCleanSpacing(cur)
	}

	prev := 0
	for _, m := range tags {
		out.WriteString(cleanSpan(text[prev:m.Start]))
		out.WriteString(text[m.Start:m.End])
		prev = m.End
	}
	out.WriteString(cleanSpan(text[prev:]))
	return strings.TrimSpace(out.String()), removed
}

// InjectOverlapTimingCue inserts an explicit H3 timestamp anchor into speaking continuation
// prompts carrying a pinned overlap window (overlapFrames / fps seconds) so MiniMax H3 waits
// until the trimmed overlap finishes before delivering new spoken lines. Idempotent and no-op
// for silent shots or short overlaps (< 24 frames).
func InjectOverlapTimingCue(prompt string, overlapFrames, fps int) string {
	if overlapFrames < 24 || fps <= 0 || !PromptHasDialogue(prompt) {
		return prompt
	}
	low := strings.ToLower(prompt)
	if strings.Contains(low, "00:00.000 to ") || strings.Contains(low, "continue the carried motion") {
		return prompt
	}
	sec := float64(overlapFrames) / float64(fps)
	ts := fmt.Sprintf("00:%06.3f", sec)
	cue := fmt.Sprintf(
		"From 00:00.000 to %s, continue the carried motion, framing, and ambience from the pinned overlap seamlessly with no new dialogue; starting at %s, the new action and spoken lines unfold as follows:",
		ts, ts,
	)
	if idx := strings.Index(low, "[shot 1]"); idx >= 0 {
		insertAt := idx + len("[shot 1]")
		rest := strings.TrimLeft(prompt[insertAt:], " ")
		if rest == "" {
			return prompt[:insertAt] + " " + cue
		}
		return prompt[:insertAt] + " " + cue + " " + rest
	}
	if idx := strings.Index(low, "detailed_description:"); idx >= 0 {
		insertAt := idx + len("detailed_description:")
		rest := strings.TrimLeft(prompt[insertAt:], " \n")
		return prompt[:insertAt] + "\n" + cue + " " + rest
	}
	return cue + " " + prompt
}

// LintH3PromptStructure catches structural prompt defects that degrade MiniMax H3
// lip-sync, identity binding, or spatial staging:
//  1. Garbled adjective/article splices right before "<Subject N>" (e.g. "weathered <Subject 1> (S1)").
//  2. Contradictory screen-side anchoring in the same clause (e.g. "screen-left beside ... far-right wall").
//  3. Spoken <d> dialogue dumped after closing/static-hold beats.
//  4. Repeated adjacent words outside <d> dialogue (e.g. "cinema cinema", "warm warm").
func LintH3PromptStructure(text string) []string {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	var findings []string
	seen := map[string]bool{}
	add := func(msg string) {
		if !seen[msg] {
			seen[msg] = true
			findings = append(findings, msg)
		}
	}

	// 1. Garbled adjective/article splice immediately before <Subject N>.
	badLeadWords := map[string]bool{
		"a": true, "an": true, "deep": true, "weathered": true, "warm": true,
		"raspy": true, "gravelly": true, "soft": true, "quiet": true,
		"gentle": true, "bright": true, "crisp": true, "stern": true, "trembling": true,
	}
	cleanNoDlg := stripDialogueForLint(text)
	for _, m := range findSubjectTags(cleanNoDlg) {
		prefix := strings.TrimSpace(cleanNoDlg[:m.Start])
		if prefix == "" {
			continue
		}
		fields := strings.Fields(prefix)
		if len(fields) == 0 {
			continue
		}
		prevRaw := fields[len(fields)-1]
		if strings.HasSuffix(prevRaw, ".") || strings.HasSuffix(prevRaw, ",") ||
			strings.HasSuffix(prevRaw, ";") || strings.HasSuffix(prevRaw, ":") ||
			strings.HasSuffix(prevRaw, "!") || strings.HasSuffix(prevRaw, "?") {
			continue
		}
		prevWord := strings.ToLower(strings.Trim(prevRaw, "\"'()-"))
		if badLeadWords[prevWord] {
			add(fmt.Sprintf("garbled subject splice %q before <Subject %d>", prevWord, m.Index))
		}
	}

	// 2. Contradictory screen-left vs far-right wall anchor in a single positioning clause.
	for _, cl := range splitLintClauses(cleanNoDlg) {
		low := strings.ToLower(strings.TrimSpace(cl))
		if low == "" {
			continue
		}
		if hasContradictorySideAnchor(low, "screen-left", "far-right wall") ||
			hasContradictorySideAnchor(low, "frame-left", "far-right wall") ||
			hasContradictorySideAnchor(low, "screen-left", "right wall") ||
			hasContradictorySideAnchor(low, "frame-left", "right wall") ||
			hasContradictorySideAnchor(low, "screen-right", "far-left wall") ||
			hasContradictorySideAnchor(low, "frame-right", "far-left wall") ||
			hasContradictorySideAnchor(low, "screen-right", "left wall") ||
			hasContradictorySideAnchor(low, "frame-right", "left wall") {
			add("contradictory screen-left/right wall anchor in clause: " + strings.TrimSpace(cl))
		}
	}

	// 3. Spoken <d> dialogue placed after closing/static-hold phrasing.
	closingMarkers := []string{
		"holds static for the final",
		"for the final beat",
		"by the closing frame",
		"in the closing frame",
		"settles and holds static",
	}
	lowFull := strings.ToLower(text)
	for _, m := range findDialogueTags(text) {
		before := lowFull[:m.Start]
		for _, cm := range closingMarkers {
			if strings.Contains(before, cm) {
				add(fmt.Sprintf("spoken <d> dialogue appears after closing/static beat (%q)", cm))
				break
			}
		}
	}

	// 4. Repeated adjacent words outside <d> dialogue.
	exemptRepeat := map[string]bool{"had": true, "that": true, "knock": true, "ha": true, "tick": true}
	for _, cl := range splitLintClauses(cleanNoDlg) {
		words := strings.Fields(cl)
		for i := 1; i < len(words); i++ {
			if strings.HasSuffix(words[i-1], ",") || strings.HasSuffix(words[i-1], ":") {
				continue
			}
			w1 := strings.ToLower(strings.Trim(words[i-1], "\"'()-"))
			w2 := strings.ToLower(strings.Trim(words[i], "\"'()-"))
			if len(w1) >= 2 && w1 == w2 && isAlphaWord(w1) && !exemptRepeat[w1] {
				add(fmt.Sprintf("repeated adjacent word %q", w1))
			}
		}
	}
	return findings
}

func hasContradictorySideAnchor(clause, sideA, wallB string) bool {
	iA := strings.Index(clause, sideA)
	iB := strings.Index(clause, wallB)
	if iA < 0 || iB < 0 || iB <= iA {
		return false
	}
	between := clause[iA+len(sideA) : iB]
	// Legitimate gaze/facing or two-actor separation ("screen-left looking toward the right wall",
	// "screen-left ... and Herbert ... right wall") is allowed.
	for _, okCue := range []string{"toward", "facing", "looking", "glanc", "gaz", "turn", "walk", "cross", "step", " and ", " while ", " whereas "} {
		if strings.Contains(between, okCue) {
			return false
		}
	}
	if len(strings.Fields(between)) > 10 {
		return false
	}
	for _, attach := range []string{"beside", "against", "by ", "at ", "near", "on "} {
		if strings.Contains(between, attach) {
			return true
		}
	}
	return false
}

func isAlphaWord(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < 'a' || s[i] > 'z' {
			return false
		}
	}
	return true
}

// SanitizeSilentShotPrompt strips <Audio N> reference tags and rewrites speaking definitions
// into silent presence whenever a shot contains no <d>...</d> dialogue, preventing MiniMax H3
// from hallucinating garbled speech from carried voice conditioning.
func SanitizeSilentShotPrompt(prompt string) string {
	if PromptHasDialogue(prompt) {
		return prompt
	}
	s := stripAudioRefTags(prompt)
	s = strings.ReplaceAll(s, " speaking in this scene.", " in this scene, and does not speak.")
	s = strings.ReplaceAll(s, " speaking in this scene,", " in this scene, silent,")
	s = strings.ReplaceAll(s, "who also speaks in this scene.", "who also appears in this scene.")
	return collapseCleanSpacing(s)
}

func stripAudioRefTags(s string) string {
	low := strings.ToLower(s)
	var b strings.Builder
	i := 0
	for i < len(s) {
		if strings.HasPrefix(low[i:], "<audio ") {
			if closeRel := strings.IndexByte(s[i:], '>'); closeRel > 0 && closeRel < 16 {
				i += closeRel + 1
				continue
			}
		}
		b.WriteByte(s[i])
		i++
	}
	return b.String()
}

func splitLintClauses(s string) []string {
	var out []string
	var cur strings.Builder
	for _, r := range s {
		switch r {
		case '.', '!', '?', ';', '\n':
			if cur.Len() > 0 {
				out = append(out, cur.String())
				cur.Reset()
			}
		default:
			cur.WriteRune(r)
		}
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

func matchesAnySubstring(s string, patterns []string) bool {
	for _, p := range patterns {
		if strings.Contains(s, p) {
			return true
		}
	}
	return false
}

func isWordByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

func removeCaseInsensitivePhrase(s, phrase string) (string, bool) {
	low := strings.ToLower(s)
	pLen := len(phrase)
	if pLen == 0 || len(low) < pLen {
		return s, false
	}
	var b strings.Builder
	i := 0
	hit := false
	for i < len(s) {
		if i+pLen <= len(s) && low[i:i+pLen] == phrase {
			leftOK := i == 0 || !isWordByte(s[i-1])
			rightOK := i+pLen == len(s) || !isWordByte(s[i+pLen])
			if leftOK && rightOK {
				hit = true
				i += pLen
				for i < len(s) && (s[i] == ',' || s[i] == ' ') {
					if s[i] == ',' {
						i++
						break
					}
					i++
				}
				continue
			}
		}
		b.WriteByte(s[i])
		i++
	}
	if !hit {
		return s, false
	}
	return b.String(), true
}

func collapseCleanSpacing(s string) string {
	lines := strings.Split(s, "\n")
	for i, ln := range lines {
		lines[i] = strings.Join(strings.Fields(ln), " ")
	}
	return strings.Join(lines, "\n")
}
