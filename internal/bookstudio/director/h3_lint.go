package director

import (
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
