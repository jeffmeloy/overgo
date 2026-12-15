package bookstudio

import (
	"fmt"
	"strings"
)

// BookChapterInput represents one chapter parsed from raw book prose before shot planning.
type BookChapterInput struct {
	Title string
	Beats []string
}

// SplitBookChaptersWithBeatWords parses a multi-chapter book into ordered chapters and beats.
// When targetBeatWords > 0, consecutive short dialogue/narration paragraphs within a chapter
// are coalesced up to targetBeatWords so every word of a full novel or short story is preserved
// in cohesive cinematic shots without fragmenting 4-word dialogue replies into separate clips.
func SplitBookChaptersWithBeatWords(text string, maxShotsPerChap, targetBeatWords int) []BookChapterInput {
	if maxShotsPerChap <= 0 {
		maxShotsPerChap = 6
	}
	normalized := strings.ReplaceAll(strings.TrimSpace(text), "\r\n", "\n")
	if normalized == "" {
		return nil
	}

	var chapters []BookChapterInput
	curTitle := ""
	var curBuf []string

	flush := func() {
		body := strings.TrimSpace(strings.Join(curBuf, "\n"))
		if body == "" {
			return
		}
		beats := splitParagraphs(body)
		if targetBeatWords > 0 {
			beats = coalesceParagraphBeats(beats, targetBeatWords)
		}
		if len(beats) == 0 {
			return
		}
		// Chunk oversized chapters into continuation parts rather than discarding prose.
		baseTitle := curTitle
		if baseTitle == "" {
			baseTitle = fmt.Sprintf("Chapter %d", len(chapters)+1)
		}
		part := 1
		for start := 0; start < len(beats); start += maxShotsPerChap {
			end := minInt(len(beats), start+maxShotsPerChap)
			title := baseTitle
			if part > 1 {
				title = fmt.Sprintf("%s (Part %d)", baseTitle, part)
			}
			chapters = append(chapters, BookChapterInput{
				Title: title,
				Beats: beats[start:end],
			})
			part++
		}
	}

	for _, line := range strings.Split(normalized, "\n") {
		trimmed := strings.TrimSpace(line)
		if isChapterHeading(trimmed) {
			// Skip tiny title/byline preambles before the first explicit chapter heading
			// (e.g. "THE MONKEY'S PAW\nby W.W. Jacobs" before "I.") so they never spawn
			// a spurious hallucinated opening chapter.
			preamble := strings.TrimSpace(strings.Join(curBuf, "\n"))
			if curTitle == "" && len(chapters) == 0 && len(strings.Fields(preamble)) < 25 {
				curBuf = nil
			} else {
				flush()
			}
			curTitle = strings.TrimLeft(trimmed, "# ")
			curBuf = nil
			continue
		}
		curBuf = append(curBuf, line)
	}
	flush()
	// Classic stories (e.g. W.W. Jacobs' "The Monkey's Paw") often omit "I." before Act I while
	// explicitly numbering "II." and "III.". Normalize untitled opening "Chapter 1" chunks to "I."
	// when followed by a Roman numeral "II" heading and no "I" heading already exists.
	hasRomanI := false
	hasRomanII := false
	for _, ch := range chapters {
		t := strings.TrimRight(strings.TrimSpace(ch.Title), ".:")
		if t == "I" {
			hasRomanI = true
		}
		if t == "II" {
			hasRomanII = true
		}
	}
	if hasRomanII && !hasRomanI {
		for i := range chapters {
			if chapters[i].Title == "Chapter 1" {
				chapters[i].Title = "I."
			} else if strings.HasPrefix(chapters[i].Title, "Chapter 1 (Part ") {
				chapters[i].Title = "I." + strings.TrimPrefix(chapters[i].Title, "Chapter 1")
			}
		}
	}
	return chapters
}

func coalesceParagraphBeats(paras []string, targetWords int) []string {
	if targetWords <= 0 || len(paras) <= 1 {
		return paras
	}
	var out []string
	var cur []string
	curWords := 0
	for _, p := range paras {
		w := len(strings.Fields(p))
		if len(cur) > 0 && curWords+w > targetWords {
			out = append(out, strings.Join(cur, " "))
			cur = nil
			curWords = 0
		}
		cur = append(cur, p)
		curWords += w
	}
	if len(cur) > 0 {
		out = append(out, strings.Join(cur, " "))
	}
	return out
}

func isChapterHeading(line string) bool {
	if line == "" || len(line) > 96 {
		return false
	}
	clean := strings.TrimLeft(line, "# ")
	lower := strings.ToLower(clean)
	if strings.HasPrefix(lower, "chapter ") ||
		strings.HasPrefix(lower, "prologue") ||
		strings.HasPrefix(lower, "epilogue") ||
		strings.HasPrefix(lower, "part ") ||
		strings.HasPrefix(lower, "act ") ||
		strings.HasPrefix(lower, "section ") {
		return true
	}
	// Match standalone Roman numeral chapter/act headings such as "I.", "II.", "III.", "IV".
	trimmed := strings.TrimRight(clean, ".:")
	if len(trimmed) >= 1 && len(trimmed) <= 7 {
		allRoman := true
		for _, r := range trimmed {
			switch r {
			case 'I', 'V', 'X', 'L', 'C':
			default:
				allRoman = false
			}
		}
		if allRoman {
			return true
		}
	}
	return false
}
