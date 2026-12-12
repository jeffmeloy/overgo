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

// SplitBookChapters breaks a multi-chapter book manuscript into ordered chapters and
// bounded paragraph beats (capped at maxShotsPerChap per chapter) without silently dropping chapters.
func SplitBookChapters(text string, maxShotsPerChap int) []BookChapterInput {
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
		if len(beats) == 0 {
			return
		}
		// Chunk oversized chapters into continuation parts rather than discarding prose.
		part := 1
		for start := 0; start < len(beats); start += maxShotsPerChap {
			end := minInt(len(beats), start+maxShotsPerChap)
			title := curTitle
			if title == "" {
				title = fmt.Sprintf("Chapter %d", len(chapters)+1)
			} else if part > 1 {
				title = fmt.Sprintf("%s (Part %d)", curTitle, part)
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
			flush()
			curTitle = strings.TrimLeft(trimmed, "# ")
			curBuf = nil
			continue
		}
		curBuf = append(curBuf, line)
	}
	flush()
	return chapters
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
