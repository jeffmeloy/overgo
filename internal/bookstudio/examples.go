package bookstudio

import (
	_ "embed"
	"strings"
)

//go:embed examples/the_monkeys_paw.txt
var monkeysPawFull string

// BookExample is a built-in public-domain story ready to load in one click.
type BookExample struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Author      string `json:"author"`
	WordCount   int    `json:"word_count"`
	Description string `json:"description"`
	BookText    string `json:"book_text"`
}

// BuiltinExamples returns curated public-domain stories bundled with BookStudio.
func BuiltinExamples() []BookExample {
	full := strings.TrimSpace(monkeysPawFull)
	opening := extractOpeningBeats(full, 6)
	return []BookExample{
		{
			ID:          "monkeys-paw-opening",
			Title:       "The Monkey's Paw — Part I (Opening Test)",
			Author:      "W. W. Jacobs (1902, Public Domain)",
			WordCount:   len(strings.Fields(opening)),
			Description: "6-beat fast opening scene at Laburnam Villa (Mr. White, Mrs. White, Herbert) for quick L4 end-to-end tests.",
			BookText:    opening,
		},
		{
			ID:          "monkeys-paw-full",
			Title:       "The Monkey's Paw (Full 3-Part Story)",
			Author:      "W. W. Jacobs (1902, Public Domain)",
			WordCount:   len(strings.Fields(full)),
			Description: "Complete 3-part classic horror short story (~3,950 words, Part I / II / III) for full multi-chapter book-to-video runs.",
			BookText:    full,
		},
	}
}

func extractOpeningBeats(full string, count int) string {
	blocks := strings.Split(strings.ReplaceAll(full, "\r\n", "\n"), "\n\n")
	var kept []string
	beats := 0
	for _, b := range blocks {
		clean := strings.TrimSpace(b)
		if clean == "" {
			continue
		}
		kept = append(kept, clean)
		if !isChapterHeading(clean) {
			beats++
			if beats >= count {
				break
			}
		}
	}
	return strings.Join(kept, "\n\n")
}
