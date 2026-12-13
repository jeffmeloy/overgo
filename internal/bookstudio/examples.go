package bookstudio

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"strings"
)

//go:embed examples/the_monkeys_paw.txt
var monkeysPawFull string

//go:embed examples/monkeys_paw_full_screenplay.json
var monkeysPawFullScreenplayJSON []byte

// BuiltinScreenplan returns a bundled cinema-ready structured screenplay by ID.
func BuiltinScreenplan(id string) (*ScreenPlanResult, error) {
	switch strings.TrimSpace(id) {
	case "monkeys-paw-full-3act", "monkeys-paw-full":
		var res ScreenPlanResult
		if err := json.Unmarshal(monkeysPawFullScreenplayJSON, &res); err != nil {
			return nil, fmt.Errorf("parse bundled screenplay %q: %w", id, err)
		}
		return &res, nil
	default:
		return nil, fmt.Errorf("unknown bundled screenplay %q", id)
	}
}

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
