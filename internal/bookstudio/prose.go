package bookstudio

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// Book is a story as the planner reads it: chapters of paragraphs that are numbered through the whole book.
type Book struct {
	Chapters []Chapter
}

// Chapter is a chapter of a book.
type Chapter struct {
	Title      string
	Paragraphs []Paragraph
}

// Paragraph is a paragraph of a book.
type Paragraph struct {
	Number int // counted from 1
	Text   string
}

// smallPreamble is how many words may stand before the first heading and still be a title page.
const smallPreamble = 25

// A text without blank lines has a paragraph on every line.
func sourceRows(text string) (lines []string, everyLine bool) {
	lines = strings.Split(strings.TrimSpace(strings.ReplaceAll(text, "\r\n", "\n")), "\n")
	return lines, !slices.ContainsFunc(lines, func(line string) bool { return strings.TrimSpace(line) == "" })
}

// ReadBook divides a text at its headings and blank lines.
func ReadBook(text string) (Book, error) {
	lines, everyLine := sourceRows(text)
	var book Book
	var chapter Chapter
	var open []string
	number := 0
	paragraph := func() {
		if len(open) > 0 {
			number++
			chapter.Paragraphs = append(chapter.Paragraphs, Paragraph{Number: number, Text: strings.Join(open, " ")})
			open = nil
		}
	}
	end := func(headed bool) {
		paragraph()
		words := 0
		for _, p := range chapter.Paragraphs {
			words += len(strings.Fields(p.Text))
		}
		if titlePage := headed && chapter.Title == "" && words < smallPreamble; words > 0 && !titlePage {
			chapter.Title = cmp.Or(chapter.Title, fmt.Sprintf("Chapter %d", len(book.Chapters)+1))
			book.Chapters = append(book.Chapters, chapter)
		}
		chapter = Chapter{}
	}
	for _, line := range lines {
		line = strings.Join(strings.Fields(line), " ")
		if len(open) == 0 && heading.MatchString(line) {
			end(true)
			chapter.Title = strings.TrimLeft(line, "# ")
			continue
		}
		if line != "" {
			open = append(open, line)
		}
		if line == "" || everyLine {
			paragraph()
		}
	}
	end(false)
	if len(book.Chapters) == 0 {
		return Book{}, errors.New("the book has no text")
	}
	return book, nil
}

// parts batches whole paragraphs for input. A speaker introduction and
// its quotation belong in the same request, even at a batch boundary.
func (c Chapter) parts(words int) [][]Paragraph {
	var parts [][]Paragraph
	from, count := 0, 0
	for i := 0; i < len(c.Paragraphs); {
		end := i + 1
		n := len(strings.Fields(c.Paragraphs[i].Text))
		for end < len(c.Paragraphs) && introduction(c.Paragraphs, end) != "" {
			n += len(strings.Fields(c.Paragraphs[end].Text))
			end++
		}
		if i > from && count+n > words {
			parts = append(parts, c.Paragraphs[from:i])
			from, count = i, 0
		}
		count += n
		i = end
	}
	return append(parts, c.Paragraphs[from:])
}

// numbered writes paragraphs out with their numbers, and marks the ones that are notices.
func numbered(paragraphs []Paragraph) string {
	var out strings.Builder
	for _, p := range paragraphs {
		mark := ""
		if !illustration.MatchString(p.Text) && (isNotice(p.Text) || machine.MatchString(p.Text)) {
			mark = " NOTICE"
		}
		fmt.Fprintf(&out, "[%d%s] %s\n", p.Number, mark, p.Text)
	}
	return out.String()
}
