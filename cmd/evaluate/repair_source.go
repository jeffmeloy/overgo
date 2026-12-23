package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/modelapi"
)

const sourcePrompt = `Repair the production behavior described by the failing test names. Tests are hidden. Never disable tests or checks.
Assigned paths
%s
%s
%s
Turn %d of %d. Call one tool. %s`

const patchInstruction = "Inspect relevant code with repair.file or repair.symbol as needed. When ready, " + patchFormat
const patchFormat = "call repair.patch with one edits array of {path, old, new} objects. Group all related changes in one call. They apply in order and are tested together. Copy the shortest unique old text verbatim, without line numbers. Put only its replacement in new. Edits accumulate unless refused or rolled back after an incomplete build or test. Never repeat a rejected edit."

// Explicit reads outrank automatic excerpts and expire on revision.
type repairRequest struct {
	prompt, failure, instruction string
	// output is what the judge said of the current revision. It is shown, and locates nothing.
	output                       string
	turn, turns, inputBytes      int
	paths, pages, reads, history []string
	tests                        []string
	last, prior                  []modelapi.ChatMessage
	path                         string
	line                         int
}

func (q repairRequest) messages() []modelapi.ChatMessage {
	// Keep every completed tool exchange byte-stable until a revision
	// or a full window forces a new source snapshot.
	if len(q.prior) != 0 {
		return append(slices.Clone(q.prior), q.last...)
	}
	var source string
	if len(q.pages) != 0 {
		source = "Current source excerpts (path and starting line above each excerpt)\n" + strings.Join(q.pages, "\n")
	}
	if len(q.reads) > 0 {
		source += "\nEarlier reads of this revision (newest first, omit line numbers when editing)\n" + strings.Join(q.reads, "\n")
	}
	if len(q.history) > 0 {
		source += "\nAttempts so far (edits are cumulative, use current source). Do not repeat a read or check that returned this result.\n" + strings.Join(q.history, "\n")
	}
	paths := strings.Join(q.paths, "\n")
	if len(q.tests) > 0 {
		paths += "\nRead-only tests\n" + strings.Join(q.tests, "\n")
	}
	content := fmt.Sprintf(q.prompt, paths, source, q.failure+q.output, q.turn, q.turns, q.instruction)
	return append([]modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: content}}, q.last...)
}

// Resolve the location before grading. Even a deletion or a replacement
// with a common expression can then be shown at its original line.
func (q *repairRequest) focus(call modelapi.ChatToolFunction, files map[string]string) error {
	var args struct {
		Path, Old, Symbol string
		Line              int
	}
	if err := json.Unmarshal([]byte(call.Arguments), &args); err != nil {
		return err
	}
	switch call.Name {
	case "repair.file":
		q.path, q.line = args.Path, max(1, args.Line)
	case "repair.symbol", "repair.patch":
		needle := args.Symbol
		if call.Name == "repair.patch" {
			needle = args.Old
		}
		source := files[args.Path]
		if at := strings.Index(source, needle); at >= 0 {
			q.path, q.line = args.Path, 1+strings.Count(source[:at], "\n")
		}
	}
	return nil
}

// Expose only terms already present in assigned source. The names alone never
// forward a diagnostic, a hidden test location, or output written by a candidate.
func repairHints(assertion string, paths []string, files map[string]string) []string {
	var hints []string
	for _, word := range strings.FieldsFunc(assertion, func(c rune) bool {
		return !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c == '_' || c == '-' || c >= '0' && c <= '9')
	}) {
		if len(word) < 3 || slices.Contains(hints, word) || !strings.ContainsAny(word, "-_ABCDEFGHIJKLMNOPQRSTUVWXYZ") {
			continue
		}
		for _, path := range paths {
			if strings.Contains(files[path], word) && word != strings.ToUpper(word) {
				hints = append(hints, word)
				break
			}
		}
	}
	slices.Sort(hints)
	return hints
}

// Split identifier boundaries in both directions (HTTPServer and readHTTP).
func repairWords(s string) []string {
	var words []string
	upper := func(c byte) bool { return c >= 'A' && c <= 'Z' }
	for ident := range strings.FieldsFuncSeq(s, func(r rune) bool { return !(r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z') }) {
		start := 0
		for i := 1; i <= len(ident); i++ {
			if i < len(ident) && !(upper(ident[i]) && (!upper(ident[i-1]) || i+1 < len(ident) && !upper(ident[i+1]))) {
				continue
			}
			if i-start >= 3 {
				word := strings.ToLower(ident[start:i])
				if len(word) > 3 && !strings.HasSuffix(word, "ss") {
					word = strings.TrimSuffix(word, "s")
				}
				words = append(words, word)
			}
			start = i
		}
	}
	return words
}

// Rank only the assigned in-memory files. A word repeated throughout a
// file is a weaker locator than a distinctive one, and repeated mentions
// in one block count once. Match a requested page or edited line first.
func (q repairRequest) excerpts(files map[string]string) []string {
	type page struct {
		path, text string
		line       int
		hits       []string
		score      float64
	}
	var pages []page
	frequency := map[string]int{}
	for _, word := range repairWords(strings.TrimPrefix(q.failure, "failed ")) {
		frequency[word] = 0
	}
	delete(frequency, "test")
	// A readable test is ranked beside the source, so the failing one is shown without a turn spent asking.
	for _, path := range slices.Concat(q.paths, q.tests) {
		source := files[path]
		// Reserve space for four excerpts in the input window. Keep a Go
		// declaration beside its documentation where possible.
		for line := 1; source != ""; {
			size, lines := 0, 0
			for s := range strings.Lines(source) {
				next := strings.HasPrefix(s, "func ") || strings.HasPrefix(s, "//")
				if size != 0 && (size+len(s) > q.inputBytes/4 || next && strings.HasSuffix(source[:size], "\n\n")) {
					break
				}
				size += len(s)
				lines++
			}
			p := page{path: path, text: source[:size], line: line}
			if path == q.path && line <= q.line && q.line < line+lines {
				p.score = math.Inf(1)
			}
			for _, word := range repairWords(p.text) {
				if _, ok := frequency[word]; ok && !slices.Contains(p.hits, word) {
					p.hits = append(p.hits, word)
					frequency[word]++
				}
			}
			pages = append(pages, p)
			line += lines
			source = source[size:]
		}
	}
	for i, p := range pages {
		for _, word := range p.hits {
			pages[i].score += math.Log(float64(len(pages)+1) / float64(frequency[word]))
		}
	}
	slices.SortStableFunc(pages, func(a, b page) int { return cmp.Compare(b.score, a.score) })
	var excerpts []string
	// Allow a byte per input token. The native tokenizer checks the
	// full request, including tools and history, before generation.
	remaining := q.inputBytes
	for _, p := range pages {
		if len(p.text) > remaining {
			continue
		}
		excerpt := fmt.Sprintf("%s (line %d)\n%s", p.path, p.line, p.text)
		if len(excerpt) <= remaining {
			excerpts = append(excerpts, excerpt)
			remaining -= len(excerpt)
		}
	}
	return excerpts
}
