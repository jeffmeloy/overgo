package curation

import (
	"cmp"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode"

	"github.com/dlclark/regexp2/v2"

	"overgo/internal/dataset"
)

// The reference's clean stage (combine_sharegpt clean/engine.py, clean/registry.py, analysis/segment.py and
// analysis/sentences.py): the rule registry applied to each text turn to a fixed point, prose-only rules never touching
// a protected span. Texts are handled as code points, as
// the reference's are, so offsets, the removed counts and the 80-character flag details agree.

// The segment kinds (segment.py): prose and the protected spans.
const (
	segmentProse = "prose"
	segmentFence = "fence"
	segmentCode  = "code"
	segmentTag   = "tag"
	segmentJSON  = "json"
	segmentMath  = "math"
)

// textSegment is a contiguous span of a text; the segments cover it.
type textSegment struct {
	kind       string
	start, end int
}

// pythonWord is Python's \w for one character: alphanumeric or the underscore.
func pythonWord(character rune) bool {
	return character == '_' || unicode.IsLetter(character) || unicode.IsNumber(character)
}

// lineStart says whether at begins a line: the text's start or just after a newline.
func lineStart(text []rune, at int) bool {
	return at == 0 || text[at-1] == '\n'
}

// lineEnd is the index of the newline ending the line at at, or the text's end.
func lineEnd(text []rune, at int) int {
	for at < len(text) && text[at] != '\n' {
		at++
	}
	return at
}

// segmentText splits text into prose and protected spans (segment.py segment).
func segmentText(text []rune) []textSegment {
	var segments []textSegment
	position := 0
	for _, fence := range fences(text) {
		segments = proseAndInline(text, position, fence[0], segments)
		segments = append(segments, textSegment{segmentFence, fence[0], fence[1]})
		position = fence[1]
	}
	return proseAndInline(text, position, len(text), segments)
}

// fenceOpen matches a fence's opening line at a line start: at most three spaces, then three or more backticks or
// tildes; it returns the marker's character, its run length and the line's end.
func fenceOpen(text []rune, at int) (rune, int, int, bool) {
	spaces := 0
	for spaces < 3 && at+spaces < len(text) && text[at+spaces] == ' ' {
		spaces++
	}
	marker := at + spaces
	if marker >= len(text) || text[marker] != '`' && text[marker] != '~' {
		return 0, 0, 0, false
	}
	run := marker
	for run < len(text) && text[run] == text[marker] {
		run++
	}
	return text[marker], run - marker, lineEnd(text, run), run-marker >= 3
}

// fences are the fenced code blocks: an opening line through the first closing line of at least as many of its
// character and nothing else but spaces, without the newline after it; an unclosed fence runs to the end.
func fences(text []rune) [][2]int {
	var found [][2]int
	for at := 0; at <= len(text); at++ {
		if !lineStart(text, at) || at == len(text) {
			continue
		}
		character, width, end, opened := fenceOpen(text, at)
		if !opened {
			continue
		}
		after := min(end+1, len(text))
		closed := -1
		for line := after; line < len(text) && closed < 0; line = lineEnd(text, line) + 1 {
			spaces := 0
			for spaces < 3 && line+spaces < len(text) && text[line+spaces] == ' ' {
				spaces++
			}
			run := line + spaces
			for run < len(text) && text[run] == character {
				run++
			}
			rest := run
			for rest < len(text) && text[rest] == ' ' {
				rest++
			}
			if run-line-spaces >= width && (rest == len(text) || text[rest] == '\n') {
				closed = rest
			}
		}
		if closed < 0 {
			return append(found, [2]int{at, len(text)})
		}
		found = append(found, [2]int{at, closed})
		at = closed
	}
	return found
}

func proseAndInline(text []rune, start, end int, segments []textSegment) []textSegment {
	position := start
	for cursor := start; cursor < end; cursor++ {
		if !strings.ContainsRune("`<{[$\\", text[cursor]) {
			continue
		}
		kind, spanEnd, protected := protectedAt(text, cursor, end)
		if !protected {
			continue
		}
		if cursor > position {
			segments = append(segments, textSegment{segmentProse, position, cursor})
		}
		segments = append(segments, textSegment{kind, cursor, spanEnd})
		position, cursor = spanEnd, spanEnd-1
	}
	if end > position {
		segments = append(segments, textSegment{segmentProse, position, end})
	}
	return segments
}

// findRunes is the index of needle in text[from:end], or -1.
func findRunes(text []rune, needle string, from, end int) int {
	want := []rune(needle)
	for at := from; at+len(want) <= end; at++ {
		if slices.Equal(text[at:at+len(want)], want) {
			return at
		}
	}
	return -1
}

func hasRunes(text []rune, at int, prefix string) bool {
	want := []rune(prefix)
	return at+len(want) <= len(text) && slices.Equal(text[at:at+len(want)], want)
}

// protectedAt is the protected span starting at at, if one does (segment.py _protected_at).
func protectedAt(text []rune, at, end int) (string, int, bool) {
	switch text[at] {
	case '$':
		if hasRunes(text, at, "$$") {
			closing := findRunes(text, "$$", at+2, end)
			return segmentMath, closing + 2, closing > at+2
		}
		return inlineMath(text, at, end)
	case '\\':
		if environment, after, begun := beginEnvironment(text, at, end); begun {
			closing := findRunes(text, `\end{`+environment+"}", after, end)
			return segmentMath, closing + len([]rune(environment)) + 6, closing >= 0
		}
		pair := map[string]string{`\(`: `\)`, `\[`: `\]`}[string(text[at:min(at+2, len(text))])]
		if pair == "" {
			return "", 0, false
		}
		closing := findRunes(text, pair, at+2, end)
		return segmentMath, closing + 2, closing >= 0
	case '`':
		run := at
		for run < end && text[run] == '`' {
			run++
		}
		width := run - at
		for candidate := run; candidate+width <= end; candidate++ {
			if text[candidate-1] != '`' && slices.Equal(text[candidate:candidate+width], text[at:run]) && (candidate+width == end || text[candidate+width] != '`') {
				return segmentCode, candidate + width, true
			}
		}
		return "", 0, false
	case '<':
		name, after, opened := tagAt(text, at, end, "")
		if !opened || name == "s" {
			return "", 0, false
		}
		depth := 1
		for candidate := after; candidate < end; candidate++ {
			if text[candidate] != '<' {
				continue
			}
			closing := candidate+1 < end && text[candidate+1] == '/'
			from := candidate
			if closing {
				from++
			}
			if _, tagEnd, matched := tagAt(text, from, end, name); matched {
				depth += map[bool]int{true: -1, false: 1}[closing]
				if depth == 0 {
					return segmentTag, tagEnd, true
				}
				candidate = tagEnd - 1
			}
		}
		return "", 0, false
	}
	stop, parsed := jsonValueEnd(text, at)
	return segmentJSON, stop, parsed && stop <= end
}

// inlineMath is $...$ on one line: the opening $ followed by a non-space, the closing $ following a non-space and not
// followed by a digit.
func inlineMath(text []rune, at, end int) (string, int, bool) {
	if at+1 >= end || dataset.PythonIsSpace(text[at+1]) {
		return "", 0, false
	}
	closing := at + 1
	for closing < end && text[closing] != '$' && text[closing] != '\n' {
		closing++
	}
	if closing >= end || text[closing] != '$' || dataset.PythonIsSpace(text[closing-1]) || closing+1 < end && unicode.IsDigit(text[closing+1]) {
		return "", 0, false
	}
	return segmentMath, closing + 1, true
}

// beginEnvironment matches \begin{name} at at, name being 1 to 20 of [A-Za-z*].
func beginEnvironment(text []rune, at, end int) (string, int, bool) {
	if !hasRunes(text[:end], at, `\begin{`) {
		return "", 0, false
	}
	start := at + len(`\begin{`)
	name := start
	for name < end && name-start < 20 && (text[name] == '*' || text[name] < unicode.MaxASCII && unicode.IsLetter(text[name])) {
		name++
	}
	if name == start || name >= end || text[name] != '}' {
		return "", 0, false
	}
	return string(text[start:name]), name + 1, true
}

// tagAt matches a tag at at, the '<' (or the '/' of a closing tag): a name of an ASCII letter and up to 40 of
// [A-Za-z0-9_:-], or exactly want when it is given, then '>' or white space, up to 500 characters other than '<' and
// '>', and '>'.
func tagAt(text []rune, at, end int, want string) (string, int, bool) {
	start := at + 1
	name := start
	asciiName := func(character rune) bool {
		return character < unicode.MaxASCII && (unicode.IsLetter(character) || unicode.IsDigit(character) || strings.ContainsRune("_:-", character))
	}
	if want != "" {
		if !hasRunes(text[:end], start, want) {
			return "", 0, false
		}
		name += len([]rune(want))
	} else {
		if start >= end || !(text[start] < unicode.MaxASCII && unicode.IsLetter(text[start])) {
			return "", 0, false
		}
		for name++; name < end && name-start <= 40 && asciiName(text[name]); name++ {
		}
	}
	switch {
	case name >= end:
		return "", 0, false
	case text[name] == '>':
		return string(text[start:name]), name + 1, true
	case !dataset.PythonIsSpace(text[name]):
		return "", 0, false
	}
	for close := name + 1; close < end && close-name-1 <= 500; close++ {
		switch text[close] {
		case '>':
			return string(text[start:name]), close + 1, true
		case '<':
			return "", 0, false
		}
	}
	return "", 0, false
}

// jsonValueEnd is the end of the JSON value starting at at, as Python's json.JSONDecoder.raw_decode reads it: NaN,
// Infinity and -Infinity included, no control character inside a string, ASCII digits.
func jsonValueEnd(text []rune, at int) (int, bool) {
	space := func(at int) int {
		for at < len(text) && strings.ContainsRune(" \t\n\r", text[at]) {
			at++
		}
		return at
	}
	var value func(at int) (int, bool)
	digits := func(at int) int {
		for at < len(text) && text[at] >= '0' && text[at] <= '9' {
			at++
		}
		return at
	}
	str := func(at int) (int, bool) {
		for at++; at < len(text); at++ {
			switch {
			case text[at] == '"':
				return at + 1, true
			case text[at] < ' ':
				return 0, false
			case text[at] == '\\':
				at++
				if at >= len(text) {
					return 0, false
				}
				if text[at] == 'u' {
					if at+5 > len(text) {
						return 0, false
					}
					if !hexOfCase(string(text[at+1:at+5]), "0123456789abcdefABCDEF") {
						return 0, false
					}
					at += 4
				} else if !strings.ContainsRune(`"\/bfnrt`, text[at]) {
					return 0, false
				}
			}
		}
		return 0, false
	}
	value = func(at int) (int, bool) {
		if at >= len(text) {
			return 0, false
		}
		for _, constant := range []string{"null", "true", "false", "NaN", "Infinity", "-Infinity"} {
			if hasRunes(text, at, constant) {
				return at + len(constant), true
			}
		}
		switch character := text[at]; {
		case character == '"':
			return str(at)
		case character == '{' || character == '[':
			closing := map[rune]rune{'{': '}', '[': ']'}[character]
			at = space(at + 1)
			if at < len(text) && text[at] == closing {
				return at + 1, true
			}
			for {
				if character == '{' {
					if at >= len(text) || text[at] != '"' {
						return 0, false
					}
					next, ok := str(at)
					if at = space(next); !ok || at >= len(text) || text[at] != ':' {
						return 0, false
					}
					at = space(at + 1)
				}
				next, ok := value(at)
				if !ok {
					return 0, false
				}
				if at = space(next); at < len(text) && text[at] == closing {
					return at + 1, true
				}
				if at >= len(text) || text[at] != ',' {
					return 0, false
				}
				at = space(at + 1)
			}
		case character == '-' || character >= '0' && character <= '9':
			integer := at
			if character == '-' {
				integer++
			}
			end := digits(integer)
			if end == integer {
				return 0, false
			}
			if text[integer] == '0' {
				end = integer + 1
			}
			if end+1 < len(text) && text[end] == '.' && digits(end+1) > end+1 {
				end = digits(end + 1)
			}
			if end < len(text) && (text[end] == 'e' || text[end] == 'E') {
				exponent := end + 1
				if exponent < len(text) && (text[exponent] == '+' || text[exponent] == '-') {
					exponent++
				}
				if digits(exponent) > exponent {
					end = digits(exponent)
				}
			}
			return end, true
		}
		return 0, false
	}
	return value(at)
}

// textSentence is a sentence's span; a fenced code block is a unit of its own, a block.
type textSentence struct {
	start, end int
	block      bool
}

// sentenceAbbreviations are the words a "." does not end a sentence after (sentences.py ABBREVIATIONS).
var sentenceAbbreviations = strings.Fields("mr mrs ms dr prof sr jr st vs etc e.g i.e inc ltd co corp no nos fig figs approx cf al ca dept est vol pp ed eds jan feb mar apr jun jul aug sep sept oct nov dec")

// splitSentences cuts text at paragraph breaks, list items and terminal punctuation in prose (sentences.py sentences).
func splitSentences(text []rune) []textSentence {
	segments := segmentText(text)
	prose := make([]bool, len(text))
	cuts := map[int]bool{}
	fenceSpans := map[[2]int]bool{}
	for _, segment := range segments {
		switch segment.kind {
		case segmentProse:
			for at := segment.start; at < segment.end; at++ {
				prose[at] = true
			}
		case segmentFence:
			cuts[segment.start], cuts[segment.end] = true, true
			fenceSpans[[2]int{segment.start, segment.end}] = true
		}
	}
	isAny := func(set string) func(int) bool {
		return func(at int) bool { return at < len(text) && strings.ContainsRune(set, text[at]) }
	}
	skip := func(at int, in func(int) bool) int {
		for in(at) {
			at++
		}
		return at
	}
	spaceTab, spaceTabNewline := isAny(" \t"), isAny(" \t\n")
	for at := 0; at < len(text); at++ {
		if text[at] != '\n' {
			continue
		}
		if second := skip(at+1, spaceTab); second < len(text) && text[second] == '\n' {
			end := skip(second+1, spaceTabNewline)
			if prose[at] {
				cuts[end] = true
			}
			at = end - 1
		}
	}
	for at := range text {
		if text[at] == '\n' && prose[at] && listItemAfter(text, at+1) {
			cuts[at+1] = true
		}
	}
	for at := 0; at < len(text); {
		end, cjk, matched := terminalAt(text, at)
		if !matched {
			at++
			continue
		}
		if prose[at] && end < len(text) {
			next := text[end]
			opens := unicode.IsUpper(next) || unicode.Is(unicode.Other_Uppercase, next) || unicode.IsDigit(next) || strings.ContainsRune("\"'“‘([`<{", next)
			if (cjk || opens) && !blocksBoundary(text, at) {
				cuts[end] = true
			}
		}
		at = end
	}
	edges := slices.DeleteFunc(slices.Sorted(maps.Keys(cuts)), func(cut int) bool { return cut <= 0 || cut >= len(text) })
	var out []textSentence
	start := 0
	for _, end := range append(edges, len(text)) {
		if end > start {
			out = append(out, textSentence{start, end, fenceSpans[[2]int{start, end}]})
			start = end
		}
	}
	return out
}

// listItemAfter says a list item starts at at: spaces or tabs, then "-", "*", "+", "•" or one to three digits and "."
// or ")", then a space or tab.
func listItemAfter(text []rune, at int) bool {
	for at < len(text) && (text[at] == ' ' || text[at] == '\t') {
		at++
	}
	if at < len(text) && strings.ContainsRune("-*+•", text[at]) {
		at++
	} else {
		digits := at
		for digits < len(text) && digits-at < 3 && unicode.IsDigit(text[digits]) {
			digits++
		}
		if digits == at || digits >= len(text) || !strings.ContainsRune(".)", text[digits]) {
			return false
		}
		at = digits + 1
	}
	return at < len(text) && (text[at] == ' ' || text[at] == '\t')
}

// terminalAt matches terminal punctuation at at: [.!?]+, closing quotes or brackets, and white space; or [。！？]+,
// closers and optional white space.
func terminalAt(text []rune, at int) (int, bool, bool) {
	run := func(at int, set string) int {
		for at < len(text) && strings.ContainsRune(set, text[at]) {
			at++
		}
		return at
	}
	if end := run(at, ".!?"); end > at {
		end = run(end, "\"'”’)]")
		spaced := run(end, " \t\n")
		return spaced, false, spaced > end
	}
	if end := run(at, "。！？"); end > at {
		return run(run(end, "\"'”’)]」』"), " \t\n"), true, true
	}
	return 0, false, false
}

// blocksBoundary says the "." at punct ends an abbreviation, a single capital initial or a list number leading its line.
func blocksBoundary(text []rune, punct int) bool {
	if text[punct] != '.' {
		return false
	}
	start := punct
	for start > 0 && (unicode.IsLetter(text[start-1]) || unicode.IsNumber(text[start-1]) || text[start-1] == '.') {
		start--
	}
	word := string(text[start:punct])
	lower := strings.ToLower(word)
	switch {
	case word == "":
		return false
	case slices.Contains(sentenceAbbreviations, strings.TrimRight(lower, ".")) || slices.Contains(sentenceAbbreviations, lower):
		return true
	case punct-start == 1 && (unicode.IsUpper(text[start]) || unicode.Is(unicode.Other_Uppercase, text[start])):
		return true
	case strings.IndexFunc(word, func(character rune) bool { return !unicode.IsDigit(character) }) < 0:
		lineBegin := start
		for lineBegin > 0 && text[lineBegin-1] != '\n' {
			lineBegin--
		}
		return dataset.PythonStrip(string(text[lineBegin:start])) == ""
	}
	return false
}

// cleanRule is one registry rule (registry.py Rule).
type cleanRule struct {
	id, position, action string
	roles                []string
	proseOnly, enabled   bool
	regex                *regexp2.Regexp
	literals             []string
	bounded, folded      bool
	whole                bool
	table                map[string]string
}

// cleanRegistry is the registry's rules in file order and the passes a turn is cleaned in at most before it is flagged
// clean-not-converged.
type cleanRegistry struct {
	rules  []cleanRule
	passes int
}

// referenceCleanPasses bounds the passes to a fixed point (engine.py MAX_PASSES).
const referenceCleanPasses = 8

// parseCleanRegistry reads the registry from its canonical JSON (the reference's clean/rules.yaml as parsed, whose
// SHA-256 is its clean_version), cleaning in at most passes passes.
func parseCleanRegistry(data []byte, passes int) (cleanRegistry, error) {
	var body struct {
		Rules []struct {
			ID, Position, Action string
			Roles                []string
			ProseOnly            *bool `json:"prose_only"`
			Enabled              *bool
			Match                struct {
				Regex         *string
				Phrases       []string
				Case          string
				WholeSentence bool `json:"whole_sentence"`
				Table         map[string]string
			}
		}
	}
	if err := json.Unmarshal(data, &body); err != nil {
		return cleanRegistry{}, err
	}
	registry := cleanRegistry{passes: passes}
	for _, raw := range body.Rules {
		rule := cleanRule{id: raw.ID, position: raw.Position, action: raw.Action, roles: raw.Roles,
			proseOnly: raw.ProseOnly == nil || *raw.ProseOnly, enabled: raw.Enabled == nil || *raw.Enabled}
		switch {
		case raw.Match.Regex != nil:
			compiled, err := regexp2.Compile(*raw.Match.Regex)
			if err != nil {
				return cleanRegistry{}, fmt.Errorf("rule %s: %w", raw.ID, err)
			}
			rule.regex = compiled
		case raw.Match.Phrases != nil:
			rule.literals, rule.bounded = raw.Match.Phrases, !raw.Match.WholeSentence
			rule.folded, rule.whole = raw.Match.Case == "insensitive", raw.Match.WholeSentence
		default:
			rule.literals, rule.table = slices.Collect(maps.Keys(raw.Match.Table)), raw.Match.Table
		}
		// Longest first: the alternation tries them in this order at each position.
		slices.SortStableFunc(rule.literals, func(left, right string) int {
			return len([]rune(right)) - len([]rune(left))
		})
		registry.rules = append(registry.rules, rule)
	}
	return registry, nil
}

// cleanHit is a match: its span and its replacement.
type cleanHit struct {
	start, end  int
	replacement string
}

// literalAt matches one of the rule's literals at at within end: the first, longest first, whose word boundaries hold
// (no word character before a literal opening with one, none after a literal closing with one, up to end).
func (rule *cleanRule) literalAt(text []rune, at, end int) (string, int, bool) {
	for _, literal := range rule.literals {
		want := []rune(literal)
		if at+len(want) > end {
			continue
		}
		equal := slices.Equal(text[at:at+len(want)], want)
		if rule.folded {
			equal = strings.EqualFold(string(text[at:at+len(want)]), literal)
		}
		if !equal {
			continue
		}
		if rule.bounded && pythonWord(want[0]) && at > 0 && pythonWord(text[at-1]) {
			continue
		}
		if rule.bounded && pythonWord(want[len(want)-1]) && at+len(want) < end && pythonWord(text[at+len(want)]) {
			continue
		}
		return literal, at + len(want), true
	}
	return "", 0, false
}

// matches are the rule's non-empty matches in text[start:end], left to right without overlap.
func (rule *cleanRule) matches(text []rune, start, end int) []cleanHit {
	var hits []cleanHit
	if rule.regex != nil {
		match, err := rule.regex.FindRunesMatchStartingAt(text[:end], start)
		for ; err == nil && match != nil; match, err = rule.regex.FindNextMatch(match) {
			if match.RuneLength > 0 {
				hits = append(hits, cleanHit{match.RuneIndex, match.RuneIndex + match.RuneLength, ""})
			}
		}
		return hits
	}
	for at := start; at < end; {
		literal, after, found := rule.literalAt(text, at, end)
		if !found {
			at++
			continue
		}
		hits = append(hits, cleanHit{at, after, rule.table[literal]})
		at = after
	}
	return hits
}

// fullMatch says the rule matches all of body: a whole-sentence literal equal to it, or a regex search for the rest.
func (rule *cleanRule) fullMatch(body []rune) bool {
	if rule.whole {
		literal, after, found := rule.literalAt(body, 0, len(body))
		return found && literal != "" && after == len(body)
	}
	return len(rule.matches(body, 0, len(body))) > 0
}

func (rule *cleanRule) regions(text []rune) [][2]int {
	if !rule.proseOnly {
		return [][2]int{{0, len(text)}}
	}
	var regions [][2]int
	for _, segment := range segmentText(text) {
		if segment.kind == segmentProse {
			regions = append(regions, [2]int{segment.start, segment.end})
		}
	}
	return regions
}

// hits are the rule's matches in text (engine.py _hits): in its regions, at its position.
func (rule *cleanRule) hits(text []rune) []cleanHit {
	regions := rule.regions(text)
	if rule.position == "first-sentence" || rule.position == "last-sentence" {
		var units []textSentence
		for _, sentence := range splitSentences(text) {
			if !sentence.block && dataset.PythonStrip(string(text[sentence.start:sentence.end])) != "" {
				units = append(units, sentence)
			}
		}
		if len(units) == 0 {
			return nil
		}
		unit := units[0]
		if rule.position == "last-sentence" {
			unit = units[len(units)-1]
		}
		bodyStart, bodyEnd := unit.start, unit.end
		for bodyStart < bodyEnd && dataset.PythonIsSpace(text[bodyStart]) {
			bodyStart++
		}
		for bodyEnd > bodyStart && dataset.PythonIsSpace(text[bodyEnd-1]) {
			bodyEnd--
		}
		inside := slices.ContainsFunc(regions, func(region [2]int) bool { return region[0] <= bodyStart && bodyEnd <= region[1] })
		if !rule.fullMatch(slices.Clone(text[bodyStart:bodyEnd])) || !inside {
			return nil
		}
		return []cleanHit{{unit.start, unit.end, ""}}
	}
	var hits []cleanHit
	for _, region := range regions {
		hits = append(hits, rule.matches(text, region[0], region[1])...)
	}
	if rule.position == "edge" {
		first, last := 0, len(text)
		for first < len(text) && dataset.PythonIsSpace(text[first]) {
			first++
		}
		for last > 0 && dataset.PythonIsSpace(text[last-1]) {
			last--
		}
		hits = slices.DeleteFunc(hits, func(hit cleanHit) bool { return hit.start != first && hit.end != last })
	}
	return hits
}

// applyHits replaces each hit, in order, skipping one that overlaps an earlier.
func applyHits(text []rune, hits []cleanHit) []rune {
	ordered := slices.SortedFunc(slices.Values(hits), func(left, right cleanHit) int {
		return cmp.Or(cmp.Compare(left.start, right.start), cmp.Compare(left.end, right.end), strings.Compare(left.replacement, right.replacement))
	})
	var out []rune
	position := 0
	for _, hit := range ordered {
		if hit.start < position {
			continue
		}
		out = append(append(out, text[position:hit.start]...), []rune(hit.replacement)...)
		position = hit.end
	}
	return append(out, text[position:]...)
}

// cleanFlagDetailRunes bounds a flag's detail, the stripped first match (engine.py [:80]).
const cleanFlagDetailRunes = 80

// cleanEvent is one rule's work on one turn: the code points it removed and its hits.
type cleanEvent struct {
	turn          int
	rule, action  string
	removed, hits int
}

// cleanFlag is a flag on one turn with its detail.
type cleanFlag struct {
	flag   string
	turn   int
	detail string
}

// cleanTurns cleans each text turn's text with the enabled rules of its role, to a fixed point (engine.py clean_turns).
func (registry cleanRegistry) cleanTurns(turns []dataset.ReferenceTurn) ([]dataset.ReferenceTurn, []cleanEvent, []cleanFlag) {
	cleaned := slices.Clone(turns)
	var events []cleanEvent
	var flags []cleanFlag
	for index := range cleaned {
		turn := &cleaned[index]
		if turn.Kind != dataset.TurnText {
			continue
		}
		text := []rune(turn.Text)
		counted := map[[2]string]*[2]int{}
		flagged := map[string]string{}
		count := func(rule cleanRule) *[2]int {
			key := [2]string{rule.id, rule.action}
			if counted[key] == nil {
				counted[key] = &[2]int{}
			}
			return counted[key]
		}
		flag := func(name, detail string) {
			if _, set := flagged[name]; !set {
				flagged[name] = detail
			}
		}
		converged := false
		for range registry.passes {
			changed := false
			for _, rule := range registry.rules {
				if !rule.enabled || !slices.Contains(rule.roles, turn.Role) {
					continue
				}
				hits := rule.hits(text)
				if len(hits) == 0 {
					continue
				}
				if rule.action == "flag" || rule.action == "reject" {
					flag(rule.id, dataset.TruncateRunes(dataset.PythonStrip(string(text[hits[0].start:hits[0].end])), cleanFlagDetailRunes))
					if rule.action == "reject" {
						flag("rejected", rule.id)
					}
					count(rule)[1] = len(hits)
					continue
				}
				if rule.action == "truncate" {
					first := slices.MinFunc(hits, func(left, right cleanHit) int { return cmp.Compare(left.start, right.start) })
					hits = []cleanHit{{first.start, len(text), ""}}
				}
				next := applyHits(text, hits)
				trimmed := dataset.PythonStrip(string(next))
				if rule.position != "any" || rule.action == "truncate" {
					next = []rune(trimmed)
				}
				if trimmed == "" {
					flag("would-empty", rule.id)
					continue
				}
				entry := count(rule)
				entry[0] += len(text) - len(next)
				entry[1] += len(hits)
				text, changed = next, true
			}
			if !changed {
				converged = true
				break
			}
		}
		if !converged {
			flag("clean-not-converged", "")
		}
		turn.Text = string(text)
		for _, key := range slices.SortedFunc(maps.Keys(counted), func(left, right [2]string) int {
			return cmp.Or(strings.Compare(left[0], right[0]), strings.Compare(left[1], right[1]))
		}) {
			events = append(events, cleanEvent{index, key[0], key[1], counted[key][0], counted[key][1]})
		}
		for _, name := range slices.Sorted(maps.Keys(flagged)) {
			flags = append(flags, cleanFlag{name, index, flagged[name]})
		}
	}
	return cleaned, events, flags
}

func hexOfCase(text string, digits string) bool {
	return strings.Trim(text, digits) == ""
}
