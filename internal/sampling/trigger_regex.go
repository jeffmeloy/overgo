package sampling

import (
	"bytes"
	"fmt"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/dlclark/regexp2/v2"
)

// regexp2 is overgo's one justified non-stdlib dep (pure Go, no cgo, leaf).
// Retained: GBNF triggers are ECMAScript for std::regex parity — lookaround +
// backreferences (tested: TestLazyGBNFECMAScriptTriggerFeatures) that stdlib
// RE2 cannot express. ReDoS bounded by backtrack cap + MatchTimeout + size/count
// limits below.

const (
	maxGBNFTriggerPatternBytes = 4096
	maxGBNFTriggerBacktrack    = 32768
	maxGBNFTriggerMatchTime    = 50 * time.Millisecond
)

type gbnfTriggerRegex struct {
	compiled *regexp2.Regexp
}

func compileGBNFTriggerRegex(source string) (*gbnfTriggerRegex, error) {
	if len(source) == 0 {
		return nil, fmt.Errorf("pattern is empty")
	}
	if len(source) > maxGBNFTriggerPatternBytes {
		return nil, fmt.Errorf(
			"pattern exceeds %d bytes",
			maxGBNFTriggerPatternBytes,
		)
	}
	compiled, err := regexp2.Compile(
		source,
		regexp2.ECMAScript|regexp2.Unicode,
		regexp2.OptionMaxBacktrackingStackSize(maxGBNFTriggerBacktrack),
	)
	if err != nil {
		return nil, err
	}
	compiled.MatchTimeout = maxGBNFTriggerMatchTime
	return &gbnfTriggerRegex{compiled: compiled}, nil
}

func (r *gbnfTriggerRegex) findStart(input []byte) (int, bool, error) {
	match, err := r.compiled.FindStringMatch(string(input))
	if err != nil {
		return 0, false, err
	}
	if match == nil {
		return 0, false, nil
	}
	start, _ := match.ByteRange()
	groups := match.Groups()
	for index := 1; index < len(groups); index++ {
		groupStart, groupLength := groups[index].ByteRange()
		if groupLength > 0 {
			return groupStart, true, nil
		}
	}
	return start, true, nil
}

// TriggerAfterBlock guards a lazy trigger with the first closing marker.
// If the block is optional, a direct answer can trigger from its start.
func TriggerAfterBlock(open, end string, optional bool, pattern string) string {
	prefix := regexp2.Escape(end)
	if optional {
		prefix = `(?:^(?!\s*` + regexp2.Escape(open) + `)|` + prefix + `)`
	}
	return prefix + `[\s\S]*?` + pattern
}

// A lazy pattern of the form END[\s\S]*?(TAG) ignores everything through
// the first END. The anchored alternative also permits a plain answer when
// the first non-space bytes aren't OPEN. Keep other regexes on regexp2.
type triggerPrefix struct{ open, end string }

func splitTriggerPrefix(pattern string) (triggerPrefix, string) {
	before, after, ok := strings.Cut(pattern, `[\s\S]*?`)
	if !ok || !strings.HasPrefix(after, "(") || !strings.HasSuffix(after, ")") {
		return triggerPrefix{}, pattern
	}
	// Only literal tags can be skipped. The initial tag must be distinct
	// from the trigger and cannot contain a second tag.
	tag := func(expr string) string {
		raw := strings.ReplaceAll(expr, `\|`, "|")
		if len(raw) < 3 || raw[0] != '<' || strings.Contains(raw[1:], "<") || !strings.Contains(raw, ">") || regexp2.Escape(raw) != expr {
			return ""
		}
		return raw
	}
	var p triggerPrefix
	if rest, optional := strings.CutPrefix(before, `(?:^(?!\s*`); optional {
		a, b, found := strings.Cut(rest, ")|")
		if !found || !strings.HasSuffix(b, ")") {
			return triggerPrefix{}, pattern
		}
		p.open = tag(a)
		if p.open == "" {
			return triggerPrefix{}, pattern
		}
		before = strings.TrimSuffix(b, ")")
	}
	p.end = tag(before)
	trigger := tag(after[1 : len(after)-1])
	if p.end == "" || trigger == "" || p.open != "" && (strings.HasPrefix(p.open, trigger) || strings.HasPrefix(p.open, p.end)) {
		return triggerPrefix{}, pattern
	}
	return p, after
}

// skip consumes the reasoning bytes once. Only the unfinished marker
// length survives across pieces, including a close and call in one token.
func (p *triggerPrefix) skip(matched *int, piece []byte) []byte {
	for i, b := range piece {
		if b == p.end[*matched] {
			*matched++
			if *matched == len(p.end) {
				p.end = ""
				*matched = 0
				return piece[i+1:]
			}
		} else {
			*matched = 0
			if b == '<' {
				*matched = 1
			}
		}
	}
	return nil
}

// opening decides whether an optional block started. Whitespace can
// precede the marker and a UTF-8 rune may straddle token pieces.
func (p *triggerPrefix) opening(buffer []byte) bool {
	head := bytes.TrimLeftFunc(buffer, unicode.IsSpace)
	if len(head) == 0 || !utf8.FullRune(head) || len(head) < len(p.open) && bytes.HasPrefix([]byte(p.open), head) {
		return false
	}
	if !bytes.HasPrefix(head, []byte(p.open)) {
		p.end = ""
	}
	p.open = ""
	return true
}
