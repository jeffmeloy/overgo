package webuilane

import (
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// Refactor is what the page's refactor removes, counted over the client's scripts and its stylesheet (page-parts/census):
// each is a way one thing is done in many places, and each step of the refactor lowers one. The counts are read from
// the scripts' tokens, as the review's are, so a word in a string or a comment is never taken for code.
type Refactor struct {
	// HandBuiltControls are the el("input"), el("select") and el("textarea") calls outside the parts file: a control
	// whose label, help, error and width are decided where it is built.
	HandBuiltControls int `json:"hand_built_controls"`
	// TypedButtons are the el("button") calls outside the parts file: a button whose look is typed where it is built.
	TypedButtons int `json:"typed_buttons"`
	// FalseHeadings are the strings that give an element the section-title class: a heading that is no heading element.
	FalseHeadings int `json:"false_headings"`
	// IntervalTimers are the setInterval calls: something the page asks again and again.
	IntervalTimers int `json:"interval_timers"`
	// LargestFunction is the lines of the longest function declaration.
	LargestFunction int `json:"largest_function"`
	// UnstyledClasses are the class names scripts set that the stylesheet does not name.
	UnstyledClasses int `json:"unstyled_classes"`
	// UnusedClasses are the classes the stylesheet names that no script and no page text holds.
	UnusedClasses int `json:"unused_classes"`
}

// partsFile is the script that holds the parts every tab is built from, where a control and a button are built once.
const partsFile = "parts.js"

// headingClass is the class a script gives an element that stands as a section's heading.
const headingClass = "section-title"

// classSetters are the classList methods that name a class.
var classSetters = []string{"add", "remove", "toggle", "contains"}

// classStart is a string a script joins a name's end to as it runs: "owner-" and a number.
var classStart = regexp.MustCompile(`^[a-z][a-z0-9-]*-$`)

// scriptCensus is one script's part of the refactor's counts, the class names it sets, and the strings it begins a
// class name with.
func scriptCensus(name, source string) (Refactor, []string, []string) {
	var code []jsToken
	for _, token := range tokenizeJS(source) {
		if token.kind != jsComment {
			code = append(code, token)
		}
	}
	var counted Refactor
	var classes, starts []string
	// The parts' file and the builder's are where a button and a control are made.
	outsideParts := path.Base(name) != partsFile && path.Base(name) != formsFile
	for index, token := range code {
		switch {
		case token.is(jsIdentifier, "el") && next(code, index, "(") && index+2 < len(code) && code[index+2].kind == jsString && outsideParts:
			switch element := code[index+2].value(); {
			case slices.Contains(formControls, element):
				counted.HandBuiltControls++
			case element == "button":
				counted.TypedButtons++
			}
		case token.is(jsIdentifier, "setInterval") && next(code, index, "("):
			counted.IntervalTimers++
		case token.is(jsIdentifier, "function") && index+2 < len(code) && code[index+1].kind == jsIdentifier && code[index+2].is(jsPunctuator, "("):
			body := closing(code, index+2) + 1
			if body < len(code) && code[body].is(jsPunctuator, "{") {
				counted.LargestFunction = max(counted.LargestFunction, code[closing(code, body)].line-token.line+1)
			}
		case token.is(jsIdentifier, "class") && index+2 < len(code) && code[index+1].is(jsPunctuator, ":") && code[index+2].kind == jsString:
			classes = append(classes, strings.Fields(code[index+2].value())...)
			// The last word of a class string that ends in a hyphen is a name's start too ("tok token-" and a kind).
			if words := strings.Fields(code[index+2].value()); len(words) > 0 && classStart.MatchString(words[len(words)-1]) {
				starts = append(starts, words[len(words)-1])
			}
		case token.is(jsIdentifier, "classList") && index+4 < len(code) && code[index+1].is(jsPunctuator, ".") &&
			slices.Contains(classSetters, code[index+2].text) && code[index+3].is(jsPunctuator, "(") && code[index+4].kind == jsString:
			classes = append(classes, strings.Fields(code[index+4].value())...)
		}
		// The parts' file is where the heading part gives a heading element the class.
		if outsideParts && token.kind == jsString && slices.Contains(strings.Fields(token.value()), headingClass) {
			counted.FalseHeadings++
		}
		if token.kind == jsString && classStart.MatchString(token.value()) {
			starts = append(starts, token.value())
		}
	}
	return counted, classes, starts
}

// classSelector finds each class a selector names.
var classSelector = regexp.MustCompile(`\.([A-Za-z][A-Za-z0-9_-]*)`)

// stylesheetClasses are the classes the stylesheet's selectors name, at any nesting.
func stylesheetClasses(rules []cssRule) []string {
	var named []string
	cssRule{rules: rules}.walk(func(rule cssRule) {
		for _, match := range classSelector.FindAllStringSubmatch(rule.prelude, -1) {
			if !slices.Contains(named, match[1]) {
				named = append(named, match[1])
			}
		}
	})
	return named
}

// classCensus counts the classes scripts set that the stylesheet does not name, and the classes the stylesheet names
// that nothing holds. A name a script ends in a hyphen is the start of names it finishes as it runs ("token-" and a
// kind), so it is styled where the stylesheet names one that begins with it, and it holds each of those. A class the
// stylesheet names is held where any script or the page's text has it as a word, or a script holds its start.
func classCensus(set, starts, styled []string, text string) (unstyled, unused []string) {
	for _, name := range set {
		prefixed := classStart.MatchString(name) && slices.ContainsFunc(styled, func(class string) bool { return strings.HasPrefix(class, name) })
		if !prefixed && !slices.Contains(styled, name) && !slices.Contains(unstyled, name) {
			unstyled = append(unstyled, name)
		}
	}
	for _, class := range styled {
		held := regexp.MustCompile(`(^|[^A-Za-z0-9_-])`+regexp.QuoteMeta(class)+`($|[^A-Za-z0-9_-])`).MatchString(text) ||
			slices.ContainsFunc(starts, func(start string) bool { return strings.HasPrefix(class, start) })
		if !held {
			unused = append(unused, class)
		}
	}
	slices.Sort(unstyled)
	slices.Sort(unused)
	return unstyled, unused
}

// refactorCensus computes the seven web-page refactor counts over the given
// client scripts, stylesheet rules, and index HTML.
func refactorCensus(scripts map[string]string, rules []cssRule, indexHTML []byte) (Refactor, []string, []string) {
	var counted Refactor
	var set, starts []string
	var text strings.Builder
	for name, source := range scripts {
		measured, classes, begun := scriptCensus(name, source)
		counted.HandBuiltControls += measured.HandBuiltControls
		counted.TypedButtons += measured.TypedButtons
		counted.FalseHeadings += measured.FalseHeadings
		counted.IntervalTimers += measured.IntervalTimers
		counted.LargestFunction = max(counted.LargestFunction, measured.LargestFunction)
		set, starts = append(set, classes...), append(starts, begun...)
		text.WriteString(source)
		text.WriteByte('\n')
	}
	text.Write(indexHTML)
	unstyled, unused := classCensus(set, starts, stylesheetClasses(rules), text.String())
	counted.UnstyledClasses, counted.UnusedClasses = len(unstyled), len(unused)
	return counted, unstyled, unused
}

// refactorMetric compares one named refactor count against its baseline.
type refactorMetric struct {
	name          string
	current, base int
}

func compareRefactor(current, base Refactor) []refactorMetric {
	return []refactorMetric{
		{"controls built by hand", current.HandBuiltControls, base.HandBuiltControls},
		{"buttons typed by hand", current.TypedButtons, base.TypedButtons},
		{"headings that are no heading element", current.FalseHeadings, base.FalseHeadings},
		{"interval timers", current.IntervalTimers, base.IntervalTimers},
		{"lines of the longest function", current.LargestFunction, base.LargestFunction},
		{"classes the stylesheet does not name", current.UnstyledClasses, base.UnstyledClasses},
		{"classes nothing holds", current.UnusedClasses, base.UnusedClasses},
	}
}

// headWebUIRefactor computes the seven refactor counts at HEAD for the repo at
// root, returning ok=false when HEAD or git is unavailable.
func headWebUIRefactor(root string) (Refactor, bool) {
	webuiRel := path.Dir(StylesheetPath)
	listed, err := exec.Command("git", "-C", root, "ls-tree", "-r", "--name-only", "HEAD", "--", webuiRel).Output()
	if err != nil {
		return Refactor{}, false
	}
	scripts := map[string]string{}
	var cssBytes, htmlBytes []byte
	for rel := range strings.Lines(string(listed)) {
		rel = strings.TrimSpace(rel)
		if rel == "" {
			continue
		}
		raw, showErr := exec.Command("git", "-C", root, "show", "HEAD:"+rel).Output()
		if showErr != nil {
			continue
		}
		switch {
		case rel == StylesheetPath:
			cssBytes = raw
		case rel == path.Join(webuiRel, "index.html"):
			htmlBytes = raw
		case strings.HasSuffix(rel, ".js"):
			scripts[strings.TrimPrefix(rel, webuiRel+"/")] = string(raw)
		}
	}
	if len(cssBytes) == 0 && len(scripts) == 0 {
		return Refactor{}, false
	}
	counted, _, _ := refactorCensus(scripts, parseCSS(string(cssBytes)), htmlBytes)
	return counted, true
}

// webUIChanged reports whether any file under internal/server/webui changed
// relative to HEAD.
func webUIChanged(root string) bool {
	webuiRel := path.Dir(StylesheetPath)
	diffOut, err := exec.Command("git", "-C", root, "diff", "--name-only", "HEAD", "--", webuiRel).Output()
	if err == nil && strings.TrimSpace(string(diffOut)) != "" {
		return true
	}
	statusOut, err := exec.Command("git", "-C", root, "status", "--porcelain=v1", "--", webuiRel).Output()
	return err == nil && strings.TrimSpace(string(statusOut)) != ""
}

// TestWebUIReviewCountsWhatTheRefactorRemoves logs the whole-tree counts of
// what the web-page refactor removes without failing on pre-existing code, and
// refuses any change to internal/server/webui that increases one of the seven
// counts above HEAD.
func TestWebUIReviewCountsWhatTheRefactorRemoves(t *testing.T) {
	t.Parallel()
	page := testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(path.Dir(StylesheetPath)), "index.html")))(t)
	counted, unstyled, unused := refactorCensus(clientJavaScript(t), stylesheetRules(t), page)
	t.Logf("%swebui_refactor=controls:%d/buttons:%d/headings:%d/timers:%d/longest_fn:%d/unstyled:%d/unused:%d",
		testevidence.ShapeCountPrefix,
		counted.HandBuiltControls, counted.TypedButtons, counted.FalseHeadings,
		counted.IntervalTimers, counted.LargestFunction, counted.UnstyledClasses, counted.UnusedClasses)
	t.Logf("refactor census: %+v; unstyled %q; unused %q", counted, unstyled, unused)
	root := filepath.Join("..", "..")
	if !webUIChanged(root) {
		return
	}
	baseline, ok := headWebUIRefactor(root)
	if !ok {
		return
	}
	for _, check := range compareRefactor(counted, baseline) {
		if check.current > check.base {
			t.Errorf("%s grew from %d at HEAD to %d", check.name, check.base, check.current)
		}
	}
}

// TestShapeChecksJudgeTheLinesAChangeAdds verifies that the web-page refactor
// census holds no stored ceilings, allows pre-existing counts unchanged, and
// flags any new hand-built control, timer, or unstyled class added by a change.
func TestShapeChecksJudgeTheLinesAChangeAdds(t *testing.T) {
	t.Parallel()
	baseCSS := parseCSS(".kept { color: red; }\n")
	baseHTML := []byte(`<div class="kept"></div>`)
	baseScripts := map[string]string{
		"tab.js": `function render() { const a = el("input"); setInterval(tick, 1000); return el("div", { class: "kept" }); }`,
	}
	base, _, _ := refactorCensus(baseScripts, baseCSS, baseHTML)
	if base.HandBuiltControls != 1 || base.IntervalTimers != 1 {
		t.Fatalf("baseline census = %+v, want 1 hand-built control and 1 interval timer", base)
	}
	// Pre-existing instances without growth produce no regressions.
	for _, metric := range compareRefactor(base, base) {
		if metric.current > metric.base {
			t.Errorf("unchanged baseline flagged %s (%d > %d)", metric.name, metric.current, metric.base)
		}
	}
	// Adding a new hand-built control, timer, and unstyled class is refused.
	grownScripts := map[string]string{
		"tab.js": baseScripts["tab.js"] + "\n" + `function extra() { el("select"); setInterval(poll, 500); return el("span", { class: "missing-style" }); }`,
	}
	grown, _, _ := refactorCensus(grownScripts, baseCSS, baseHTML)
	var grew []string
	for _, metric := range compareRefactor(grown, base) {
		if metric.current > metric.base {
			grew = append(grew, fmt.Sprintf("%s:%d>%d", metric.name, metric.current, metric.base))
		}
	}
	if len(grew) < 3 {
		t.Fatalf("expected >=3 grown metrics for added control/timer/unstyled class, got %v", grew)
	}
}
