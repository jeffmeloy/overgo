package webuilane

import (
	"os"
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

// The ceilings are each count as the page stood on 2026-11-25, before the refactor: a count may fall and never rise.
// A count that falls under its ceiling is said as testevidence.CeilingFell says it, and the commit whose tests said
// it writes the lower ceiling here itself (internal/landing lowerCeilings), so no step lowers one by hand.
const (
	handBuiltControlsCeiling = 5
	typedButtonsCeiling      = 0
	falseHeadingsCeiling     = 0
	intervalTimersCeiling    = 3
	largestFunctionCeiling   = 406
	unstyledClassesCeiling   = 37
	unusedClassesCeiling     = 3
)

// censusFile is this file from the repository's root, where a ceiling that fell is lowered.
const censusFile = "internal/webuilane/refactor_census_test.go"

// TestWebUIReviewCountsWhatTheRefactorRemoves holds the page to the refactor's counts at their measured values
// (page-parts/census): a script that builds one more control or button by hand, gives one more element the heading's
// class, starts one more interval, sets a class the stylesheet does not name, or grows the longest function fails
// here, and so does a stylesheet that names one more class nothing holds. The review's own seven measures stood at
// zero and said nothing of how many ways the page builds one thing.
func TestWebUIReviewCountsWhatTheRefactorRemoves(t *testing.T) {
	t.Parallel()
	var counted Refactor
	var set, starts []string
	var text strings.Builder
	for name, source := range clientJavaScript(t) {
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
	page := testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(path.Dir(StylesheetPath)), "index.html")))(t)
	text.Write(page)
	unstyled, unused := classCensus(set, starts, stylesheetClasses(stylesheetRules(t)), text.String())
	counted.UnstyledClasses, counted.UnusedClasses = len(unstyled), len(unused)
	for _, check := range []struct {
		name, constant string
		value, ceiling int
	}{
		{"controls built by hand", "handBuiltControlsCeiling", counted.HandBuiltControls, handBuiltControlsCeiling},
		{"buttons typed by hand", "typedButtonsCeiling", counted.TypedButtons, typedButtonsCeiling},
		{"headings that are no heading element", "falseHeadingsCeiling", counted.FalseHeadings, falseHeadingsCeiling},
		{"interval timers", "intervalTimersCeiling", counted.IntervalTimers, intervalTimersCeiling},
		{"lines of the longest function", "largestFunctionCeiling", counted.LargestFunction, largestFunctionCeiling},
		{"classes the stylesheet does not name", "unstyledClassesCeiling", counted.UnstyledClasses, unstyledClassesCeiling},
		{"classes nothing holds", "unusedClassesCeiling", counted.UnusedClasses, unusedClassesCeiling},
	} {
		if check.value > check.ceiling {
			t.Errorf("%s = %d, ceiling %d", check.name, check.value, check.ceiling)
		}
		if check.value < check.ceiling {
			t.Logf(testevidence.CeilingFell, check.constant, censusFile, check.ceiling, check.value)
		}
	}
	t.Logf("refactor census: %+v; unstyled %q; unused %q", counted, unstyled, unused)
}
