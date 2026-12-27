package webuilane

import (
	"slices"
	"strings"
)

// accentMarks are the rules of the stylesheet that may paint the accent, each with what the accent marks there
// (page-style/accent). The accent says one of two things: this is the action, or this is live, a thing in focus,
// chosen, running, being taken in or being dropped on. It had been read 31 times, on links, borders, chosen chips,
// figures' fills and a kind of token alike, so the one colour that should say "this is the action" or "this is
// running" said many things; a link, a chosen chip and a figure's part now take the ink and a rule.
var accentMarks = map[string]string{
	".btn": "the action: a view's one primary action is filled with it",

	".tab.active":       "chosen: the open tab's mark in the rail",
	".performance-note": "live: direction for the voice or hold under the playhead",
	".performance-sections .btn.alt[aria-pressed=true]": "chosen: the recording interval selected for direction",
	`.conversations [aria-pressed="true"]`:              "chosen: the conversation that is open",

	":focus-visible":         "focus: the ring round what the keyboard is on",
	"input, textarea":        "focus: the caret",
	"::selection":            "focus: the text selected",
	".keyfield:focus":        "focus: the key's field while it is typed in",
	".composer:focus-within": "focus: the message box while it is typed in",
	"input.text:focus, select.text:focus, textarea.text:focus": "focus: a field while it is typed in",
	".key-remember input": "focus: a box that is ticked, in the browser's own drawing",
	".ab-divide":          "focus: the divide a person drags, in the browser's own drawing",

	".dot.scan": "live: the server is being asked",
	".operation-chip.running, .operation-chip.preparing, .operation-chip.publishing": "live: an operation that runs",
	".msg .body .cursor":                   "live: a reply being written",
	`.dictate-button[aria-pressed="true"]`: "live: the microphone is listening",
	`.read-aloud[aria-pressed="true"]`:     "live: a reply is being read aloud",
	".workflow-progress":                   "live: a run's progress, in the browser's own drawing",
	".pbar-fill":                           "live: a measured share, as a bar",
	".pbar-fill.hi":                        "live: a measured share, as a bar",
	".meter-fill":                          "live: the level of the sound coming in",
	".picture-chooser.dropping":            "live: a picture is held over the slot",
	".composer.drop":                       "live: a file is held over the message box",
	".box-canvas .box":                     "live: a region a person is drawing",
}

// accentUses answers the preludes of the rules that paint the accent, at any nesting, sorted, each once: a rule
// that reads the accent token or its soft form in a declaration. The root rules that declare the tokens are not uses.
func accentUses(sheet cssRule) []string {
	var uses []string
	var walk func(rule cssRule)
	walk = func(rule cssRule) {
		for _, inner := range rule.rules {
			paints := slices.ContainsFunc(inner.declarations, func(declaration cssDeclaration) bool {
				return strings.Contains(declaration.value, "var(--acc)") || strings.Contains(declaration.value, "var(--acc-soft)")
			})
			if paints && inner.prelude != rootPrelude && !slices.Contains(uses, inner.prelude) {
				uses = append(uses, inner.prelude)
			}
			walk(inner)
		}
	}
	walk(sheet)
	slices.Sort(uses)
	return uses
}
