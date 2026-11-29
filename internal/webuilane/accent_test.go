package webuilane

import (
	"slices"
	"testing"
)

// TestTheAccentMarksOnlyThePrimaryActionAndLiveState holds the stylesheet's accent to the two things it says
// (page-style/accent): the rules that paint it are the ones named, each with what it marks there (accentMarks), the
// primary action or something live, in focus or chosen; a rule that paints it and is not named fails here, and so does
// a name no rule answers to any longer. The design document carries the same list, derived from the stylesheet.
func TestTheAccentMarksOnlyThePrimaryActionAndLiveState(t *testing.T) {
	t.Parallel()
	uses := accentUses(cssRule{rules: stylesheetRules(t)})
	for _, selector := range uses {
		if accentMarks[selector] == "" {
			t.Errorf("%s paints the accent and marks neither the primary action nor a live state: give it the ink and a rule, or name what it marks", selector)
		}
	}
	for selector := range accentMarks {
		if !slices.Contains(uses, selector) {
			t.Errorf("%s is named as painting the accent and no rule of the stylesheet does", selector)
		}
	}
	document, _ := derivedDesign(t)
	if !slices.Equal(document.Accent, uses) {
		t.Errorf("the design document's accent rules are %q; the stylesheet's are %q", document.Accent, uses)
	}
	// A link, a chosen chip and a quiet action take the ink.
	for _, rule := range stylesheetRules(t) {
		if slices.Contains([]string{"a", ".link-button", `.chip[aria-selected="true"]`, ".md a"}, rule.prelude) {
			for _, declaration := range rule.declarations {
				if declaration.property == "color" && declaration.value != "var(--ink)" {
					t.Errorf("%s is coloured %q; want the ink", rule.prelude, declaration.value)
				}
			}
		}
	}
}
