package webuilane

import (
	"path"
	"testing"
)

// formsFile is the script that holds the one builder of a form, where a control is made.
const formsFile = "forms.js"

// ownControls are the controls a script may build itself, with why: every other one is the builder's.
var ownControls = map[string]struct {
	count int
	why   string
}{
	"boot.js":         {1, "the prompt the analysis tabs share is built in the shell's own file, which the page reads before the builder's"},
	"rail.js":         {2, "the rail's own fields stand before the builder has loaded: the conversations' search and its rename"},
	"model_picker.js": {1, "the picker's own field stands before the builder has loaded: a hosted provider's key"},
	"composer.js":     {1, "the message box is the page's instrument, with its own keys and its own growth, and no field of a form"},
}

// TestNoTabBuildsAControlByHand holds every tab to the one builder of a form (page-forms/every-tab): no script but the
// parts' and the builder's own builds an input, a select or a text area itself, the few named here with their reason
// apart. Seventy had been built where they stood, in twenty files, so a control's name, its size and its attributes
// were decided in as many places.
func TestNoTabBuildsAControlByHand(t *testing.T) {
	t.Parallel()
	for name, source := range clientJavaScript(t) {
		if base := path.Base(name); base == partsFile || base == formsFile {
			continue
		}
		counted, _, _ := scriptCensus(name, source)
		if allowed := ownControls[name]; counted.HandBuiltControls != allowed.count {
			t.Errorf("%s builds %d controls by hand; want %d (%s)", name, counted.HandBuiltControls, allowed.count, allowed.why)
		}
	}
}
