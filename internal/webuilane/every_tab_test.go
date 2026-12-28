package webuilane

import (
	"fmt"
	"path"
	"strings"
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
		allowed := ownControls[name]
		if err := checkPageControls(name, source, allowed.count, allowed.why); err != nil {
			t.Error(err)
		}
	}
}

func checkPageControls(name, source string, allowed int, why string) error {
	counted, _, _ := scriptCensus(name, source)
	if counted.HandBuiltControls == allowed {
		return nil
	}
	if counted.HandBuiltControls < allowed {
		return fmt.Errorf("%s:1: only %d hand-built controls remain, edit: lower the ownControls count from %d (%s)", name, counted.HandBuiltControls, allowed, why)
	}
	var locations []string
	for _, line := range counted.controlLines {
		locations = append(locations, fmt.Sprintf("%s:%d", name, line))
	}
	return fmt.Errorf("%s: %d hand-built controls, %d allowed, edit: use controlInput from forms.js for the extra controls", strings.Join(locations, ", "), counted.HandBuiltControls, allowed)
}

func TestPageRuleNamesLineAndEdit(t *testing.T) {
	t.Parallel()
	const source = "// el('input')\nconst hint = \"el('select')\";\nel('textarea');\nel /* choice */ ('select');\n"
	err := checkPageControls("mod/sample.js", source, 0, "")
	if err == nil || !strings.HasPrefix(err.Error(), "mod/sample.js:3, mod/sample.js:4:") || !strings.Contains(err.Error(), "controlInput from forms.js") {
		t.Errorf("want both locations and a correction, got %v", err)
	}
	if err := checkPageControls("rail.js", source, 2, "shell fields"); err != nil {
		t.Error(err)
	}
	if err := checkPageControls("rail.js", "", 2, "shell fields"); err == nil || !strings.Contains(err.Error(), "lower the ownControls count") {
		t.Errorf("missing stale exception correction: %v", err)
	}
}
