package server

import (
	"testing"

	"overgo/internal/webuilane"
)

// TestWebUIBrowserRowsKeepRhythmAndMeasure holds every tab of the fixture page to a readable width and one rhythm
// (page-layout/spacing): a text control and a figure's row are no wider than the measure the stylesheet reads at,
// whatever the window's width, and the fields that stand under one another in a form are evenly spaced and never
// touch. A text control had filled its row: the API tab's filter and each route's query field stood a thousand
// pixels wide for a few words at 1280, and a wider window only stretched them; at 2560 the Generate form's prompt
// did the same. The bound is the stylesheet's own token, read by the audit in the open tab's font, never a count of
// pixels written here. The capture walk reads the same two kinds at every viewport, the wide one among them.
func TestWebUIBrowserRowsKeepRhythmAndMeasure(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the spacing leg uses Chromium through cmd/webui-lane")
	faults, tabs := auditEveryTab(t, map[string]string{
		// A text control made wider than any measure, and three fields of one form at two different gaps.
		"wide-control": `Object.assign(document.createElement("input"), { className: "text", style: "width:2000px; max-width:none" })`,
		"uneven-rows": `(() => {
  const form = Object.assign(document.createElement("div"), { className: "control-grid", style: "display:block" });
  for (const gap of [0, 4, 40]) form.append(Object.assign(document.createElement("label"), { className: "control", textContent: "A field", style: "margin-top:" + gap + "px" }));
  return form;
})()`,
	}, nil)
	if faults != 0 {
		t.Errorf("%d controls or forms of %d tabs are wider than the measure or unevenly spaced", faults, tabs)
	}
	webuilane.Leg(t, "spacing", "on %d tabs every text control and figure keeps within the measure and the fields of a form stand evenly apart; the audit named a planted fault of each kind", tabs)
}
