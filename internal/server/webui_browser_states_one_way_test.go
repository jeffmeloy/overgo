package server

import (
	"encoding/json"
	"net/http/httptest"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// statesScript reads how the open tab says three states of things: a value the page was not given, an empty list and
// a refusal. Each has one part, and the script answers what stands outside it: a figure or a cell whose whole text is
// one of the marks the page once wrote, a note that says a list is empty and is not the empty part's, and a refusal
// that is drawn as an error. It counts what it found of each part beside them.
const statesScript = `(() => {
  const panel = document.querySelector("#panels .panel.active");
  const named = (node) => node.tagName.toLowerCase() + (node.className ? "." + String(node.className).trim().split(/\s+/).join(".") : "") + " " + JSON.stringify(node.textContent.trim().slice(0, 60));
  const marks = ["—", "–", "-", "unknown", "undefined", "null", "NaN", "not recorded", "n/a", "(none)"];
  const bare = [...panel.querySelectorAll("td, .stat .v")].filter((node) => laneShown(node) && !node.querySelector(".absent") && marks.includes(node.textContent.trim()));
  const absent = [...panel.querySelectorAll(".absent")];
  const unsaid = absent.filter((node) => node.firstChild.textContent !== "—" || !node.title || !node.querySelector(".sr-only") || node.querySelector(".sr-only").textContent.trim() === "");
  const loose = [...panel.querySelectorAll(".empty-table")].filter((node) => !node.closest(".empty-state"))
    .concat([...panel.querySelectorAll("table")].filter((table) => laneShown(table) && !table.querySelector("td")));
  const refusals = [...panel.querySelectorAll(".refusal, .workspace-refusal")];
  const hollow = [...panel.querySelectorAll(".part-section")].filter((section) => laneShown(section) && ![...section.children].some((child) => !child.matches(".section-head, .section-title") && laneShown(child) && child.textContent.trim() !== ""));
  const asErrors = refusals.filter((node) => node.getAttribute("role") !== "status" || node.querySelector(".err-banner") || node.closest(".err-banner"));
  return JSON.stringify({
    bare: bare.map(named), unsaid: unsaid.map(named), loose: loose.map(named), asErrors: asErrors.map(named), hollow: hollow.map(named),
    errors: [...panel.querySelectorAll(".err-banner")].map(named),
    absent: absent.length, empty: panel.querySelectorAll(".empty-state").length, refusals: refusals.length,
  });
})()`

// states is what statesScript answers.
type states struct {
	Bare     []string `json:"bare"`
	Unsaid   []string `json:"unsaid"`
	Loose    []string `json:"loose"`
	AsErrors []string `json:"asErrors"`
	Hollow   []string `json:"hollow"`
	Errors   []string `json:"errors"`
	Absent   int      `json:"absent"`
	Empty    int      `json:"empty"`
	Refusals int      `json:"refusals"`
}

// TestWebUIBrowserStatesReadOneWay holds three states of things to reading one way on every tab (page-parts/states),
// over the fixture page every tab mounts on, whose store holds almost nothing: a value the page was not given is the
// absent part, a dash to the eye and its reason, "not recorded" where none is given, to a reader of the page; a list
// with nothing to show is the empty part, what would stand there in words and the action that fills it; and what the
// server will not do is a refusal, a state of things, and no error's banner. A value not given had read five ways, a
// long dash, a short one, "unknown", "not recorded" and once "undefined"; an empty list had its own sentence on each
// tab, or a heading with nothing under it; and three refusals were drawn in an error's red. An empty store is no
// failure, so no tab shows an error here; a failed read's own banner, with its way to recover, is held on every tab by
// TestWebUIBrowserHardenedStates.
func TestWebUIBrowserStatesReadOneWay(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the states leg uses Chromium through cmd/webui-lane")
	handler := screensHandler(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(webuilane.TabBuilt("chat"))
	var tabs []string
	testcheck.NoError(t, browser.Evaluate(ctx, `[...document.querySelectorAll("#panels .panel")].map((panel) => panel.id.slice("panel-".length))`, &tabs))
	var absent, empty, refusals int
	for _, tab := range tabs {
		check(`(() => { location.hash = ` + strconv.Quote(tab) + `; return true; })()`)
		settle(webuilane.TabBuilt(tab))
		var encoded string
		testcheck.NoError(t, browser.Evaluate(ctx, statesScript, &encoded))
		var read states
		testcheck.NoError(t, json.Unmarshal([]byte(encoded), &read))
		for words, found := range map[string][]string{
			"a value not given is written outside the absent part":      read.Bare,
			"an absent value lacks its dash or its reason":              read.Unsaid,
			"an empty list is said outside the empty part":              read.Loose,
			"a refusal is drawn as an error, or says it is no status":   read.AsErrors,
			"a section stands as a heading with nothing under it":       read.Hollow,
			"an error is shown over a store that is empty, not failing": read.Errors,
		} {
			for _, node := range found {
				t.Errorf("%s: %s: %s", tab, words, node)
			}
		}
		absent, empty, refusals = absent+read.Absent, empty+read.Empty, refusals+read.Refusals
	}
	if absent == 0 || empty == 0 || refusals == 0 {
		t.Errorf("the fixture page shows %d absent values, %d empty lists and %d refusals: each part was to be read at least once", absent, empty, refusals)
	}
	webuilane.Leg(t, "states", "%d tabs say %d values not given, %d empty lists and %d refusals each by its one part, and show no error over an empty store", len(tabs), absent, empty, refusals)
}
