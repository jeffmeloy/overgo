package server

import (
	"net/http/httptest"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// auditEveryTab opens the fixture page every tab mounts on and holds the layout audit's kinds named to it. Each kind
// is first shown the fault planted for it, an element put at the head of the Library's panel, which the audit must
// name and then leave unnamed once the element is taken out, so no kind is held against nothing. Every tab is then
// opened and read once built, with each (the tab, a checker) run on it, and the faults of those kinds found are
// answered with the tabs read.
func auditEveryTab(t *testing.T, plants map[string]string, each func(tab string, check func(expression string))) (faults, tabs int) {
	t.Helper()
	handler := screensHandler(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(webuilane.TabBuilt("chat"))
	found := func(state string) []string {
		t.Helper()
		var kinds []string
		for _, finding := range testcheck.Must(browser.LayoutAudit(ctx))(t) {
			if _, held := plants[finding.Kind]; held {
				kinds = append(kinds, finding.Kind)
				t.Logf("%s: %s", state, finding)
			}
		}
		return kinds
	}
	check(`(() => { location.hash = "library"; return true; })()`)
	settle(webuilane.TabBuilt("library"))
	for kind, plant := range plants {
		check(`(() => { window.planted = ` + plant + `; document.querySelector("#panels .panel.active").prepend(window.planted); return true; })()`)
		if named := found("planted " + kind); !slices.Contains(named, kind) {
			t.Fatalf("the audit read a planted %s as %v", kind, named)
		}
		check(`(() => { window.planted.remove(); return true; })()`)
	}
	var ids []string
	testcheck.NoError(t, browser.Evaluate(ctx, `[...document.querySelectorAll("#panels .panel")].map((panel) => panel.id.slice("panel-".length))`, &ids))
	for _, tab := range ids {
		check(`(() => { location.hash = ` + strconv.Quote(tab) + `; return true; })()`)
		settle(webuilane.TabBuilt(tab))
		faults += len(found(tab))
		if each != nil {
			each(tab, check)
		}
	}
	return faults, len(ids)
}

// TestWebUIBrowserTabsHaveAHeadingOutline holds every tab of the fixture page to an outline a reader moves by
// (page-layout/outline): one title, the tab's own name as the rail gives it, drawn once by the shell above the panels
// and read, not drawn, on the conversation; its sections and its folds heading elements a level under it, none
// skipped; and nothing drawn as a heading that is no heading element. 66 section headings had been a div of the
// heading's class, in 21 files, four were heading elements, and no tab had a title a level above its sections, so a
// screen reader found no outline, and nine tabs opened on a heading that only said the tab's name again.
func TestWebUIBrowserTabsHaveAHeadingOutline(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the outline leg uses Chromium through cmd/webui-lane")
	faults, tabs := auditEveryTab(t, map[string]string{
		"no-title":      `Object.assign(document.createElement("h2"), { textContent: "A second title" })`,
		"heading-skip":  `Object.assign(document.createElement("h5"), { textContent: "Two levels down" })`,
		"false-heading": `Object.assign(document.createElement("div"), { className: "section-title", textContent: "No heading" })`,
	}, func(tab string, check func(expression string)) {
		// The title is the tab's name as the rail gives it, read on the conversation and drawn everywhere else.
		check(`(() => {
  const title = document.getElementById("tab-title"), place = document.querySelector("#sections .tab.active");
  if (!title.textContent.trim() || !place || !place.textContent.includes(title.textContent)) throw new Error("the title " + JSON.stringify(title.textContent) + " is not the open tab's name, " + JSON.stringify(place && place.textContent));
  if (title.classList.contains("sr-only") !== (` + strconv.Quote(tab) + ` === "chat")) throw new Error("the title of " + ` + strconv.Quote(tab) + ` + " is " + (title.classList.contains("sr-only") ? "read and not drawn" : "drawn"));
  return true;
})()`)
	})
	if faults != 0 {
		t.Errorf("%d faults in the outlines of %d tabs", faults, tabs)
	}
	webuilane.Leg(t, "outline", "%d tabs each have one title, the tab's name, and headings a level under it with none skipped; the audit named a planted fault of each of its three kinds", tabs)
}

// TestWebUIBrowserSectionsStandOnSurfaces holds every section of every tab of the fixture page to a surface of its
// own (page-layout/surfaces): between a section's heading and the page, some box paints a fill that is not the page's.
// A tab had been one unbroken column, the Library a table and three forms with only space between them, so four jobs
// read as one long form, and Refresh catalog sat above its heading's line. A tab now hands its content to the section
// part, or to the gatherer that makes sections of a list in order, and a heading's row carries its actions.
func TestWebUIBrowserSectionsStandOnSurfaces(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the surfaces leg uses Chromium through cmd/webui-lane")
	faults, tabs := auditEveryTab(t, map[string]string{
		"bare-section": `Object.assign(document.createElement("h3"), { className: "section-title", textContent: "On the page itself" })`,
	}, func(tab string, check func(expression string)) {
		// An action that stands with a section's heading stands on its line.
		check(`(() => {
  for (const head of document.querySelectorAll("#panels .panel.active .section-head")) {
    const title = head.querySelector("h3").getBoundingClientRect();
    for (const action of head.querySelectorAll("button")) {
      const box = action.getBoundingClientRect();
      if (laneShown(action) && (box.bottom < title.top || box.top > title.bottom)) throw new Error("the action " + JSON.stringify(action.textContent) + " is off the line of its heading " + JSON.stringify(head.querySelector("h3").textContent));
    }
  }
  return true;
})()`)
	})
	if faults != 0 {
		t.Errorf("%d sections of %d tabs stand on the page's own background", faults, tabs)
	}
	webuilane.Leg(t, "surfaces", "every section of %d tabs stands on a surface of its own, an action beside a heading on the heading's line; the audit named a planted bare section", tabs)
}
