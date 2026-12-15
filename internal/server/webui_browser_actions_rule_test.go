package server

import (
	"encoding/json"
	"net/http/httptest"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// actionRuleScript reads how the page's buttons stand against the one rule for them, as it shows now: the buttons no
// part made, each place that offers more than one primary action, and each button that removes something and does not
// look it. A place is the nearest of an open dialog, the message box, a form, a section part and the tab. A button is
// shown when the browser says it has a box a person sees (checkVisibility): a button in a closed fold keeps a
// rectangle, so a count of rectangles had called it shown.
const actionRuleScript = `(() => {
  const shown = laneShown;
  const named = (node) => node.tagName.toLowerCase() + (node.id ? '#' + node.id : '') + (node.className ? '.' + String(node.className).trim().split(/\s+/).join('.') : '') + ' "' + node.textContent.trim().slice(0, 40) + '"';
  const buttons = [...document.querySelectorAll('button')].filter(shown);
  const places = new Map();
  for (const button of buttons.filter((button) => button.dataset.actionKind === 'primary')) {
    const place = button.closest('dialog[open], .composer, form, .part-section, .panel') || document.body;
    places.set(place, [...(places.get(place) || []), named(button)]);
  }
  return JSON.stringify({
    loose: buttons.filter((button) => !button.dataset.actionKind).map(named),
    crowded: [...places.values()].filter((primaries) => primaries.length > 1).map((primaries) => primaries.join(' and ')),
    unmarked: buttons.filter((button) => /^(Retire|Delete|Archive)\b/.test(button.textContent.trim()) && button.dataset.actionKind !== 'danger').map(named),
    danger: buttons.filter((button) => button.dataset.actionKind === 'danger').length,
  });
})()`

// actionRule is what actionRuleScript answers.
type actionRule struct {
	Loose    []string `json:"loose"`
	Crowded  []string `json:"crowded"`
	Unmarked []string `json:"unmarked"`
	Danger   int      `json:"danger"`
}

// TestWebUIBrowserActionsFollowOneRule holds the page's buttons to one rule (page-parts/actions), on every tab of the
// fixture page, in the model picker and in the settings dialog: every button is made by the action part, which gives
// it its kind and its look, or is declared with its kind in the page's own markup; a place offers at most one primary
// action; and a button that removes something is a danger action. The scripts had typed a button's class at each of
// 176 calls, and nothing said which of a view's actions was its main one, or that Retire takes a model out of serving.
func TestWebUIBrowserActionsFollowOneRule(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the actions leg uses Chromium through cmd/webui-lane")
	handler := screensHandler(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector("#panel-chat.active .composer textarea") && window.overgo.errors.length === 0`)
	var tabs []string
	testcheck.NoError(t, browser.Evaluate(ctx, `[...document.querySelectorAll("#panels .panel")].map((panel) => panel.id.slice("panel-".length))`, &tabs))
	danger := 0
	read := func(state string) int {
		t.Helper()
		var encoded string
		testcheck.NoError(t, browser.Evaluate(ctx, actionRuleScript, &encoded))
		var rule actionRule
		testcheck.NoError(t, json.Unmarshal([]byte(encoded), &rule))
		for _, loose := range rule.Loose {
			t.Errorf("%s: a button no part made: %s", state, loose)
		}
		for _, crowded := range rule.Crowded {
			t.Errorf("%s: one place offers more than one primary action: %s", state, crowded)
		}
		for _, unmarked := range rule.Unmarked {
			t.Errorf("%s: a button that removes something is no danger action: %s", state, unmarked)
		}
		danger += rule.Danger
		return len(rule.Loose) + len(rule.Crowded) + len(rule.Unmarked)
	}
	faults := 0
	for _, tab := range tabs {
		if tab == "library" {
			// Hold the catalog body after headers arrive. A request counted only through fetch's answer
			// left the tab built before the one row with a Retire action could be rendered.
			check(`(() => {
  const text = Response.prototype.text;
  Response.prototype.text = async function () {
    if (this.url && new URL(this.url).pathname === "/catalog/models") {
      Response.prototype.text = text;
      await new Promise(resolve => { window.releaseCatalog = resolve; });
    }
    return text.call(this);
  };
  return true;
})()`)
		}
		check(`(() => { location.hash = ` + strconv.Quote(tab) + `; return true; })()`)
		if tab == "library" {
			settle(webuilane.TabOpen(tab) + ` && !!window.releaseCatalog`)
			check(`(() => { const busy = overgo.api.inFlight() > 0; window.releaseCatalog(); return busy; })()`)
		}
		settle(webuilane.TabBuilt(tab))
		faults += read(tab)
		if tab == "library" && danger == 0 {
			t.Errorf("Library offers no Retire action: %s", pageText(t, ctx, browser, `document.querySelector("#panel-library").innerText`))
		}
	}
	check(`(() => { location.hash = "chat"; document.getElementById("model-pill").click(); return true; })()`)
	settle(`!!document.querySelector(".topbar .card .row .mono")`)
	faults += read("picker")
	pressKey(t, ctx, browser, "Escape", 27)
	check(`(() => { document.querySelector('#settings-toggle').click(); return document.querySelector('#settings-dialog').open; })()`)
	faults += read("settings")
	if danger == 0 {
		t.Error("the fixture page shows no danger action, so the rule for a button that removes something was held against nothing")
	}
}
