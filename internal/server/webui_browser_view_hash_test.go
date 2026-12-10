package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/webuilane"
)

// routesHeld holds the API tab's read of its route table, which it awaits before it draws its view chooser, until
// releaseRoutes.
const routesHeld = `(() => {
  const original = window.fetch;
  window.routesHeld = [];
  window.releaseRoutes = () => { for (const release of window.routesHeld.splice(0)) release(); };
  window.fetch = function (path, init) {
    const url = typeof path === "string" ? path : path.url, args = arguments;
    if (!url.startsWith("/workspace/routes")) return original.apply(this, args);
    return new Promise((resolve, reject) => window.routesHeld.push(() => original.apply(this, args).then(resolve, reject)));
  };
  return true;
})()`

// TestWebUIBrowserATabMountingBehindANavigationLeavesTheHash holds a tab's view chooser to the hash of the tab it
// stands in (hardened-states-flake): the API tab, opened while its route table's read is held and left for Chat
// before it answers, mounts once it does, and its chooser had written #api over #chat with Chat open, or, while Chat's manifest
// was still read, dropped Chat's activation as superseded by a navigation (TestWebUIBrowserHardenedStates under load).
func TestWebUIBrowserATabMountingBehindANavigationLeavesTheHash(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the view hash leg uses Chromium through cmd/webui-lane")
	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/")
	defer browser.Close()
	settle(`!!document.querySelector("#panel-chat.active .composer textarea") && overgo.errors.length === 0`)
	check(routesHeld)
	check(`(() => { location.hash = "api"; return true; })()`)
	settle(webuilane.TabOpen("api") + ` && window.routesHeld.length === 1`)
	check(`(() => { location.hash = "chat"; return true; })()`)
	settle(webuilane.TabOpen("chat"))
	check(`(() => { window.releaseRoutes(); return true; })()`)
	settle(`!!document.querySelector("#panel-api .view-chooser") && overgo.api.inFlight() === 0`)
	check(`location.hash === "#chat" && !!document.querySelector("#panel-chat.active")`)
}
