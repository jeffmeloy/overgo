package webuilane

import (
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/webuilane/chromium"
)

// TestWebUIBrowserAQueuedHashIsThePagesWork holds the idle script to a hash the page has not yet heard of: set, its
// hashchange is queued and the page is busy, so no wait reads it idle before its handler opens the tab the hash names;
// once dispatched, and for a hash the history methods set, which fires no hashchange, the page is idle again (SQA-713:
// TestWebUIBrowserHardenedStates read the page idle with the last tab still open, 0.5 s and 0.7 s into two runs).
func TestWebUIBrowserAQueuedHashIsThePagesWork(t *testing.T) {
	t.Parallel()
	if os.Getenv("OVERGO_WEBUI_LANE") != "1" {
		testskip.NotApplicable(t, "the idle script runs in a real page through the web UI lane")
	}
	ctx := t.Context()
	// A page a server serves: a data URL's page sets no hash.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte(`<body><div id="panels">tabs</div></body>`))
	}))
	defer server.Close()
	browser := testcheck.Must(Open(ctx, testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t), server.URL+"/"))(t)
	defer browser.Close()
	var queued bool
	testcheck.NoError(t, browser.Evaluate(ctx, `(() => { location.hash = "chat"; return window.__laneIdle.busy(); })()`, &queued))
	if !queued {
		t.Fatal("a hash just set, its hashchange queued, read as an idle page")
	}
	testcheck.NoError(t, browser.Eventually(ctx, `!window.__laneIdle.busy() && location.hash === "#chat"`))
	var replaced bool
	testcheck.NoError(t, browser.Evaluate(ctx, `(() => { history.replaceState(null, "", "#api"); return window.__laneIdle.busy(); })()`, &replaced))
	if replaced {
		t.Fatal("a hash the history methods set, which fires no hashchange, kept the page busy")
	}
}
