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
	requested, release := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/editor.js" {
			close(requested)
			select {
			case <-release:
			case <-r.Context().Done():
				return
			}
			w.Header().Set("Content-Type", "text/javascript")
			_, _ = w.Write([]byte("export const title = 'Studio';"))
			return
		}
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte(`<body><div id="panels"><div class="panel active">tabs</div></div></body>`))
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
	// A dynamic import started by a tab mount is invisible to the fetch hook.
	// Hold it across the idle check, then let the tab finish mounting.
	testcheck.NoError(t, browser.Evaluate(ctx, `(() => {
	  const panel = document.querySelector(".panel");
	  panel.setAttribute("aria-busy", "true");
	  import("/editor.js").then(m => { panel.textContent = m.title; panel.removeAttribute("aria-busy"); });
	  return true;
	})()`, &queued))
	select {
	case <-requested:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	var mounting bool
	testcheck.NoError(t, browser.Evaluate(ctx, `window.__laneIdle.busy()`, &mounting))
	close(release)
	if !mounting {
		t.Fatal("a tab waiting for its editor module read as an idle page")
	}
	testcheck.NoError(t, browser.Eventually(ctx, `!window.__laneIdle.busy() && document.querySelector(".panel").textContent === "Studio"`))
}
