package webuilane

import (
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/webuilane/chromium"
)

// acceptedOperationPage is a page with a follower of operations as the workbench has one (overgo.waitOperation): it
// counts each operation it follows among the runs the page awaits (overgo.awaiting) until the test ends it, and one
// that says it waits on a person tells its follower so, which then lets it go.
const acceptedOperationPage = `<body><div id="panels">operations</div><script>
window.overgo = { awaiting: 0, followed: [], waitOperation(id, observe, signal) {
  this.followed.push(id);
  this.awaiting++;
  return new Promise((resolve, reject) => {
    let ended = false;
    const end = () => { if (!ended) { ended = true; window.overgo.awaiting--; } };
    if (signal) signal.addEventListener("abort", () => { end(); reject(new DOMException("aborted", "AbortError")); }, { once: true });
    window.endOperation = () => { end(); resolve(); };
    if (id === "waits-on-a-person") observe({ id, state: "blocked" });
  });
} };
</script></body>`

// TestWebUIBrowserAnAcceptedOperationIsThePagesWork holds the idle script to an operation the page started: a request
// answered 202 Accepted with the operation that carries it out keeps the page busy, followed as the page's own follower
// follows a run, until the operation ends, so no wait reads the page idle while it runs; the gate refused a landing on
// TestWebUIBrowserMOSSGeneration, whose wait read the Library idle while the validation it had started still ran
// (2026-12-10). An operation that waits on a person's decision, and an answer that accepted nothing for later, keep the
// page busy no longer.
func TestWebUIBrowserAnAcceptedOperationIsThePagesWork(t *testing.T) {
	t.Parallel()
	if os.Getenv("OVERGO_WEBUI_LANE") != "1" {
		testskip.NotApplicable(t, "the idle script runs in a real page through the web UI lane")
	}
	ctx := t.Context()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/validate":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"operation":"validation"}`))
		case "/decide":
			w.WriteHeader(http.StatusAccepted)
			_, _ = w.Write([]byte(`{"operation":"waits-on-a-person"}`))
		case "/registered":
			_, _ = w.Write([]byte(`{"operation":"done-already"}`))
		default:
			w.Header().Set("Content-Type", "text/html")
			_, _ = w.Write([]byte(acceptedOperationPage))
		}
	}))
	defer server.Close()
	browser := testcheck.Must(Open(ctx, testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t), server.URL+"/"))(t)
	defer browser.Close()
	testcheck.NoError(t, browser.Evaluate(ctx, `fetch("/validate", { method: "POST" }).then((answer) => answer.json()).then(() => true)`, nil))
	testcheck.NoError(t, browser.Eventually(ctx, `overgo.followed.includes("validation") && window.__laneIdle.busy()`))
	testcheck.NoError(t, browser.Evaluate(ctx, `(() => { endOperation(); return true; })()`, nil))
	testcheck.NoError(t, browser.Eventually(ctx, `!window.__laneIdle.busy()`))
	for _, request := range []string{"/decide", "/registered"} {
		testcheck.NoError(t, browser.Evaluate(ctx, `fetch("`+request+`", { method: "POST" }).then((answer) => answer.json()).then(() => true)`, nil))
		if err := browser.Eventually(ctx, "false"); err == nil || !strings.Contains(err.Error(), "the page is idle") {
			t.Fatalf("after %s a wait that cannot come true ended %v; want it to end once the page is idle", request, err)
		}
	}
	var followed []string
	testcheck.NoError(t, browser.Evaluate(ctx, `overgo.followed`, &followed))
	if strings.Join(followed, " ") != "validation waits-on-a-person" {
		t.Fatalf("the page followed %v; want the two operations accepted for later, and not one a 200 answer named", followed)
	}
}
