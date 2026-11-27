package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/webuilane"
)

// TestWebUIBrowserRequestsTabReadsOnceAtATime holds the Requests view to one read of the log at a time, however often
// the server says the log changed (page-speed/requests-under-load). The view reads the log again when it hears that it
// changed, and the server says so at a request's beginning, at its tokens and at its end; a read started for each ended
// the one before it, so while requests kept coming the view asked as often as it was told and showed nothing new until
// they stopped. Here the view's read of the log is held open while three requests are served, each heard as at least
// one change: one read is out the whole time. Let go, the read ends, one more follows for the changes heard meanwhile,
// and the three requests show.
func TestWebUIBrowserRequestsTabReadsOnceAtATime(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the requests-load leg uses Chromium through cmd/webui-lane")
	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#requests")
	defer browser.Close()
	settle(`!!document.querySelector('#panel-api.active select[aria-label="Show"]') && window.overgo.errors.length === 0 && overgo.api.inFlight() === 0`)

	// The view's reads of the log are counted, and held open while holdReads stands; a held read is the page's work,
	// which it says itself, since the request has not left the page for the wait to count. The changes heard are
	// counted beside them.
	check(`(() => {
  window.logReads = 0; window.heldReads = []; window.holdReads = true; window.changesHeard = 0;
  const served = window.servedFetch = window.fetch;
  window.fetch = function (input, init) {
    const path = typeof input === 'string' ? input : input.url;
    if (!path.startsWith('/requests')) return served.apply(this, arguments);
    window.logReads++;
    if (!window.holdReads) return served.apply(this, arguments);
    const args = arguments;
    window.overgo.awaiting = (window.overgo.awaiting || 0) + 1;
    return new Promise((resolve, reject) => window.heldReads.push(() => { window.overgo.awaiting--; served.apply(this, args).then(resolve, reject); }));
  };
  window.overgo.runtimeEvents.subscribe((name) => { if (name === 'requests.changed') window.changesHeard++; });
  return true;
})()`)
	for range 3 {
		check(`(async () => { window.changesBefore = window.changesHeard; await window.servedFetch('/v1/models'); return true; })()`)
		settle(`window.changesHeard > window.changesBefore && window.logReads >= 1`)
	}
	check(`(() => {
  if (window.changesHeard < 3) throw new Error('three requests were heard as ' + window.changesHeard + ' changes');
  if (window.logReads !== 1 || window.heldReads.length !== 1) throw new Error(window.changesHeard + ' changes heard while one read was out started ' + window.logReads + ' reads; want the one');
  return true;
})()`)

	// Let go: the read ends, one more follows for what was heard meanwhile, and the three requests show.
	check(`(() => { window.holdReads = false; for (const release of window.heldReads.splice(0)) release(); return true; })()`)
	settle(`window.logReads >= 2 && [...document.querySelectorAll('#panel-api tr')].filter((row) => row.querySelector('td') && row.textContent.includes('/v1/models')).length >= 3`)
	check(`window.overgo.errors.length === 0`)
	webuilane.Leg(t, "requests-load", "three requests heard as changes while one read of the log was out started no second read, and the read that followed showed all three")
}
