package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/webuilane"
)

// TestWebUIBrowserARequestCountsUntilThePageHasItsAnswer holds the browser tests' wait to counting a request until
// the page has the answer it asked for. A read of a whole body (text, json and their kin) answers in a task after the
// body's end, and the wait had counted the request to the body's end only, so a wait that read the page between the
// two called it idle before the page had the answer. A request an interval starts does not make the page busy, so
// nothing else held that wait: on 2026-11-28 the Monitor's wait for its trends failed so in one run of every browser
// test, 1.4 s in, its first read drawn and its second read's answer not yet the page's, and passed alone twice. Here
// the task that answers is held back by a clock the wait does not count, as a loaded machine holds it: a wait for what
// an interval's request shows ends with it shown, and so does a wait for what a request the page starts itself shows.
func TestWebUIBrowserARequestCountsUntilThePageHasItsAnswer(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the request-answer leg uses Chromium through cmd/webui-lane")
	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(webuilane.TabBuilt("chat"))

	// An interval asks once and shows the answer; its later turns ask nothing, so every interval has fired and no
	// request is in flight long before the answer is the page's.
	check(`(() => {
  const text = Response.prototype.text;
  Response.prototype.text = function () {
    return text.call(this).then((value) => new Promise((resolve) => __laneIdle.native.setTimeout(() => resolve(value), 400)));
  };
  window.pollShown = 0;
  window.pollTimer = setInterval(async () => {
    if (window.pollAsked) return;
    window.pollAsked = true;
    const answer = await (await fetch('/')).text();
    if (answer) window.pollShown++;
  }, 20);
  return true;
})()`)
	settle(`window.pollShown === 1`)

	// A request the page starts itself is its work until the page has the answer, with no interval left to fire.
	check(`(() => {
  clearInterval(window.pollTimer);
  window.askedShown = 0;
  fetch('/').then((answer) => answer.text()).then((answer) => { if (answer) window.askedShown++; });
  return true;
})()`)
	settle(`window.askedShown === 1`)
	webuilane.Leg(t, "request-answer", "a wait counts a request until the page has its answer: what an interval's request shows and what a request the page starts shows, each answered 400 ms after its body's end by a clock the wait does not count")
}
