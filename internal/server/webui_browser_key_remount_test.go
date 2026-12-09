package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/overgodbtest"
)

// TestWebUIBrowserAKeyChangeRemountsBeforeAVisit holds a key change's remount to the page's own work until it has
// released every tab (SQA-713): with the remount's manifest read held open, the page counts the remount, so no wait
// calls it idle; once the read answers, the wait a test makes after a key change (keyRemounted) ends, and a tab visited
// after it stays as the visit left it. TestWebUIBrowserHardenedStates had changed the key and visited the tabs at once,
// and the remount, answered late, released the failure banner a visit was about to read (refusal #224).
func TestWebUIBrowserAKeyChangeRemountsBeforeAVisit(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "a key change's remount runs through the web UI lane")
	handler := newTestHandlerForRepository(t, overgodbtest.Open(t, t.TempDir()), responseRecipeGenerator(t, &fakeGenerator{}))
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('.composer textarea') && window.overgo.remounting === 0`)
	// The manifest the remount reads is held until the test lets it go.
	check(`(() => {
  const original = window.fetch;
  window.laneManifests = [];
  window.fetch = function (input, init) {
    const path = typeof input === 'string' ? input : input.url;
    if (window.laneHoldManifest && path.includes('/workspace/manifest')) {
      return new Promise((resolve, reject) => window.laneManifests.push(() => original.call(window, input, init).then(resolve, reject)));
    }
    return original.call(window, input, init);
  };
  window.laneHoldManifest = true;
  const key = document.getElementById('api-key');
  key.value = 'lane-remount';
  key.dispatchEvent(new Event('change'));
  return true;
})()`)
	settle(`window.laneManifests.length === 1`)
	check(`window.overgo.remounting === 1 && window.__laneIdle.busy()`)
	check(`(() => { window.laneHoldManifest = false; window.laneManifests.forEach((answer) => answer()); return true; })()`)
	settle(keyRemounted)
	check(`(() => { location.hash = 'artifacts'; return true; })()`)
	settle(`!!document.querySelector('#panel-artifacts.active') && document.querySelector('#panel-artifacts').innerText.trim().length > 0 && overgo.api.inFlight() === 0`)
	check(`window.overgo.remounting === 0 && !!document.querySelector('#panel-artifacts.active')`)
}
