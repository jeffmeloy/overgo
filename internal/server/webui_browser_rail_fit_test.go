package server

import (
	"net/http/httptest"
	"strconv"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserRailFitsItsScreen holds the navigation to its screen (page-rail/fit). The rail lists eighteen places
// under five headings, and on a desktop window of 1280 by 800 it scrolled: the last places stood below the fold, found
// only by scrolling a list a person does not expect to scroll. Here, with the workbench open, the rail's places need
// no scroll at that size on any tab: where they would not all fit, the headings other than the current one fold to
// their name, each still one press from its places; on a window tall enough for all of them nothing folds; and every
// place's address still opens it, folded heading or not.
func TestWebUIBrowserRailFitsItsScreen(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the rail leg uses Chromium through cmd/webui-lane")
	handler := screensHandler(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#library")
	defer browser.Close()
	testcheck.NoError(t, browser.SetViewport(ctx, 1280, 800))
	settle(`!!document.querySelector("#panel-library.active") && overgo.api.inFlight() === 0`)
	var tabs []string
	testcheck.NoError(t, browser.Evaluate(ctx, `[...document.querySelectorAll("#panels .panel")].map((panel) => panel.id.slice("panel-".length))`, &tabs))
	// fits answers what is wrong with the rail as it stands, nothing where it fits its screen.
	const fitScript = `(() => {
  const rail = document.querySelector('#navigation');
  if (rail.scrollHeight > rail.clientHeight + 1) return 'the rail is ' + rail.scrollHeight + ' tall in a window that shows ' + rail.clientHeight + ' of it';
  const current = document.querySelector('#sections .tab.active');
  if (!current || current.getClientRects().length === 0) return 'the current place is not shown in the rail';
  const headings = [...document.querySelectorAll('#sections .nav-group > .section')];
  if (headings.length < 2 || headings.some((heading) => heading.getClientRects().length === 0)) return 'a heading is not shown';
  return '';
})()`
	fits := func(state string) {
		t.Helper()
		var fault string
		testcheck.NoError(t, browser.Evaluate(ctx, fitScript, &fault))
		if fault != "" {
			t.Fatalf("%s: %s", state, fault)
		}
	}
	for _, tab := range tabs {
		check(`(() => { location.hash = ` + strconv.Quote(tab) + `; return true; })()`)
		settle(`!!document.querySelector("#panel-` + tab + `.active")`)
		fits(tab)
	}
	// A folded heading opens its places at a press.
	check(`(() => {
  const groups = [...document.querySelectorAll('#sections .nav-group')].filter((group) => group.querySelector('.tab'));
  window.railFolded = groups.find((group) => [...group.querySelectorAll('.tab')].every((tab) => tab.getClientRects().length === 0));
  if (!railFolded) throw new Error('no heading is folded at 1280 by 800, where the places do not all fit: the rail is ' + document.querySelector('#navigation').scrollHeight + ' tall');
  railFolded.querySelector('.section').click();
  return true;
})()`)
	settle(`[...railFolded.querySelectorAll('.tab')].some((tab) => tab.getClientRects().length > 0)`)
	fits("a folded heading opened")
	// A window tall enough for every place folds nothing.
	testcheck.NoError(t, browser.SetViewport(ctx, 1280, 1400))
	settle(`[...document.querySelectorAll('#sections .tab')].every((tab) => tab.getClientRects().length > 0)`)
	fits("a tall window")
	webuilane.Leg(t, "rail-fit", "the rail needs no scroll at 1280 by 800 on any of %d tabs, folds only the headings that would not fit, and folds none in a taller window", len(tabs))
}
