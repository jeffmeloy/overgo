package server

import (
	"net/http/httptest"
	"testing"
)

// TestWebUIBrowserRequestsViewKeepsItsRowsWhilePolling holds the Requests view of the API tab to
// what a reader needs while it reads the ring again every two seconds: the table is never
// replaced by the loading placeholder after its first read; the explorer's route filter survives
// a switch to the view and back, with only the cards it matches showing; and a payload that is not
// a list shows the failure card without leaving the view's filter to throw on the next change.
func TestWebUIBrowserRequestsViewKeepsItsRowsWhilePolling(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the requests view leg uses Chromium through cmd/webui-lane")
	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#requests")
	defer browser.Close()
	settle(`!!document.querySelector('#panel-api.active select[aria-label="Show"]') && window.overgo.errors.length === 0`)
	check(`(async () => { await fetch('/v1/models'); return true; })()`)
	settle(`[...document.querySelectorAll('#panel-api tr')].some((row) => row.querySelector('td') && row.textContent.includes('/v1/models'))`)

	// Two reads of the ring pass with the table in place: no placeholder is ever put back over it. Each wait for what
	// the page draws is a settle, which ends once the page is idle (SQA-698: a polling loop in a check waited for ever).
	check(`(() => {
  const host = document.querySelector('#panel-api .view-host');
  window.requestsPlaceholders = 0;
  new MutationObserver((records) => { for (const record of records) for (const node of record.addedNodes) if (node.textContent === 'Loading…') requestsPlaceholders++; }).observe(host, { childList: true, subtree: true });
  window.requestsRows = () => [...host.querySelectorAll('tr')].filter((row) => row.querySelector('td')).length;
  return true;
})()`)
	// The view reads the ring again when the server says the log changed (page-speed/events): two requests, two reads.
	for range 2 {
		check(`(async () => { window.requestsBefore = requestsRows(); await fetch('/v1/models'); return true; })()`)
		settle(`requestsRows() > requestsBefore`)
	}
	check(`(() => {
  if (requestsPlaceholders !== 0 || requestsRows() === 0) throw new Error('the table was replaced ' + requestsPlaceholders + ' times by the placeholder, rows ' + requestsRows());
  return true;
})()`)

	// The route filter outlives a switch to the Requests view and back: the cards it hid stay hidden.
	check(`(() => {
  const panel = document.querySelector('#panel-api');
  window.requestsTab = (id) => panel.querySelector('[role="tab"][data-view="' + id + '"]');
  requestsTab('api').click();
  const filter = panel.querySelector('input[aria-label="Filter routes"]');
  filter.value = '/v1/models';
  filter.dispatchEvent(new Event('input', { bubbles: true }));
  const cards = () => [...panel.querySelectorAll('.card[data-route]')];
  window.requestsVisible = () => cards().filter((card) => card.offsetParent !== null).length;
  window.requestsMatching = cards().filter((card) => !card.hidden).length;
  if (requestsMatching === 0 || requestsMatching === cards().length || requestsVisible() !== requestsMatching) throw new Error('the filter shows ' + requestsVisible() + ' of ' + cards().length + ', wants ' + requestsMatching);
  requestsTab('requests').click();
  return true;
})()`)
	settle(`laneTabBuilt('api') && !!document.querySelector('#panel-api select[aria-label="Show"]') && requestsVisible() === 0`)
	check(`(() => { requestsTab('api').click(); return true; })()`)
	settle(`laneTabBuilt('api') && requestsVisible() === requestsMatching && /of \d+ routes match/.test(document.querySelector('#panel-api').textContent)`)
	check(`(() => { requestsTab('requests').click(); return true; })()`)
	settle(`!!document.querySelector('#panel-api select[aria-label="Show"]')`)

	// A payload that is not a list is refused at the read: the failure card shows and the next change of the filter draws.
	check(`(async () => {
  window.requestsGet = overgo.api.get;
  overgo.api.get = async function (path, options) { return path === '/requests' ? {} : requestsGet.call(this, path, options); };
  // A request changes the log, the view reads it again, and this time the payload is no list.
  await fetch('/v1/models');
  return true;
})()`)
	settle(`/Try again/.test(document.querySelector('#panel-api').textContent)`)
	check(`(() => {
  overgo.api.get = requestsGet;
  const panel = document.querySelector('#panel-api');
  const select = panel.querySelector('select[aria-label="Show"]');
  select.value = 'failed';
  select.dispatchEvent(new Event('input', { bubbles: true }));
  select.value = 'all';
  select.dispatchEvent(new Event('input', { bubbles: true }));
  if (overgo.errors.length !== 0) throw new Error('the filter threw after a bad payload: ' + JSON.stringify(overgo.errors));
  return true;
})()`)
}
