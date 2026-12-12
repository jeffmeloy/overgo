package server

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"net/http/httptest"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestWebUIBrowserArtifactLinks opens stored artifacts with an API key set:
// a gallery link (evaluations and training cite their evidence this way)
// shows the entry inside the Artifacts tab, both when the tab first mounts
// and when it is already open, where it once opened the bearer route in a
// new tab that answered 401; the entry's image loads through the
// authenticated client, and Load lists the whole gallery again, a page at a
// time. A page moves only on its answer: after a Next that failed, Next
// shows page two and Previous page one again (it had shown page two again,
// the failed cursor pushed on the back stack); a page the server no longer
// continues (410 view_expired) is read again from the top.
func TestWebUIBrowserArtifactLinks(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "artifact links run through cmd/webui-lane")
	store := overgodbtest.Open(t, t.TempDir())
	ids := make([]artifact.ID, 2)
	contents := make([]artifact.Content, 2)
	for index, shade := range []uint8{40, 200} {
		picture := image.NewGray(image.Rect(0, 0, 2, 2))
		picture.SetGray(0, 0, color.Gray{Y: shade})
		var encoded bytes.Buffer
		testcheck.NoError(t, png.Encode(&encoded, picture))
		ids[index] = testcheck.Must(artifact.IdentifyBytes(artifact.KindOutput, encoded.Bytes()))(t)
		contents[index] = artifact.Content{Descriptor: artifact.Descriptor{ID: ids[index], Size: uint64(encoded.Len()), MediaType: "image/png"}, Data: encoded.Bytes()}
	}
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "server/artifact-links", Contents: contents}); err != nil {
		t.Fatal(err)
	}
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{}))
	handler.config.APIKey = testAPIKey
	handler.config.MaxStoredResponses = 1
	server := httptest.NewServer(handler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('.composer textarea')`)
	check(`(() => { const key = document.getElementById('api-key'); key.value = ` + strconv.Quote(testAPIKey) + `; key.dispatchEvent(new Event('change')); return overgo.getKey() === key.value; })()`)
	settle(keyRemounted)
	// The page records every artifact read's status, so an unauthenticated one would show as 401.
	// A fault set on the page spoils the next continuation it asks for: "bad"
	// sends a cursor the server refuses, "expired" one whose sequence it
	// dropped; its answer's status is kept apart.
	check(`(() => {
  window.laneArtifactStatuses = [];
  window.laneFaultStatuses = [];
  window.laneArtifactFault = null;
  const original = window.fetch;
  window.fetch = function (path, ...rest) {
    if (window.laneArtifactFault && typeof path === 'string' && path.startsWith('/artifacts?') && path.includes('cursor=')) {
      const url = new URL(path, location.origin);
      if (window.laneArtifactFault === 'bad') url.searchParams.set('cursor', 'bad');
      else {
        const encoded = url.searchParams.get('cursor').replace(/-/g, '+').replace(/_/g, '/');
        const cursor = JSON.parse(atob(encoded + '='.repeat((4 - encoded.length % 4) % 4)));
        delete cursor.sequence;
        url.searchParams.set('cursor', btoa(JSON.stringify(cursor)).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, ''));
      }
      window.laneArtifactFault = null;
      const spoiled = original.call(this, url.pathname + url.search, ...rest);
      spoiled.then((response) => window.laneFaultStatuses.push(response.status), () => {});
      return spoiled;
    }
    const answer = original.call(this, path, ...rest);
    if (typeof path === 'string' && path.startsWith('/artifacts')) answer.then((response) => window.laneArtifactStatuses.push(response.status), () => {});
    return answer;
  };
  return true;
})()`)
	shows := func(id artifact.ID) string {
		return `(() => {
  const panel = document.querySelector('#panel-artifacts.active');
  const entries = panel ? panel.querySelectorAll('.artifact-gallery article') : [];
  const image = entries.length === 1 && entries[0].querySelector('img');
  return entries.length === 1 && !!entries[0].querySelector('.mono[title=` + strconv.Quote(id.String()) + `]') &&
    !!image && image.src.startsWith('blob:') && image.complete && image.naturalWidth === 2;
})()`
	}
	open := func(id artifact.ID) {
		t.Helper()
		check(`(() => { const link = overgo.artifactLink(` + strconv.Quote(id.String()) + `, 'gallery entry', true); document.body.appendChild(link); link.click(); link.remove(); return true; })()`)
	}
	// The first link mounts the tab on the entry; the second reaches the open tab.
	open(ids[0])
	settle(shows(ids[0]))
	check(`location.hash === '#artifacts'`)
	open(ids[1])
	settle(shows(ids[1]))
	// Load lists the outputs again, one to a page.
	check(`(() => {
  window.laneListed = () => [...document.querySelectorAll('#panel-artifacts .artifact-gallery article .mono')].map((node) => node.title);
  window.lanePress = (text) => { [...document.querySelectorAll('#panel-artifacts button')].find((button) => button.textContent === text).click(); return true; };
  window.laneDisabled = (text) => [...document.querySelectorAll('#panel-artifacts button')].find((button) => button.textContent === text).disabled;
  const kind = document.querySelector('#panel-artifacts input[placeholder="kind"]');
  kind.value = 'output';
  return lanePress('Load');
})()`)
	seeded := "[" + strconv.Quote(ids[0].String()) + ", " + strconv.Quote(ids[1].String()) + "]"
	page := func(which string) string {
		return `overgo.api.inFlight() === 0 && laneListed().length === 1 && ` + seeded + `.includes(laneListed()[0]) && laneListed()[0] ` + which
	}
	settle(page(`!== ''`) + ` && !laneDisabled('Next') && laneDisabled('Previous')`)
	check(`(() => { window.lanePageOne = laneListed()[0]; window.laneStatus = document.querySelector('#panel-artifacts .row .note').textContent; window.laneArtifactFault = 'bad'; return lanePress('Next'); })()`)
	settle(`overgo.api.inFlight() === 0 && window.laneFaultStatuses.length === 1`)
	check(`window.laneFaultStatuses[0] === 400 && laneListed().length === 0 && laneDisabled('Previous') && document.querySelector('#panel-artifacts .row .note').textContent === window.laneStatus`)
	check(`lanePress('Next')`)
	settle(page(`!== window.lanePageOne`) + ` && !laneDisabled('Previous')`)
	check(`lanePress('Previous')`)
	settle(page(`=== window.lanePageOne`) + ` && laneDisabled('Previous')`)
	check(`(() => { window.laneArtifactFault = 'expired'; return lanePress('Next'); })()`)
	settle(`window.laneFaultStatuses.length === 2 && ` + page(`=== window.lanePageOne`) + ` && laneDisabled('Previous')`)
	check(`window.laneFaultStatuses[1] === 410`)
	settle(`overgo.api.inFlight() === 0 && window.laneArtifactStatuses.length > 0 && window.laneArtifactStatuses.every((status) => status === 200)`)
	check(`!document.querySelector('#panel-artifacts .err-banner') && overgo.errors.length === 0`)
}
