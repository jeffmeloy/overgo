package server

import (
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/webuilane"
)

// TestWebUIBrowserBookStudioMakesAFilm drives the BookStudio tab in a real browser. A film that another caller starts
// shows there by itself; the person has it made, looks at its shots, keeps a take, changes what happens in a shot, and
// plays the film. When somebody else changed the words that the person is writing over, the person's change is refused
// in words, and the other's stays.
func TestWebUIBrowserBookStudioMakesAFilm(t *testing.T) {
	// Serial: FFmpeg is looked up where the environment says the data root is.
	requireWebUILane(t, "the BookStudio leg uses Chromium through cmd/webui-lane")
	handler, create := studioFixture(t)
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio"))
	check(`(() => {
  window.studio = document.querySelector('#panel-bookstudio');
  window.studioButton = (text) => [...studio.querySelectorAll('button')].find((button) => button.textContent.startsWith(text) && laneShown(button));
  window.studioField = (label) => studio.querySelector('[aria-label="' + label + '"]');
  window.studioWrite = (label, text) => { const field = studioField(label); field.focus(); field.value = text; field.dispatchEvent(new Event('change', { bubbles: true })); };
  window.studioGoes = () => studioField('how the film goes').textContent;
  return true;
})()`)
	settle(`studio.textContent.includes('There are no films yet') && laneShown(studioField('Text of the book')) && studioField('Look').options.length > 1`)

	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	settle(`studioField('Film').value === 'crossing' && studioGoes().startsWith('Still to be made: pictures 3')`)
	check(`(() => { studioButton('Make the film').click(); return true; })()`)
	settle(`!studioButton('Make the film')`)
	if left := studioRun(t, handler); left != "" {
		t.Fatal(left)
	}
	settle(`studioGoes() === 'Everything is made.' && !!studioButton('Play the film') && studio.querySelectorAll('img.picture-thumb').length === 3 && !!studioButton('a · has a take')`)

	check(`(() => { studioButton('b · has a take').click(); studioButton('Keep this take').click(); return true; })()`)
	settle(`!!studioButton('Take 1 · 39 frames · kept') && studioField('shot b').readyState > 0`)
	check(`(() => { [...studio.querySelectorAll('summary')].find((each) => each.textContent === 'What happens in the shot').click(); studioWrite('What happens', 'Tomas listens.'); return true; })()`)
	settle(`!studio.querySelector('.err-banner') && !!studioButton('Undo the last change') && studioField('The scene is in').value === 'jetty'`)

	// The person still writes in the field when somebody else changes it.
	const theirs = `{"film":"crossing","at":["script","scenes","sc1","shots","b","action"],"was":"Tomas listens.","to":"Tomas laughs."}`
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/edit", theirs), http.StatusOK)
	settle(`studio.querySelector('pre').textContent.includes('Tomas laughs') && studioField('What happens').value === 'Tomas listens.'`)
	check(`(() => { studioWrite('What happens', 'Tomas weeps.'); return true; })()`)
	settle(`laneShown(studioField("BookStudio's answer")) && studioField("BookStudio's answer").textContent.includes('someone changed it meanwhile') &&
  studioField("BookStudio's answer").getBoundingClientRect().bottom <= innerHeight`)
	check(`(() => { studioField('What happens').blur(); return true; })()`)
	settle(`studioField('What happens').value === 'Tomas laughs.'`)

	check(`(() => { studioButton('Play the film').click(); return true; })()`)
	settle(`studioField('Crossing').readyState > 0 && studioField('Crossing').duration > 5 && window.overgo.errors.length === 0`)
	// A second place comes from another caller. The person moves the scene there, and undoes it.
	const quay = `{"film":"crossing","at":["script","places"],"was":[{"id":"jetty","name":"the jetty","look":"a jetty in fog","outdoors":true}],
"to":[{"id":"jetty","name":"the jetty","look":"a jetty in fog","outdoors":true},{"id":"quay","name":"the quay","look":"a stone quay in fog","outdoors":true}]}`
	requireStatus(t, serveTestRequest(handler, http.MethodPost, "/bookstudio/edit", quay), http.StatusOK)
	settle(`studioField('The scene is in').options.length === 2`)
	check(`(() => { studioWrite('The scene is in', 'quay'); return true; })()`)
	settle(`!studio.querySelector('.err-banner') && studioField('The scene is in').value === 'quay' && studioGoes().startsWith('Still to be made')`)
	check(`(() => { studioField('The scene is in').blur(); studioButton('Undo the last change').click(); return true; })()`)
	settle(`studioField('The scene is in').value === 'jetty'`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "bookstudio")
		if err != nil || len(findings) != 0 {
			t.Errorf("%s: %v %v", viewport.Name, findings, err)
		}
	}
}
