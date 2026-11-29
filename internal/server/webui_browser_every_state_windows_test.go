//go:build windows

package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentimage"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/processmeasure"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// stateShooter captures the page a browser shows as one named state, at every walk viewport under each colour
// scheme, and keeps what the layout audit found: a light state's name carries the "-light" suffix, as the walk over
// the tabs names it.
type stateShooter struct {
	t        *testing.T
	dir      string
	states   int
	findings []webuilane.StateFinding
}

func (shooter *stateShooter) shoot(ctx context.Context, browser *webuilane.Browser, state string) {
	shooter.t.Helper()
	for _, scheme := range webuilane.ColourSchemes {
		testcheck.NoError(shooter.t, browser.SetColorScheme(ctx, scheme))
		name := state
		if scheme != webuilane.ColourSchemes[0] {
			name += "-" + scheme
		}
		for _, viewport := range webuilane.WalkViewports {
			found := testcheck.Must(webuilane.CaptureState(ctx, browser, shooter.dir, viewport, name))(shooter.t)
			shooter.states++
			shooter.findings = append(shooter.findings, found...)
		}
	}
	testcheck.NoError(shooter.t, browser.SetColorScheme(ctx, webuilane.ColourSchemes[0]))
}

// TestWebUIBrowserScreensCoverEveryState captures the states the walk over the tabs never reaches, each at a desktop,
// a wide and a phone window in both colour schemes, and audits each one's layout (page-baseline/states): a
// conversation with turns, the settings dialog, the activity dialog over a running and a waiting operation, a tab the
// served model refuses, a tab whose read failed, and the Generate tab while a run is held at a step and after its
// picture stands. The walk captured each tab once, empty, so the audit never measured what a person looks at while
// the page works. With OVERGO_WEBUI_LANE_SCREENS set the captures are written there as PNGs for a reader. A finding
// fails the test, as it fails the walk.
func TestWebUIBrowserScreensCoverEveryState(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the every-state captures use Chromium through cmd/webui-lane")
	shooter := &stateShooter{t: t, dir: os.Getenv("OVERGO_WEBUI_LANE_SCREENS")}

	// The conversation's states, over the fixture generator, with one tab's read failing.
	store := overgodbtest.Open(t, t.TempDir())
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{}))
	defer handler.Close()
	publishBrowserLaneOperations(t, handler)
	server := httptest.NewServer(http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		if request.URL.Path == "/runs" {
			writeError(response, http.StatusInternalServerError, "internal_error", "the store did not answer")
			return
		}
		handler.ServeHTTP(response, request)
	}))
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('#panel-chat.active .composer textarea') && overgo.api.inFlight() === 0`)
	check(`(() => {
  window.stateSend = (text) => { const input = document.querySelector('#panel-chat .composer textarea'); input.value = text; input.dispatchEvent(new Event('input', { bubbles: true })); document.querySelector('#panel-chat .send-button').click(); return true; };
  window.stateReplies = () => document.querySelectorAll('#panel-chat .chat-log .msg.assistant').length;
  return stateSend('What does a learning rate do?');
})()`)
	// The send control is given back a moment after the reply's last request ends, and a click before then sends nothing.
	settle(`stateReplies() === 1 && !document.querySelector('#panel-chat .cursor') && overgo.api.inFlight() === 0 && !document.querySelector('#panel-chat .send-button').disabled`)
	check(`stateSend('And what happens when it is too high?')`)
	settle(`stateReplies() === 2 && !document.querySelector('#panel-chat .cursor') && overgo.api.inFlight() === 0`)
	shooter.shoot(ctx, browser, "state-conversation")

	check(`(() => { document.querySelector('#settings-toggle').click(); return document.querySelector('#settings-dialog').open; })()`)
	shooter.shoot(ctx, browser, "state-settings")
	check(`(() => { document.querySelector('#settings-dialog').close(); return !document.querySelector('#settings-dialog').open; })()`)

	settle(`!!document.querySelector('.activity-summary')`)
	check(`(() => { document.querySelector('.activity-summary').click(); return document.querySelector('.activity-dialog').open; })()`)
	shooter.shoot(ctx, browser, "state-activity")
	check(`(() => { document.querySelector('.activity-dialog').close(); return !document.querySelector('.activity-dialog').open; })()`)

	check(`(() => { location.hash = 'generation'; return true; })()`)
	settle(`!!document.querySelector('#panel-generation.active .workspace-refusal')`)
	shooter.shoot(ctx, browser, "state-refusal")

	check(`(() => { location.hash = 'runs'; return true; })()`)
	settle(`!!document.querySelector('#panel-runs.active .err-banner') && overgo.api.inFlight() === 0`)
	shooter.shoot(ctx, browser, "state-failure")
	testcheck.NoError(t, browser.Close())

	// The Generate tab while a run is held at a step, and after its picture stands.
	release := make(chan struct{})
	fixture := newMOSSGenerationFixture(t, func(ctx context.Context, _ artifact.Repository, _ modelrecipe.CapabilityEvidenceSelection, _ latentimage.Request) error {
		processmeasure.Stepped(ctx, 3, 8)
		select {
		case <-release:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	registered := serveTestRequest(fixture.handler, http.MethodPost, "/library/register", `{"kind":"model","path":`+string(testcheck.Must(json.Marshal(fixture.root))(t))+`}`)
	if registered.Code != http.StatusOK {
		t.Fatalf("register: %d %s", registered.Code, registered.Body)
	}
	generation := httptest.NewServer(fixture.handler)
	defer generation.Close()
	defer fixture.handler.Close()
	ctx, page, check, settle := openBrowserLeg(t, generation.URL+"/#generation")
	defer page.Close()
	settle(`!!document.querySelector('#panel-generation.active .workflow-task + .control-grid > label.control')`)
	check(`(() => {
  const panel = document.querySelector('#panel-generation');
  const prompt = [...panel.querySelectorAll('label.control')].find(label => label.querySelector('span').textContent === 'prompt').querySelector('textarea,input');
  prompt.value = 'a lighthouse at dusk';
  prompt.dispatchEvent(new Event('input', { bubbles: true }));
  window.stateRun = () => [...panel.querySelectorAll('button')].find(button => button.textContent === 'Run');
  stateRun().click();
  return true;
})()`)
	settle(`(() => { const shown = document.querySelector('#panel-generation .workflow-progress'); return !!shown && !shown.hidden && shown.value === 3 && shown.max === 8; })()`)
	shooter.shoot(ctx, page, "state-generate-running")
	close(release)
	settle(`(() => { const picture = document.querySelector('#panel-generation .workbench-output'); return !!picture && picture.complete && picture.naturalWidth > 0 && !stateRun().disabled; })()`)
	shooter.shoot(ctx, page, "state-generate-finished")

	for _, finding := range shooter.findings {
		t.Error(finding)
	}
	webuilane.Leg(t, "every-state", "captured %d states at %d viewports under %d colour schemes with %d layout findings",
		shooter.states, len(webuilane.WalkViewports), len(webuilane.ColourSchemes), len(shooter.findings))
}
