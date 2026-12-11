package webuilane

import (
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAWaitAsksAgainWhileAFrameLoads holds a wait to a navigation the page started: a page read idle while the browser
// says a frame of it still loads is the document a reload is about to replace, and the wait asks again, of the new
// document, rather than end on it (2026-12-10: TestWebUIBrowserAgentSwitchMidTurn's wait after location.reload() read
// the old document idle, in a run of the lane); once no frame loads, an idle page ends the wait as before.
func TestAWaitAsksAgainWhileAFrameLoads(t *testing.T) {
	t.Parallel()
	socket, send := pageSide(t)
	send(`{"method":"Page.frameStartedLoading","params":{"frameId":"main"}}`,
		`{"id":1,"result":{"result":{"value":{"idle":"readyState complete, panels \"the page that asked to be reloaded\""}}}}`,
		`{"method":"Page.frameStoppedLoading","params":{"frameId":"main"}}`,
		`{"id":2,"result":{"result":{"value":true}}}`)
	testcheck.NoError(t, (&Browser{socket: socket}).Eventually(t.Context(), "reloaded"))
	socket, send = pageSide(t)
	send(`{"method":"Page.frameStartedLoading","params":{"frameId":"main"}}`, `{"method":"Page.frameStoppedLoading","params":{"frameId":"main"}}`,
		`{"id":1,"result":{"result":{"value":{"idle":"readyState complete, panels \"loaded\""}}}}`)
	if err := (&Browser{socket: socket}).Eventually(t.Context(), "false"); err == nil || !strings.Contains(err.Error(), "the page is idle") {
		t.Fatalf("a wait on an idle page whose frames have loaded ended %v; want it to end on the idle page", err)
	}
}
