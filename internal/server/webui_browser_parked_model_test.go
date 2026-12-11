package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/operation"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserShowsTheParkedModel: while a device run that fits only with the served model's memory released has
// the model parked, the top bar says so beside the model picker, with what the model is parked for, and the bar stays
// whole at every viewport; once the run ends and the model is back, the server's sessions event takes the tag away.
func TestWebUIBrowserShowsTheParkedModel(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the parked model leg uses Chromium through cmd/webui-lane")
	generator := &parkingGenerator{memoryOwnersGenerator: &memoryOwnersGenerator{fakeGenerator: &fakeGenerator{}, memory: testDeviceMemory()}}
	fixture := newResidentFitFixture(t, generator)
	started, through := make(chan struct{}), make(chan struct{})
	fixture.workspace.during = func(ctx context.Context) error {
		close(started)
		select {
		case <-through:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	server := httptest.NewServer(fixture.handler)
	defer server.Close()
	code, body, id := fixture.post(t, "/training/run", fixture.measured, "")
	if code != http.StatusAccepted {
		t.Fatalf("a 6 GiB run beside 10 GiB free: status=%d body=%s, want it accepted with the served model parked", code, body)
	}
	<-started
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`(() => { const tag = document.getElementById('model-parked'); return !tag.hidden && tag.textContent === 'parked for training run'; })()`)
	check(`document.getElementById('model-parked').title === 'The served model is off the device for a training run; requests to it wait until it is back'`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "parked-model")
		if err != nil || len(findings) != 0 {
			t.Errorf("%s: the top bar with the model parked: %v %v", viewport.Name, findings, err)
		}
	}
	close(through)
	if status := settled(t, fixture.handler, id); status.State != operation.StateCompleted {
		t.Fatalf("the parked run ended %s (%s), want it completed", status.State, status.Failure)
	}
	settle(`document.getElementById('model-parked').hidden`)
}
