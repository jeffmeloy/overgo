package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicestats"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// Keep the second picture in Jobs until its own request is cancelled.
type heldDraw struct {
	*nativeMediaWorkspace
	calls atomic.Int32
}

func (w *heldDraw) ExecuteWorkflow(ctx context.Context, kind WorkflowKind, c WorkflowCapability, input json.RawMessage, reporter operation.Reporter) (operation.Completion, error) {
	if w.calls.Add(1) == 1 {
		return w.nativeMediaWorkspace.ExecuteWorkflow(ctx, kind, c, input, reporter)
	}
	total := uint64(5)
	reporter.Progress(2, &total)
	<-ctx.Done()
	return operation.Completion{Run: w.completion[c.Task].Run}, ctx.Err()
}

func TestWebUIBrowserStudioRenderQueue(t *testing.T) {
	// Serial: studioFixture sets the data root for FFmpeg.
	requireWebUILane(t, "BookStudio render queue uses Chromium through cmd/webui-lane")
	h, create := studioFixture(t)
	ws := &heldDraw{nativeMediaWorkspace: h.config.Workflows.(*nativeMediaWorkspace)}
	h.config.Workflows = ws
	h.host.deviceMemory = func(context.Context) (devicestats.DeviceMemory, error) {
		return devicestats.DeviceMemory{TotalBytes: 8 << 30, FreeBytes: 3 << 30}, nil
	}
	lease, ok := h.sessions.TryLease(-1)
	if !ok {
		t.Fatal("could not occupy the served model")
	}
	defer lease.Release()
	create = strings.Replace(create, `,
{"id":"b","opens"`, `]},{"id":"sc2","chapter":1,"place":"jetty","shots":[{"id":"b","opens"`, 1)
	post := func(path, body string, status int) {
		t.Helper()
		requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/"+path, body), status)
	}
	post("create", create, http.StatusOK)
	model := testutil.ArtifactID(t, artifact.KindModel, "studio-draw")
	testcheck.Must(h.repository.Commit(t.Context(), artifact.Batch{Key: "studio/model", Artifacts: []artifact.Descriptor{{ID: model}}}))(t)
	record := func(width int, size, peak uint64, start int64) {
		t.Helper()
		testcheck.Must(runrecord.PublishServingObservation(t.Context(), h.repository, runrecord.ServingObservation{
			Model: model, Recipe: ws.capabilities[0].Recipe, Environment: h.environment.ID, Task: recipe.TaskImageGen, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: start, MeasuredNS: uint64(7 * time.Second), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(2 * time.Second)}},
			Preset: media.Preset{Width: width, Height: 768, Steps: 4, Sampler: "fixture"}, Usage: runrecord.ServingUsage{OutputBytes: size},
			Resources: runrecord.ServingResources{PeakDeviceBytes: peak},
		}))(t)
	}
	// Even a successful run of this recipe at a different size cannot price the picture.
	record(512, 1, 1, 1)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	ready := func() {
		t.Helper()
		settle(`laneShown(document.querySelector('#panel-bookstudio [aria-label="how the film goes"]'))`)
		check(`(() => {
			window.panel = document.querySelector('#panel-bookstudio');
			window.queue = panel.querySelector('[aria-label="Render queue"]');
			window.press = text => [...panel.querySelectorAll("button")].find(b => b.textContent.startsWith(text) && laneShown(b));
			return !!queue && laneShown(queue);
		})()`)
	}
	ready()
	check(`queue.textContent.includes("GPU busy") && queue.textContent.includes("Cold unknown") && queue.textContent.includes("Warm unknown")`)
	testcheck.NoError(t, lease.Release())
	// The measured output exceeds the entire test volume, without filling it.
	record(1344, 1<<60, 4<<30, 2)
	check(`(press("Refresh resources").click(), true)`)
	settle(`queue.textContent.includes("Free storage") && queue.textContent.includes("Free GPU memory") && press("Make the film").disabled`)
	check(`queue.textContent.includes("Cold 7.00 s") && queue.textContent.includes("Warm 5.00 s") && !queue.textContent.includes("GPU busy")`)
	// A client that bypasses the disabled button cannot spend those resources.
	post("make", `{"film":"crossing","shot":"a"}`, http.StatusOK)
	if left := studioRun(t, h); !strings.Contains(left, "Free storage") || ws.calls.Load() != 0 {
		t.Fatalf("insufficient room left %q with %d calls", left, ws.calls.Load())
	}
	record(1344, 1024, 1<<30, 3)
	check(`(press("Refresh resources").click(), true)`)
	settle(`!press("Make the film").disabled && queue.textContent.includes("1.00 KB")`)
	check(`(press("Make only this shot").click(), true)`)
	settle(`queue.textContent.includes("Shot a") && queue.textContent.includes("2 / 5") && !!press("Stop")`)
	check(`(() => {
		press("b ·").click();
		[...panel.querySelectorAll("summary")].find(s => s.textContent==="What happens in the shot").click();
		const action = panel.querySelector('[aria-label="What happens"]');
		action.focus(); action.value = "Tomas waves."; action.dispatchEvent(new Event("change", {bubbles:true}));
		return true;
	})()`)
	settle(`!!press("Undo the last change") && queue.textContent.includes("Shot a")`)
	before := testcheck.Must(h.studio.State(ctx, "crossing"))(t)
	if before.Script.Scenes[1].Shots[0].Action != "Tomas waves." || len(before.Made) != 1 || !before.Run.Running {
		t.Fatalf("editing another scene during the draw: %+v", before)
	}
	var job string
	testcheck.NoError(t, browser.Evaluate(ctx, `queue.dataset.job`, &job))
	if job == "" {
		t.Fatal("render has no stop identity")
	}
	testcheck.NoError(t, browser.Reload(ctx))
	ready()
	settle(`queue.dataset.job === "` + job + `" && queue.textContent.includes("2 / 5")`)
	check(`(press("View job").click(), true)`)
	settle(`document.querySelector('[aria-label="Operation details"]')?.textContent.includes("2 / 5")`)
	check(`(document.querySelector('[aria-label="Close activity"]').click(), press("Stop").click(), true)`)
	settle(`panel.textContent.includes("it was stopped") && !!press("Make the film")`)
	post("make", `{"film":"crossing","revision":1}`, http.StatusConflict)
	check(`(press("Make only this shot").click(),true)`)
	settle(`queue.dataset.job !== "` + job + `" && queue.textContent.includes("2 / 5")`)
	post("stop", `{"film":"crossing","job":"`+job+`"}`, http.StatusConflict)
	post("stop", `{"film":"crossing"}`, http.StatusConflict)
	after := testcheck.Must(h.studio.State(ctx, "crossing"))(t)
	if !after.Run.Running || ws.calls.Load() != 3 {
		t.Fatalf("stale request affected replacement job: %+v, %d calls", after.Run, ws.calls.Load())
	}
	for key, made := range before.Made {
		if after.Made[key].File != made.File {
			t.Fatalf("lost %s on stop", key)
		}
		testcheck.Must(artifact.RequireTypedContent(ctx, h.repository, made.File))(t)
	}
	check(`(press("Stop").click(), true)`)
	settle(`panel.textContent.includes("it was stopped") && !press("Stop")`)
}
