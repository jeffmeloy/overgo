package server

import (
	"context"
	"net/http/httptest"
	"net/url"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserTaskNavigation follows the task headings and returns to an unfinished conversation.
func TestWebUIBrowserTaskNavigation(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "task navigation uses Chromium")
	handler := screensHandler(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#chat")
	defer browser.Close()
	testcheck.NoError(t, browser.SetViewport(ctx, 1280, 800))
	settle(webuilane.TabBuilt("chat") + ` && !!document.querySelector(".composer textarea")`)
	check(`(() => {
  const input = document.querySelector(".composer textarea");
  input.value = "unfinished draft";
  input.dispatchEvent(new Event("input", { bubbles: true }));
  document.querySelector("#workbench-toggle").click();
  const groups = [...document.querySelectorAll("#sections .section")];
  window.goTask = name => groups.find(button => button.textContent === name).focus();
  window.currentPlace = () => document.querySelector('#sections .tab[aria-current="page"]');
  return groups.map(node => node.textContent).join("/") === "Home/Create/Library/Experiments/System"
    && [...document.querySelectorAll("#sections .tab")].every(tab => document.getElementById(tab.getAttribute("aria-controls")))
    && currentPlace().textContent === "Chat";
})()`)
	check(`(() => { goTask("Experiments"); return true; })()`)
	pressKey(t, ctx, browser, "Enter", 13)
	settle(webuilane.TabBuilt("runs") + ` && currentPlace()?.textContent === "Runs"`)
	check(`currentPlace().parentElement.querySelector(".section").getAttribute("aria-expanded") === "true"`)
	check(`(() => { goTask("Home"); return true; })()`)
	pressKey(t, ctx, browser, "Enter", 13)
	settle(webuilane.TabBuilt("chat") + ` && currentPlace()?.textContent === "Chat"`)
	check(`document.querySelector(".composer textarea").value === "unfinished draft" && !overgo.errors.length`)
}

func savedAddress(run, base runrecord.Run) string {
	values := url.Values{"run": {run.ID.String()}, "output": {run.Outputs[0].String()}}
	if base.ID.Valid() {
		values.Set("base", base.ID.String())
		values.Set("baseOutput", base.Outputs[0].String())
	}
	return "/#runs?" + values.Encode()
}

const savedClipsReady = `(() => {
  const clips = [...document.querySelectorAll("#panel-runs.active .ab-clip-video")];
  return clips.length === 2 && clips.every(v => v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && v.duration > 0);
})()`

// TestWebUIBrowserResultHistory reopens a pair from its address in a fresh page and refuses a foreign output.
func TestWebUIBrowserResultHistory(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "saved runs use Chromium")
	handler, workspace, a, b := savedClips(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+savedAddress(b, a))
	defer browser.Close()
	settle(webuilane.TabBuilt("runs"))
	check(`document.querySelectorAll(".saved-run").length === 2`)
	settle(savedClipsReady)
	check(`(() => {
  const pair = [...document.querySelectorAll(".saved-run")];
  const clips = [...document.querySelectorAll("#panel-runs .ab-compare video")];
  return pair[0].dataset.run === "` + a.ID.String() + `" && pair[1].dataset.run === "` + b.ID.String() + `"
    && clips[0].dataset.output === "` + a.Outputs[0].String() + `" && clips[1].dataset.output === "` + b.Outputs[0].String() + `"
    && !document.querySelector("#panel-runs .ab-compare select") && document.querySelector(".run-review").textContent.includes("prompt · changed");
})()`)
	check(`(async () => {
  const bar = document.querySelector("#panel-runs .ab-scrub"), clips = [...document.querySelectorAll("#panel-runs video")];
  const sought = clips.map(v => new Promise(resolve => v.addEventListener("seeked", resolve, { once: true })));
  bar.value = "500"; bar.dispatchEvent(new Event("input"));
  await Promise.all(sought);
  // Each clip has 16 frames at 16 fps. Chromium reports a container duration of 17/16 s
  // and snaps the requested midpoint to a frame, so check the actual frame on both sides.
  if (clips.length !== 2 || !clips.every(v => !v.seeking && Math.round(v.currentTime * 16) === 8)
      || clips[0].currentTime !== clips[1].currentTime)
    throw new Error(JSON.stringify(clips.map(v => [v.duration, v.currentTime, v.seeking, v.paused, bar.value])));
  return true;
})()`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "saved-comparison")
		if err != nil || len(findings) != 0 {
			t.Errorf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	check(`(() => { const query = new URLSearchParams(location.hash.split("?")[1]);
  query.set("output", query.get("baseOutput")); location.hash = "runs?" + query; return true; })()`)
	settle(`!!document.querySelector("#panel-runs .err-banner")`)
	check(`!document.querySelector("#panel-runs .run-review") && !overgo.errors.length`)
	workspace.mu.Lock()
	defer workspace.mu.Unlock()
	if len(workspace.executed) != 0 {
		t.Fatalf("review started %v", workspace.executed)
	}
}

// TestWebUIBrowserWorkbenchJourney runs a clip, follows its saved result, selects another run and edits its settings.
func TestWebUIBrowserWorkbenchJourney(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the workbench journey uses Chromium")
	handler, workspace, a, b := savedClips(t)
	defer handler.Close()
	workspace.completion[recipe.TaskVideoGen] = operation.Completion{Run: a.ID, Outputs: a.Outputs}
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(webuilane.TabBuilt("generation"))
	check(`(() => {
  const panel = document.querySelector("#panel-generation");
  const field = panel.querySelector(".control-grid [required]");
  field.value = "clip one"; field.dispatchEvent(new Event("input", { bubbles: true }));
  [...panel.querySelectorAll("button")].find(button => button.textContent === "Run").click();
  return true;
})()`)
	settle(`!!document.querySelector("#panel-generation .run-link") && !!document.querySelector("#panel-generation .workbench-outputs video")`)
	check(`(() => { document.querySelector("#panel-generation .run-link").click(); return true; })()`)
	settle(`!!document.querySelector("#panel-runs.active .saved-run")`)
	check(`(() => { [...document.querySelectorAll(".run-review button")].find(b => b.textContent === "Use as A").click(); return true; })()`)
	settle(`document.querySelector(".run-review")?.textContent.includes("A is selected")`)
	check(`(() => { document.querySelector('#panel-runs button[data-run="` + b.ID.String() + `"]').click(); return true; })()`)
	settle(savedClipsReady)
	testcheck.NoError(t, browser.Call(ctx, "Page.reload", nil, nil))
	settle(savedClipsReady)
	check(`(() => { document.querySelectorAll(".saved-run")[1].querySelector("button").click(); return true; })()`)
	settle(`document.querySelector("#panel-generation.active .control-grid [required]")?.value === "clip two"`)
	check(`document.activeElement.value === "clip two" && !overgo.errors.length`)
	workspace.mu.Lock()
	defer workspace.mu.Unlock()
	if len(workspace.executed) != 1 {
		t.Fatalf("one submission followed by a draft ran %v", workspace.executed)
	}
}

// TestWebUIBrowserExperimentReview keeps a measured attempt and its evaluation separate from recipe-wide readings.
func TestWebUIBrowserExperimentReview(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "experiment review uses Chromium")
	handler, _, a, b := savedClips(t)
	defer handler.Close()
	store := handler.config.Repository
	model := testutil.ArtifactID(t, artifact.KindModel, "video-model")
	dataset := testutil.ArtifactID(t, artifact.KindDataset, "quality-cases")
	observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
		Model: model, Recipe: b.Recipe, Environment: b.Environment, Task: recipe.TaskVideoGen,
		Run: b.ID, Outcome: b.Outcome, StartedUnixNS: 1, MeasuredNS: b.MeasuredNS,
		Resources: runrecord.ServingResources{PeakDeviceBytes: 3 << 20},
	}))(t)
	evaluation := testcheck.Must(runrecord.NewEvaluation(b.Recipe, b.ID, dataset, []runrecord.Metric{
		{Name: "psnr", Value: 36.5, Unit: "dB", Direction: runrecord.DirectionMaximize},
	}))(t)
	matched := testcheck.Must(runrecord.NewBoundRun(b.Recipe, b.Outcome, b.Inputs, a.Outputs, "", b.CodeCommit, b.Environment, 500000000, nil))(t)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key: "experiment/results", Artifacts: []artifact.Descriptor{{ID: model}, {ID: dataset}},
		Contents: []artifact.Content{testcheck.Must(observation.Content())(t), testcheck.Must(evaluation.Content())(t), testcheck.Must(matched.Content())(t)},
		Lineage:  append(append(observation.Lineage(), evaluation.Lineage()...), matched.Lineage()...),
	}))(t)
	handler.config.Scorecard = func(context.Context, *overgodb.Store, *discovery.Memo) ([]ScorecardRow, error) {
		return []ScorecardRow{{Model: model, Recipe: b.Recipe, Name: "video-model", Task: string(recipe.TaskVideoGen), Cells: []ScorecardCell{
			{Metric: "held-out-quality", Value: 31.5, Measure: "psnr"}, {Metric: "first-output", Value: 212, Unit: "ms"},
		}}}, nil
	}
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+savedAddress(b, a))
	defer browser.Close()
	for _, pair := range []struct {
		base    runrecord.Run
		message string
	}{{a, "The requests differ"}, {matched, "The request and environment match"}} {
		if pair.base.ID != a.ID {
			check(`(() => { location.hash = "` + savedAddress(b, pair.base)[1:] + `"; return true; })()`)
		}
		settle(`document.querySelector(".saved-run")?.dataset.run === "` + pair.base.ID.String() + `"`)
		check(`(() => { [...document.querySelectorAll(".run-review button")].find(b => b.textContent === "Review evidence").click(); return true; })()`)
		settle(`!!document.querySelector('.run-review a[href="#scorecard"]')`)
		check(`(() => { const text = document.querySelector(".run-review").textContent;
  return text.split("31.5 psnr").length === 2 && ["` + pair.message + `","A + B","Not recorded","cpu","3.00 MB","1.20 s","36.5 dB","31.5 psnr","212.0 ms","unavailable"].every(word => text.includes(word))
    && !overgo.errors.length; })()`)
	}
	emulateMedia(t, ctx, browser, "prefers-color-scheme", "dark")
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "saved-evidence")
		if err != nil || len(findings) != 0 {
			t.Errorf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	check(`(() => { document.querySelector('.run-review a[href="#scorecard"]').click(); return true; })()`)
	settle(`!!document.querySelector("#panel-library.active .view-chooser") && location.hash === "#scorecard"`)
}
