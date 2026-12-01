package server

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http/httptest"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserVideoShowsWhatMadeAClip holds video-page/made-from: a clip run shows what made it
// (its prompt, start picture, source clip, seed, and preset), reading the run's recorded request even
// when the page reloads mid-run and the form changes, and offers each value back to the form.
func TestWebUIBrowserVideoShowsWhatMadeAClip(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "video-page/made-from runs in Chromium through cmd/webui-lane")
	mediaHandler, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := mediaHandler.config.Repository

	sourceClipData := syntheticPlayableMP4Variant(t, 160, 120, 12, 16, false)
	outputClipData := syntheticPlayableMP4Variant(t, 160, 120, 16, 16, true)
	sourceClipID := testutil.ArtifactBytesID(t, artifact.KindFile, sourceClipData)
	outputClipID := testutil.ArtifactBytesID(t, artifact.KindOutput, outputClipData)

	canvas := image.NewRGBA(image.Rect(0, 0, 16, 16))
	canvas.Set(4, 4, color.RGBA{R: 220, G: 120, B: 40, A: 255})
	var startPNG bytes.Buffer
	testcheck.NoError(t, png.Encode(&startPNG, canvas))
	startPicID := testutil.ArtifactBytesID(t, artifact.KindFile, startPNG.Bytes())

	videoRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-made-from-recipe")
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	envContent := testcheck.Must(env.Content())(t)

	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "video-made-from/fixture",
		Artifacts: []artifact.Descriptor{{ID: videoRecipe}},
		Contents: []artifact.Content{
			envContent,
			{Descriptor: artifact.Descriptor{ID: startPicID, Size: uint64(startPNG.Len()), MediaType: media.PNGMediaType}, Data: startPNG.Bytes()},
			{Descriptor: artifact.Descriptor{ID: sourceClipID, Size: uint64(len(sourceClipData)), MediaType: media.MP4MediaType}, Data: sourceClipData},
			{Descriptor: artifact.Descriptor{ID: outputClipID, Size: uint64(len(outputClipData)), MediaType: media.MP4MediaType}, Data: outputClipData},
		},
	}))(t)

	workspace.capabilities = []WorkflowCapability{{
		Task:    recipe.TaskVideoGen,
		Recipe:  videoRecipe,
		Name:    "fixture-video-made-from",
		Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
		Stages:  []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.video"}}},
		Controls: []workflowControl{
			{Name: "prompt", Type: workflowControlText, Required: true},
			{Name: "start_image", Label: "start image", Type: workflowControlArtifact, Media: "image"},
			{Name: "source_artifact", Label: "source clip", Type: workflowControlArtifact, Media: "video"},
			{Name: "seed", Type: workflowControlInteger},
			{Name: "preset", Type: workflowControlText, Choices: []string{"fast", "quality"}, Names: map[string]string{"fast": "Fast", "quality": "Quality"}},
		},
	}}

	started := make(chan struct{})
	release := make(chan struct{})
	var startOnce sync.Once
	workspace.answer = func(_ WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		startOnce.Do(func() { close(started) })
		<-release
		reqID := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, input))(t)
		reqContent := artifact.Content{
			Descriptor: artifact.Descriptor{ID: reqID, Size: uint64(len(input)), MediaType: "application/json"},
			Data:       bytes.Clone(input),
		}
		run := testcheck.Must(runrecord.NewBoundRun(
			videoRecipe,
			runrecord.OutcomeSucceeded,
			[]artifact.ID{reqID},
			[]artifact.ID{outputClipID},
			"",
			"0123456789abcdef0123456789abcdef01234567",
			env.ID,
			1_400_000_000,
			nil,
		))(t)
		runContent := testcheck.Must(run.Content())(t)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{
			Key:      "video-made-from/run",
			Contents: []artifact.Content{reqContent, runContent},
			Lineage:  run.Lineage(),
		}))(t)
		return operation.Completion{Run: run.ID, Outputs: []artifact.ID{outputClipID}}, true
	}

	server := httptest.NewServer(mediaHandler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()

	const bench = `(() => {
  const panel = document.querySelector('#panel-generation');
  window.bench = {
    panel,
    field: (name) => [...panel.querySelectorAll('label.control')].find((l) => l.querySelector('span')?.textContent === name)?.querySelector('input,select,textarea'),
    button: (text) => [...panel.querySelectorAll('button')].find((b) => b.textContent === text),
    set: (input, value) => { input.value = value; input.dispatchEvent(new Event('input', { bubbles: true })); input.dispatchEvent(new Event('change', { bubbles: true })); },
  };
  return true;
})()`

	const wantPrompt = "a red train crossing a misty valley at sunrise"
	startPicJSON := string(testcheck.Must(json.Marshal(startPicID.String()))(t))
	sourceClipJSON := string(testcheck.Must(json.Marshal(sourceClipID.String()))(t))
	promptJSON := string(testcheck.Must(json.Marshal(wantPrompt))(t))

	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"] option')`)
	check(bench)
	check(`(() => {
  bench.set(bench.field('prompt'), ` + promptJSON + `);
  bench.set(bench.field('start image'), ` + startPicJSON + `);
  bench.set(bench.field('source clip'), ` + sourceClipJSON + `);
  bench.set(bench.field('seed'), '42');
  bench.set(bench.field('preset'), 'quality');
  bench.button('Run').click();
  return true;
})()`)

	select {
	case <-started:
	case <-t.Context().Done():
		t.Fatal("video run did not start")
	}

	// Reload mid-run; the tab resumes following the live video operation with no in-memory sent input.
	check(`(() => { setTimeout(() => location.reload(), 0); return true; })()`)
	settle(`!window.bench && ` + webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"] option')`)
	check(bench)
	settle(`bench.button('Run').disabled`)

	// Alter the form while the run is still active so the finished view must come from the recorded request.
	check(`(() => {
  bench.set(bench.field('prompt'), 'unrelated draft text');
  bench.set(bench.field('start image'), '');
  bench.set(bench.field('source clip'), '');
  bench.set(bench.field('seed'), '999');
  bench.set(bench.field('preset'), 'fast');
  return true;
})()`)

	close(release)
	settle(`(() => {
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  return !!v && v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !bench.button('Run').disabled && !!bench.panel.querySelector('section.prompts-used');
})()`)

	// Verify what made the clip is shown from the recorded request, and each value is offered back to the form.
	check(`(() => {
  const used = bench.panel.querySelector('section.prompts-used');
  if (!used) throw new Error('missing made-from section');
  const read = (key) => used.querySelector('[data-made-from="' + key + '"] pre')?.textContent;
  if (read('prompt') !== ` + promptJSON + `) throw new Error('prompt=' + read('prompt'));
  if (read('start_image') !== ` + startPicJSON + `) throw new Error('start_image=' + read('start_image'));
  if (read('source_artifact') !== ` + sourceClipJSON + `) throw new Error('source_artifact=' + read('source_artifact'));
  if (read('seed') !== '42') throw new Error('seed=' + read('seed'));
  if (read('preset') !== 'Quality') throw new Error('preset=' + read('preset'));
  if (!used.querySelector('[data-made-from="start_image"] img.picture-thumb')) throw new Error('missing start picture thumbnail');

  bench.button('Use as the prompt').click();
  bench.button('Use as start image').click();
  bench.button('Use as source clip').click();
  bench.button('Use this seed').click();
  bench.button('Use this preset').click();

  if (bench.field('prompt').value !== ` + promptJSON + `) throw new Error('restored prompt=' + bench.field('prompt').value);
  if (bench.field('start image').value !== ` + startPicJSON + `) throw new Error('restored start_image=' + bench.field('start image').value);
  if (bench.field('source clip').value !== ` + sourceClipJSON + `) throw new Error('restored source_artifact=' + bench.field('source clip').value);
  if (bench.field('seed').value !== '42') throw new Error('restored seed=' + bench.field('seed').value);
  if (bench.field('preset').value !== 'quality') throw new Error('restored preset=' + bench.field('preset').value);
  return true;
})()`)

	for _, viewport := range webuilane.ScreenViewports {
		testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, viewport))
		for _, finding := range testcheck.Must(browser.LayoutAudit(ctx))(t) {
			t.Errorf("%s: video made-from layout: %s", viewport.Name, finding)
		}
	}
	check(`window.overgo.errors.length === 0`)
	webuilane.Leg(t, "video-made-from", "Video clip showed its recorded prompt, start picture, source clip, seed, and preset after mid-run reload and offered each back to the form")
}
