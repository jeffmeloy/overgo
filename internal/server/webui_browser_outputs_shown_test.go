package server

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color/palette"
	"image/gif"
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserTheGenerateTabShowsAnOutputAsWhatItIs holds the Generate tab to showing a run's output as what it
// is (page-close/real-use). With real models a made clip had stood as a link to it, and a small model's picture as a
// dot a few pixels across. A picture too small to read at its own size is drawn larger, each of its pixels a square,
// and so is a clip that is a GIF, which is a picture that moves; a clip that is a video is an element that plays it
// over and over, without its sound until a person turns that on; a sound is an element that plays it once; an answer
// in words is its words; and each stored output is linked beneath what shows it. The outputs are the fixture's.
func TestWebUIBrowserTheGenerateTabShowsAnOutputAsWhatItIs(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the outputs-shown leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := media.config.Repository
	stored := func(data []byte, mediaType string) artifact.Content {
		return artifact.Content{Descriptor: artifact.Descriptor{ID: testutil.ArtifactBytesID(t, artifact.KindOutput, data), Size: uint64(len(data)), MediaType: mediaType}, Data: data}
	}
	// A picture sixteen pixels a side, a clip that is a GIF two pixels a side, bytes the store calls a video, and words.
	var moving bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&moving, &gif.GIF{Image: []*image.Paletted{image.NewPaletted(image.Rect(0, 0, 2, 2), palette.Plan9)}, Delay: []int{6}}))
	picture := stored(testcheck.Must(base64.StdEncoding.DecodeString(tinyPNGBase64(t)))(t), "image/png")
	clip, film := stored(moving.Bytes(), "image/gif"), stored([]byte("bytes the store calls a video"), "video/mp4")
	words := testcheck.Must(modelrecipe.TextAnswerContract.OwnedContentBytes([]byte("A small red boat on a calm lake.")))(t)
	named := func(kind artifact.Kind, name string) artifact.ID {
		return testutil.ArtifactID(t, kind, "outputs-shown-"+name)
	}
	filming, reading := named(artifact.KindRecipe, "clip-recipe"), named(artifact.KindRecipe, "read-recipe")
	pictureRun, clipRun, filmRun, readRun := named(artifact.KindRun, "picture-run"), named(artifact.KindRun, "clip-run"), named(artifact.KindRun, "film-run"), named(artifact.KindRun, "read-run")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "outputs-shown/fixture",
		Artifacts: []artifact.Descriptor{{ID: filming}, {ID: reading}, {ID: pictureRun}, {ID: clipRun}, {ID: filmRun}, {ID: readRun}},
		Contents:  []artifact.Content{picture, clip, film, words},
	}))(t)
	asked := func(name string) []workflowControl {
		return []workflowControl{{Name: name, Type: workflowControlText, Required: true}}
	}
	workspace.capabilities = append(workspace.capabilities,
		WorkflowCapability{Task: recipe.TaskVideoGen, Recipe: filming, Name: "fixture-filmer", Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.video"}}}, Controls: asked("prompt")},
		WorkflowCapability{Task: recipe.TaskVQA, Recipe: reading, Name: "fixture-reader", Outputs: []recipe.Output{{Name: "answer", Data: recipe.DataText}},
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "answer", Module: "test.read"}}}, Controls: asked("question")})
	answers := func(task recipe.Task, run artifact.ID, output artifact.Content) {
		workspace.mu.Lock()
		defer workspace.mu.Unlock()
		workspace.completion[task] = operation.Completion{Run: run, Outputs: []artifact.ID{output.Descriptor.ID}}
	}
	answers(recipe.TaskImageGen, pictureRun, picture)
	answers(recipe.TaskVideoGen, clipRun, clip)
	answers(recipe.TaskVQA, readRun, words)
	picturing, speaking := workspace.capabilities[0].Recipe, workspace.capabilities[1].Recipe
	server := httptest.NewServer(media)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()
	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"]')`)
	check(`(() => {
  window.panel = () => document.querySelector('#panel-generation');
  window.result = () => panel().querySelector('.workflow-result');
  window.required = () => [...panel().querySelectorAll('.control-grid textarea[required], .control-grid input.text[required]')];
  window.linked = () => result().querySelectorAll('.artifact-links a').length;
  // legible is a picture or a playing clip that has loaded and is drawn wide enough to read.
  window.legible = (shown) => !!shown && shown.classList.contains('workbench-output-small') && shown.getBoundingClientRect().width >= 96;
  return true;
})()`)
	// ran picks a capability, gives its one required control words, and presses Run.
	ran := func(capability artifact.ID) {
		t.Helper()
		check(`(() => {
  const picker = panel().querySelector('[aria-label="capability"]');
  picker.value = ` + "`" + capability.String() + "`" + `; picker.dispatchEvent(new Event('change', { bubbles: true }));
  return picker.value === ` + "`" + capability.String() + "`" + `;
})()`)
		settle(`required().length === 1`)
		check(`(() => {
  required()[0].value = 'a small red boat'; required()[0].dispatchEvent(new Event('input', { bubbles: true }));
  [...panel().querySelectorAll('button')].find((button) => button.textContent === 'Run').click();
  return true;
})()`)
	}
	captured := func(name string) {
		t.Helper()
		for _, viewport := range webuilane.ScreenViewports {
			findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, name)
			if err != nil || len(findings) != 0 {
				t.Fatalf("%s at %s: %v %v", name, viewport.Name, findings, err)
			}
		}
	}

	// A picture sixteen pixels a side is drawn larger.
	ran(picturing)
	settle(`((shown) => legible(shown) && shown.complete && shown.naturalWidth === 16)(result().querySelector('img.workbench-output[alt="Generated picture"]'))`)
	captured("output-picture")

	// A clip that is a GIF is a picture, drawn larger as a small picture is, with its stored output linked beneath.
	ran(filming)
	settle(`((shown) => legible(shown) && shown.complete && shown.naturalWidth === 2)(result().querySelector('img.workbench-output[alt="Generated clip"]')) && linked() === 1 && !result().querySelector('video')`)

	// A clip that is a video is an element that plays it over and over, silent until a person turns its sound on.
	answers(recipe.TaskVideoGen, filmRun, film)
	ran(filming)
	settle(`((shown) => !!shown && shown.controls && shown.loop && shown.muted && shown.autoplay)(result().querySelector('.workbench-outputs video[aria-label="Generated clip"]')) && linked() === 1 && !result().querySelector('img')`)

	// A sound is an element that plays it once.
	ran(speaking)
	settle(`((shown) => !!shown && shown.controls && !shown.loop && !shown.autoplay)(result().querySelector('.workbench-outputs audio[aria-label="Generated sound"]')) && linked() === 1`)
	captured("output-sound")

	// An answer in words is its words.
	ran(reading)
	settle(`!!result().querySelector('p') && result().querySelector('p').textContent === 'A small red boat on a calm lake.' && linked() === 1`)
	check(`window.overgo.errors.length === 0`)
	webuilane.Leg(t, "outputs-shown", "from the Generate tab a picture sixteen pixels a side and a clip that is a GIF two pixels a side were each drawn larger, a clip the store calls a video and a sound were each given an element that plays it, the clip over and over and silent, and an answer in words stood as its words, each with its stored output linked beneath")
}
