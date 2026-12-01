package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"net/http/httptest"
	"strconv"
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

// TestWebUIBrowserVideoEditsAClipItHolds holds video-page/edit-clip:
//   - "Edit this clip" under a held clip opens LiveEdit with that clip's stored identity directly
//     (never re-uploading bytes), the edited clip plays side by side beside its source in A/B compare,
//     and the edited clip itself can be edited again.
//   - Dropping two clips into LiveEdit's source clip slot while both upload chooses and sends the
//     second clip (chosen last), even when the first upload finishes first (SQA-492).
func TestWebUIBrowserVideoEditsAClipItHolds(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "video-page/edit-clip runs in Chromium through cmd/webui-lane")
	mediaHandler, workspace, _, _ := nativeMediaProtocolFixture(t)
	mediaHandler.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	store := mediaHandler.config.Repository

	baseClipData := syntheticPlayableMP4Variant(t, 160, 120, 12, 16, false)
	editedClip1Data := syntheticPlayableMP4Variant(t, 160, 120, 16, 16, true)
	editedClip2Data := syntheticPlayableMP4Variant(t, 160, 120, 10, 16, false)
	firstUploadData := syntheticPlayableMP4Variant(t, 128, 96, 8, 16, false)
	lastUploadData := syntheticPlayableMP4Variant(t, 128, 96, 10, 16, true)

	baseClipID := testutil.ArtifactBytesID(t, artifact.KindOutput, baseClipData)
	editedClip1ID := testutil.ArtifactBytesID(t, artifact.KindOutput, editedClip1Data)
	editedClip2ID := testutil.ArtifactBytesID(t, artifact.KindOutput, editedClip2Data)
	firstUploadID := testutil.ArtifactBytesID(t, artifact.KindFile, firstUploadData)
	lastUploadID := testutil.ArtifactBytesID(t, artifact.KindFile, lastUploadData)

	wanRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-edit-clip-wan-recipe")
	liveEditRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-edit-clip-liveedit-recipe")
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	envContent := testcheck.Must(env.Content())(t)

	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "video-edit-clip/fixture",
		Artifacts: []artifact.Descriptor{{ID: wanRecipe}, {ID: liveEditRecipe}},
		Contents: []artifact.Content{
			envContent,
			{Descriptor: artifact.Descriptor{ID: baseClipID, Size: uint64(len(baseClipData)), MediaType: media.MP4MediaType}, Data: baseClipData},
			{Descriptor: artifact.Descriptor{ID: editedClip1ID, Size: uint64(len(editedClip1Data)), MediaType: media.MP4MediaType}, Data: editedClip1Data},
			{Descriptor: artifact.Descriptor{ID: editedClip2ID, Size: uint64(len(editedClip2Data)), MediaType: media.MP4MediaType}, Data: editedClip2Data},
		},
	}))(t)

	workspace.capabilities = []WorkflowCapability{
		{
			Task:    recipe.TaskVideoGen,
			Recipe:  wanRecipe,
			Name:    "fixture-wan",
			Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
			Stages:  []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.wan"}}},
			Controls: []workflowControl{
				{Name: "prompt", Type: workflowControlText, Required: true},
			},
		},
		{
			Task:    recipe.TaskVideoGen,
			Recipe:  liveEditRecipe,
			Name:    "fixture-liveedit",
			Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
			Stages:  []recipe.Stage{{Node: recipe.Node{ID: "edit", Module: "test.liveedit"}}},
			Controls: []workflowControl{
				{Name: "prompt", Type: workflowControlText, Required: true},
				{Name: "source_artifact", Label: "source clip", Type: workflowControlArtifact, Media: "video", Required: true},
			},
		},
	}

	type editSubmission struct {
		Prompt         string `json:"prompt"`
		SourceArtifact string `json:"source_artifact"`
	}
	var mu sync.Mutex
	var editSubmissions []editSubmission
	editCount := 0
	workspace.answer = func(capability WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		mu.Lock()
		defer mu.Unlock()
		outID := baseClipID
		if capability.Recipe == liveEditRecipe {
			var sub editSubmission
			testcheck.NoError(t, json.Unmarshal(input, &sub))
			editSubmissions = append(editSubmissions, sub)
			editCount++
			if editCount == 1 {
				outID = editedClip1ID
			} else {
				outID = editedClip2ID
			}
		}
		reqID := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, input))(t)
		reqContent := artifact.Content{
			Descriptor: artifact.Descriptor{ID: reqID, Size: uint64(len(input)), MediaType: "application/json"},
			Data:       bytes.Clone(input),
		}
		run := testcheck.Must(runrecord.NewBoundRun(
			capability.Recipe,
			runrecord.OutcomeSucceeded,
			[]artifact.ID{reqID},
			[]artifact.ID{outID},
			"",
			"0123456789abcdef0123456789abcdef01234567",
			env.ID,
			1_100_000_000,
			nil,
		))(t)
		runContent := testcheck.Must(run.Content())(t)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{
			Key:      "video-edit-clip/run-" + run.ID.DigestHex()[:8],
			Contents: []artifact.Content{reqContent, runContent},
			Lineage:  run.Lineage(),
		}))(t)
		return operation.Completion{Run: run.ID, Outputs: []artifact.ID{outID}}, true
	}

	server := httptest.NewServer(mediaHandler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()

	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"] option')`)
	check(`(() => {
  const panel = document.querySelector('#panel-generation');
  window.intakeCalls = 0;
  const origFetch = window.fetch;
  window.fetch = function (path) {
    if (typeof path === 'string' && path.startsWith('/artifacts/intake')) window.intakeCalls++;
    return origFetch.apply(this, arguments);
  };
  window.bench = {
    panel,
    cap: () => panel.querySelector('[aria-label="capability"]'),
    field: (name) => [...panel.querySelectorAll('label.control')].find((l) => l.querySelector('span')?.textContent === name)?.querySelector('input,select,textarea'),
    button: (text) => [...panel.querySelectorAll('button')].find((b) => b.textContent === text),
    set: (input, value) => { input.value = value; input.dispatchEvent(new Event('input', { bubbles: true })); input.dispatchEvent(new Event('change', { bubbles: true })); },
  };
  return true;
})()`)

	// 1. Make a clip with Wan.
	check(`(() => {
  bench.set(bench.field('prompt'), 'a fox in fresh snow');
  bench.button('Run').click();
  return true;
})()`)
	settle(`(() => {
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  return !!v && v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !bench.button('Run').disabled;
})()`)

	// 2. Click "Edit this clip" under the held clip: opens LiveEdit with the clip's stored ID, never re-uploading bytes.
	check(`(() => {
  const item = bench.panel.querySelector('.held-clip-item[data-clip-id=' + ` + strconv.Quote(strconv.Quote(baseClipID.String())) + ` + ']');
  if (!item) throw new Error('missing held clip item for base clip');
  const editBtn = [...item.querySelectorAll('button')].find((b) => b.textContent === 'Edit this clip');
  if (!editBtn) throw new Error('missing Edit this clip button');
  editBtn.click();
  if (bench.cap().value !== ` + strconv.Quote(liveEditRecipe.String()) + `) throw new Error('did not switch to LiveEdit: ' + bench.cap().value);
  if (bench.field('source clip').value !== ` + strconv.Quote(baseClipID.String()) + `) throw new Error('source clip=' + bench.field('source clip').value);
  if (window.intakeCalls !== 0) throw new Error('stored output clip was re-uploaded: intakeCalls=' + window.intakeCalls);
  bench.set(bench.field('prompt'), 'turn the snow into autumn leaves');
  bench.button('Run').click();
  return true;
})()`)

	// 3. The edited clip plays side by side beside its source in A/B compare, and can itself be edited again.
	settle(`(() => {
  const videos = [...document.querySelectorAll('#panel-generation .ab-compare .ab-clip-video')];
  return videos.length === 2 && videos.every((v) => v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) && !bench.button('Run').disabled;
})()`)
	check(`(() => {
  const selects = [...bench.panel.querySelectorAll('.ab-compare select')];
  if (selects[0].value !== ` + strconv.Quote(baseClipID.String()) + ` || selects[1].value !== ` + strconv.Quote(editedClip1ID.String()) + `) {
    throw new Error('compare mismatch: A=' + selects[0].value + ' B=' + selects[1].value);
  }
  const editedItem = bench.panel.querySelector('.held-clip-item[data-clip-id=' + ` + strconv.Quote(strconv.Quote(editedClip1ID.String())) + ` + ']');
  if (!editedItem) throw new Error('edited clip missing from held clips');
  const editAgain = [...editedItem.querySelectorAll('button')].find((b) => b.textContent === 'Edit this clip');
  if (!editAgain) throw new Error('edited clip lacks Edit this clip button');
  editAgain.click();
  if (bench.field('source clip').value !== ` + strconv.Quote(editedClip1ID.String()) + `) throw new Error('edit-again source=' + bench.field('source clip').value);
  if (window.intakeCalls !== 0) throw new Error('edit-again re-uploaded bytes');
  return true;
})()`)

	// 4. Two clips dropped into LiveEdit's source clip slot while both upload: first finishes first, second (chosen last) is sent.
	check(`(() => {
  const sourceLabel = [...bench.panel.querySelectorAll('label.control')].find((l) => l.querySelector('span')?.textContent === 'source clip');
  window.sourceSlot = sourceLabel;
  bench.set(bench.field('source clip'), '');
  window.holds = [];
  const origFetch = window.fetch;
  window.fetch = function (path) {
    const answer = origFetch.apply(this, arguments);
    return typeof path === 'string' && path.startsWith('/artifacts/intake') ? new Promise((resolve) => window.holds.push(resolve)).then(() => answer) : answer;
  };
  const drop = (encoded, name) => {
    const data = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    const held = new DataTransfer();
    held.items.add(new File([data], name, { type: 'video/mp4' }));
    sourceLabel.querySelector('.picture-chooser').dispatchEvent(new DragEvent('drop', { dataTransfer: held, bubbles: true, cancelable: true }));
  };
  drop(` + strconv.Quote(base64.StdEncoding.EncodeToString(firstUploadData)) + `, 'first.mp4');
  drop(` + strconv.Quote(base64.StdEncoding.EncodeToString(lastUploadData)) + `, 'last.mp4');
  return true;
})()`)
	listed := func(id artifact.ID) string {
		return `[...window.sourceSlot.querySelectorAll('.intake-thumb')].some((b) => b.dataset.id === ` + strconv.Quote(id.String()) + `)`
	}
	settle(`window.holds.length === 2`)
	check(`(() => { window.holds[0](); return true; })()`)
	settle(listed(firstUploadID))
	check(`(() => { window.holds[1](); return true; })()`)
	settle(listed(lastUploadID))
	check(`(() => {
  if (bench.field('source clip').value !== ` + strconv.Quote(lastUploadID.String()) + `) {
    throw new Error('slot holds ' + bench.field('source clip').value + '; want last-dropped ' + ` + strconv.Quote(lastUploadID.String()) + `);
  }
  bench.set(bench.field('prompt'), 'add falling rain');
  bench.button('Run').click();
  return true;
})()`)
	settle(`(() => {
  const selects = [...document.querySelectorAll('#panel-generation .ab-compare select')];
  return selects.length === 2 && selects[1].value === ` + strconv.Quote(editedClip2ID.String()) + ` && !bench.button('Run').disabled;
})()`)

	mu.Lock()
	gotEdits := append([]editSubmission(nil), editSubmissions...)
	mu.Unlock()
	if len(gotEdits) != 2 {
		t.Fatalf("got %d edit submissions; want 2: %+v", len(gotEdits), gotEdits)
	}
	if gotEdits[0].SourceArtifact != baseClipID.String() || gotEdits[0].Prompt != "turn the snow into autumn leaves" {
		t.Fatalf("first edit submission = %+v; want source=%s", gotEdits[0], baseClipID)
	}
	if gotEdits[1].SourceArtifact != lastUploadID.String() || gotEdits[1].Prompt != "add falling rain" {
		t.Fatalf("second edit submission = %+v; want last-chosen source=%s (not first %s)", gotEdits[1], lastUploadID, firstUploadID)
	}

	for _, viewport := range webuilane.ScreenViewports {
		testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, viewport))
		for _, finding := range testcheck.Must(browser.LayoutAudit(ctx))(t) {
			t.Errorf("%s: video edit-clip layout: %s", viewport.Name, finding)
		}
	}
	check(`window.overgo.errors.length === 0`)
	webuilane.Leg(t, "video-edit-clip", "Held clip opened LiveEdit by stored identity without re-uploading, played edited clip beside its source, offered re-editing, and sent the last-chosen of two uploaded clips")
}
