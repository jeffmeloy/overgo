package server

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http/httptest"
	"strconv"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

func syntheticSolidPNG(t *testing.T, w, h int, c color.RGBA) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, c)
		}
	}
	var buf bytes.Buffer
	testcheck.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

// TestWebUIBrowserVideoStartsFromWhatThePageHolds holds video-page/from-held:
//   - "Make a clip from this" on a held picture opens InP with start_image (no re-upload),
//     "Use as end picture" adds end_image, and replacing via "Make a clip from this" on
//     another picture clears stale end_image state.
//   - Pausing a held clip and capturing its frame fills start_image / end_image via
//     /artifacts/intake, guarded against stale async completions when replaced mid-flight.
//   - "Move camera from this" opens Camera with start_image, clearing prior InP end_image,
//     offering the shared WanCameraMoves choices.
//   - "Redraw this clip" on a held clip opens Control with source_clip directly from the
//     stored ID (no re-upload), clearing prior picture/camera state, and compares the
//     redrawn clip side by side against its source clip.
func TestWebUIBrowserVideoStartsFromWhatThePageHolds(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "video-page/from-held runs in Chromium through cmd/webui-lane")
	mediaHandler, workspace, _, _ := nativeMediaProtocolFixture(t)
	mediaHandler.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	store := mediaHandler.config.Repository

	picAData := syntheticSolidPNG(t, 160, 120, color.RGBA{R: 220, G: 80, B: 40, A: 255})
	picBData := syntheticSolidPNG(t, 160, 120, color.RGBA{R: 40, G: 120, B: 220, A: 255})
	clip1Data := syntheticPlayableMP4Variant(t, 160, 120, 12, 16, false)
	clip2Data := syntheticPlayableMP4Variant(t, 160, 120, 12, 16, true)
	clip3Data := syntheticPlayableMP4Variant(t, 160, 120, 14, 16, false)

	picAID := testutil.ArtifactBytesID(t, artifact.KindOutput, picAData)
	picBID := testutil.ArtifactBytesID(t, artifact.KindOutput, picBData)
	clip1ID := testutil.ArtifactBytesID(t, artifact.KindOutput, clip1Data)
	clip2ID := testutil.ArtifactBytesID(t, artifact.KindOutput, clip2Data)
	clip3ID := testutil.ArtifactBytesID(t, artifact.KindOutput, clip3Data)

	imageRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-from-held-image-recipe")
	wanRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-from-held-wan-recipe")
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	envContent := testcheck.Must(env.Content())(t)

	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "video-from-held/fixture",
		Artifacts: []artifact.Descriptor{{ID: imageRecipe}, {ID: wanRecipe}},
		Contents: []artifact.Content{
			envContent,
			{Descriptor: artifact.Descriptor{ID: picAID, Size: uint64(len(picAData)), MediaType: "image/png"}, Data: picAData},
			{Descriptor: artifact.Descriptor{ID: picBID, Size: uint64(len(picBData)), MediaType: "image/png"}, Data: picBData},
			{Descriptor: artifact.Descriptor{ID: clip1ID, Size: uint64(len(clip1Data)), MediaType: media.MP4MediaType}, Data: clip1Data},
			{Descriptor: artifact.Descriptor{ID: clip2ID, Size: uint64(len(clip2Data)), MediaType: media.MP4MediaType}, Data: clip2Data},
			{Descriptor: artifact.Descriptor{ID: clip3ID, Size: uint64(len(clip3Data)), MediaType: media.MP4MediaType}, Data: clip3Data},
		},
	}))(t)

	workspace.capabilities = []WorkflowCapability{
		{
			Task:    recipe.TaskImageGen,
			Recipe:  imageRecipe,
			Name:    "fixture-image",
			Outputs: []recipe.Output{{Name: "image", Data: recipe.DataImage}},
			Stages:  []recipe.Stage{{Node: recipe.Node{ID: "draw", Module: "test.image"}}},
			Controls: []workflowControl{
				{Name: "prompt", Type: workflowControlText, Required: true},
			},
		},
		{
			Task:    recipe.TaskVideoGen,
			Recipe:  wanRecipe,
			Name:    "fixture-wan-official",
			Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
			Stages:  []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.wan"}}},
			Controls: []workflowControl{
				{Name: "prompt", Type: workflowControlText, Required: true, Role: "prompt"},
				{
					Name:    "preset",
					Type:    workflowControlText,
					Role:    "preset",
					Choices: []string{"comfy-official", latentvideo.OfficialPresetInP, latentvideo.OfficialPresetCamera, latentvideo.OfficialPresetControl},
					Shows: map[string][]string{
						"comfy-official":                  {},
						latentvideo.OfficialPresetInP:     {"start_image", "end_image"},
						latentvideo.OfficialPresetCamera:  {"start_image", "camera_move", "camera_speed"},
						latentvideo.OfficialPresetControl: {"source_clip", "control_clip", "start_image"},
					},
				},
				{Name: "start_image", Label: "start picture", Type: workflowControlArtifact, Media: "image"},
				{Name: "end_image", Label: "end picture", Type: workflowControlArtifact, Media: "image"},
				{Name: "source_clip", Label: "source clip", Type: workflowControlArtifact, Media: "video"},
				{Name: "control_clip", Label: "control clip", Type: workflowControlArtifact, Media: "video"},
				{Name: "camera_move", Type: workflowControlText, Choices: latentvideo.WanCameraMoves()},
				{Name: "camera_speed", Type: workflowControlNumber},
			},
		},
	}

	type videoSubmission struct {
		Prompt      string  `json:"prompt"`
		Preset      string  `json:"preset"`
		StartImage  string  `json:"start_image"`
		EndImage    string  `json:"end_image"`
		SourceClip  string  `json:"source_clip"`
		CameraMove  string  `json:"camera_move"`
		CameraSpeed float64 `json:"camera_speed"`
	}
	var mu sync.Mutex
	var imageRuns, videoRuns int
	var submissions []videoSubmission

	workspace.answer = func(capability WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		mu.Lock()
		defer mu.Unlock()
		var outID artifact.ID
		if capability.Recipe == imageRecipe {
			imageRuns++
			if imageRuns == 1 {
				outID = picAID
			} else {
				outID = picBID
			}
		} else {
			var sub videoSubmission
			testcheck.NoError(t, json.Unmarshal(input, &sub))
			submissions = append(submissions, sub)
			videoRuns++
			switch videoRuns {
			case 1:
				outID = clip1ID
			case 2:
				outID = clip2ID
			default:
				outID = clip3ID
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
			1_200_000_000,
			nil,
		))(t)
		runContent := testcheck.Must(run.Content())(t)
		testcheck.Must(store.Commit(t.Context(), artifact.Batch{
			Key:      "video-from-held/run-" + run.ID.DigestHex()[:8],
			Contents: []artifact.Content{reqContent, runContent},
			Lineage:  run.Lineage(),
		}))(t)
		return operation.Completion{Run: run.ID, Outputs: []artifact.ID{outID}}, true
	}

	server := httptest.NewServer(mediaHandler)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()

	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"] option')`)
	check(`(() => {
  const panel = document.querySelector('#panel-generation');
  window.intakeCalls = 0;
  window.holdNextIntake = false;
  window.heldIntakes = [];
  const origFetch = window.fetch;
  window.fetch = function (path) {
    if (typeof path === 'string' && path.startsWith('/artifacts/intake')) {
      window.intakeCalls++;
      const answer = origFetch.apply(this, arguments);
      if (window.holdNextIntake) {
        window.holdNextIntake = false;
        return new Promise((resolve) => window.heldIntakes.push(() => resolve(answer)));
      }
      return answer;
    }
    return origFetch.apply(this, arguments);
  };
  window.bench = {
    panel,
    cap: () => panel.querySelector('[aria-label="capability"]'),
    field: (name) => [...panel.querySelectorAll('label.control')].find((l) => l.querySelector('span')?.textContent === name)?.querySelector('input,select,textarea'),
    button: (text) => [...panel.querySelectorAll('button')].find((b) => b.textContent === text),
    picButton: (id, text) => [...(panel.querySelector('.held-clip-item[data-picture-id="' + id + '"]')?.querySelectorAll('button') || [])].find((b) => b.textContent === text),
    clipButton: (id, text) => [...(panel.querySelector('.held-clip-item[data-clip-id="' + id + '"]')?.querySelectorAll('button') || [])].find((b) => b.textContent === text),
    set: (input, value) => { input.value = value; input.dispatchEvent(new Event('input', { bubbles: true })); input.dispatchEvent(new Event('change', { bubbles: true })); },
  };
  return true;
})()`)

	// 1. Draw two pictures so both are held by the page.
	check(`(() => { bench.set(bench.field('prompt'), 'sunrise lighthouse'); bench.button('Run').click(); return true; })()`)
	settle(`!!bench.picButton(` + strconv.Quote(picAID.String()) + `, 'Make a clip from this') && !bench.button('Run').disabled`)
	check(`(() => { bench.set(bench.field('prompt'), 'twilight lighthouse'); bench.button('Run').click(); return true; })()`)
	settle(`!!bench.picButton(` + strconv.Quote(picBID.String()) + `, 'Make a clip from this') && !bench.button('Run').disabled`)

	// 2. "Make a clip from this" on picture A + "Use as end picture" on picture B -> InP run (0 uploads!).
	check(`(() => {
  bench.picButton(` + strconv.Quote(picAID.String()) + `, 'Make a clip from this').click();
  if (bench.cap().value !== ` + strconv.Quote(wanRecipe.String()) + `) throw new Error('cap=' + bench.cap().value);
  if (bench.field('preset').value !== ` + strconv.Quote(latentvideo.OfficialPresetInP) + `) throw new Error('preset=' + bench.field('preset').value);
  if (bench.field('start picture').value !== ` + strconv.Quote(picAID.String()) + `) throw new Error('start=' + bench.field('start picture').value);
  if (bench.field('end picture').value !== '') throw new Error('stale end=' + bench.field('end picture').value);
  bench.picButton(` + strconv.Quote(picBID.String()) + `, 'Use as end picture').click();
  if (bench.field('start picture').value !== ` + strconv.Quote(picAID.String()) + `) throw new Error('start lost after end pick');
  if (bench.field('end picture').value !== ` + strconv.Quote(picBID.String()) + `) throw new Error('end=' + bench.field('end picture').value);
  if (window.intakeCalls !== 0) throw new Error('stored pictures re-uploaded: ' + window.intakeCalls);
  bench.set(bench.field('prompt'), 'lighthouse from sunrise to twilight');
  bench.button('Run').click();
  return true;
})()`)
	settle(`(() => {
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  return !!v && v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !bench.button('Run').disabled;
})()`)

	// 3. Replacement clears stale end_image, and paused clip frame capture obeys madeFrom guard.
	check(`(() => {
  bench.picButton(` + strconv.Quote(picBID.String()) + `, 'Make a clip from this').click();
  if (bench.field('start picture').value !== ` + strconv.Quote(picBID.String()) + `) throw new Error('replace start=' + bench.field('start picture').value);
  if (bench.field('end picture').value !== '') throw new Error('replace left stale end=' + bench.field('end picture').value);

  // Start an in-flight paused-frame capture, then replace with picture A before the upload completes.
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  v.pause();
  window.holdNextIntake = true;
  bench.button('Use paused frame as start picture').click();
  return true;
})()`)
	settle(`window.heldIntakes.length === 1`)
	check(`(() => {
  bench.picButton(` + strconv.Quote(picAID.String()) + `, 'Make a clip from this').click();
  window.heldIntakes.shift()();
  return true;
})()`)
	settle(`(() => {
  const note = document.querySelector('#panel-generation [data-clip-frame-actions] [role="status"]');
  return !!note && note.textContent.includes('keeping your newer choice');
})()`)
	check(`(() => {
  if (bench.field('start picture').value !== ` + strconv.Quote(picAID.String()) + `) {
    throw new Error('stale paused-frame capture overwrote replacement: ' + bench.field('start picture').value);
  }
  // Now capture the paused frame cleanly as end picture (start stays picA).
  bench.button('Use paused frame as end picture').click();
  return true;
})()`)
	settle(`bench.field('end picture').value !== '' && bench.field('end picture').value !== ` + strconv.Quote(picAID.String()))
	check(`(() => {
  if (bench.field('start picture').value !== ` + strconv.Quote(picAID.String()) + `) {
    throw new Error('start picture changed during end-frame capture: ' + bench.field('start picture').value);
  }
  return true;
})()`)

	// 4. "Move camera from this" opens Camera, clears stale end_image, offers WanCameraMoves, and submits Zoom In.
	check(`(() => {
  const beforeIntake = window.intakeCalls;
  bench.picButton(` + strconv.Quote(picAID.String()) + `, 'Move camera from this').click();
  if (bench.field('preset').value !== ` + strconv.Quote(latentvideo.OfficialPresetCamera) + `) throw new Error('camera preset=' + bench.field('preset').value);
  if (bench.field('start picture').value !== ` + strconv.Quote(picAID.String()) + `) throw new Error('camera start=' + bench.field('start picture').value);
  if (window.intakeCalls !== beforeIntake) throw new Error('camera start re-uploaded picture');
  bench.set(bench.field('camera move'), 'Zoom In');
  bench.set(bench.field('camera speed'), '1.5');
  bench.set(bench.field('prompt'), 'alpine barn zooming in');
  bench.button('Run').click();
  return true;
})()`)
	settle(`!!bench.clipButton(` + strconv.Quote(clip2ID.String()) + `, 'Redraw this clip') && !bench.button('Run').disabled`)

	// 5. "Redraw this clip" on held clip 2 opens Control with source_clip (zero re-uploads), clears stale slots,
	//    and shows clip 2 vs clip 3 in A/B compare.
	check(`(() => {
  const beforeIntake = window.intakeCalls;
  bench.clipButton(` + strconv.Quote(clip2ID.String()) + `, 'Redraw this clip').click();
  if (bench.field('preset').value !== ` + strconv.Quote(latentvideo.OfficialPresetControl) + `) throw new Error('control preset=' + bench.field('preset').value);
  if (bench.field('source clip').value !== ` + strconv.Quote(clip2ID.String()) + `) throw new Error('source clip=' + bench.field('source clip').value);
  if (bench.field('start picture').value !== '') throw new Error('stale start picture survived into Control: ' + bench.field('start picture').value);
  if (window.intakeCalls !== beforeIntake) throw new Error('Redraw this clip re-uploaded clip bytes');
  bench.set(bench.field('prompt'), 'clay sailboat redraw');
  bench.button('Run').click();
  return true;
})()`)
	settle(`(() => {
  const selects = [...document.querySelectorAll('#panel-generation .ab-compare select')];
  return selects.length === 2 && selects[0].value === ` + strconv.Quote(clip2ID.String()) + ` && selects[1].value === ` + strconv.Quote(clip3ID.String()) + ` && !bench.button('Run').disabled;
})()`)

	mu.Lock()
	got := append([]videoSubmission(nil), submissions...)
	mu.Unlock()
	if len(got) != 3 {
		t.Fatalf("got %d video submissions, want 3: %+v", len(got), got)
	}
	if got[0].Preset != latentvideo.OfficialPresetInP || got[0].StartImage != picAID.String() || got[0].EndImage != picBID.String() || got[0].SourceClip != "" || got[0].CameraMove != "" {
		t.Errorf("submission 1 (InP) = %+v", got[0])
	}
	if got[1].Preset != latentvideo.OfficialPresetCamera || got[1].StartImage != picAID.String() || got[1].EndImage != "" || got[1].CameraMove != "Zoom In" || got[1].CameraSpeed != 1.5 || got[1].SourceClip != "" {
		t.Errorf("submission 2 (Camera) = %+v", got[1])
	}
	if got[2].Preset != latentvideo.OfficialPresetControl || got[2].SourceClip != clip2ID.String() || got[2].StartImage != "" || got[2].EndImage != "" || got[2].CameraMove != "" {
		t.Errorf("submission 3 (Control) = %+v", got[2])
	}
	webuilane.Leg(t, "video-from-held", "Held pictures opened InP and Camera without re-upload, paused clip frames captured with madeFrom race guard, held clips opened Control for depth redraw, and replacements cleared stale slots")
}
