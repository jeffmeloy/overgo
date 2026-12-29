package server

import (
	"context"
	"net/http/httptest"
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

func syntheticPlayableMP4Variant(t *testing.T, width, height, frames, fps int, invert bool) []byte {
	t.Helper()
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	encoder := testcheck.Must(latentvideo.NewMP4Encoder(t.Context(), ffmpeg, fps, latentvideo.UnitPixels))(t)
	defer func() { _ = encoder.Close() }()
	plane := width * height
	buf := make([]float32, 3*plane)
	for frame := range frames {
		phase := float32(frame) / float32(max(1, frames-1))
		if invert {
			phase = 1 - phase
		}
		for y := range height {
			for x := range width {
				idx := y*width + x
				buf[idx] = phase
				buf[plane+idx] = float32(x) / float32(max(1, width-1))
				buf[2*plane+idx] = float32(y) / float32(max(1, height-1))
			}
		}
		testcheck.NoError(t, encoder.Add(frame, buf, height, width))
	}
	encoded := testcheck.Must(encoder.Finish())(t)
	return encoded.Data
}

func TestWebUIBrowserFinishSavedClip(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Compare an interval from a saved Gallery clip and export the full take")
	h, _ := studioFixture(t)
	source := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 16, 16))
	preview := syntheticPlayableMP4Variant(t, 160, 96, 8, 16, true)
	full := syntheticPlayableMP4Variant(t, 160, 96, 16, 16, true)
	vsr := make(chan struct{}, 1)
	stereo := make(chan media.ClipEnhancement, 2)
	h.studio.FinishClip = func(_ context.Context, e media.ClipEnhancement, fps int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
		enc := media.Encoding{Tool: source, Finish: &media.Finish{Scale: 1, Runtime: []artifact.ID{source}}}
		return enc, func([]byte) ([]byte, media.Encoding, error) {
			if e.Stereo != "" {
				select {
				case stereo <- e:
				default:
					t.Error("duplicate stereo render")
				}
				if e.To != 0 {
					return preview, enc, nil
				}
				return full, enc, nil
			}
			if e.VideoSR != 0 {
				if e.VideoSR != 2.25 || e.Cuts != "6, 10" || e.Source != source || e.From != 0 || e.To != 0 || e.Denoise != 0 || e.Deblur != 0 || e.Upscale != 0 || e.UpscaleLevel != "" {
					t.Errorf("unexpected VSR settings %+v", e)
				}
				select {
				case vsr <- struct{}{}:
				default:
					t.Error("duplicate VSR render")
				}
				return full, enc, nil
			}
			if fps != 16 || e.Source != source || e.Denoise != 2 || e.Upscale != 0 || e.UpscaleLevel != "" {
				t.Errorf("unexpected request %+v at %d fps", e, fps)
			}
			if e.From == 4 && e.To == 12 {
				return preview, enc, nil
			}
			if e.From != 0 || e.To != 0 {
				t.Errorf("unexpected interval %+v", e)
			}
			return full, enc, nil
		}, nil
	}
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#artifacts")
	defer browser.Close()
	settle(webuilane.TabBuilt("artifacts") + ` && !!document.querySelector(".artifact-gallery video")`)
	check(`(() => {
  window.fx = document.querySelector(".artifact-gallery video").parentElement.querySelector("details");
  fx.open = true;
  window.buttonFor = text => [...fx.querySelectorAll("button")].find(b => b.textContent === text);
  window.setEffect = (name, value) => {
    const field = fx.querySelector('[aria-label="' + name + '"]');
    field.value = value;
    field.dispatchEvent(new Event("change", {bubbles:true}));
  };
  return true;
})()`)
	t.Run("stereo", func(t *testing.T) {
		check(`(setEffect("Clip noise reduction", 2),setEffect("Clip finishing method","stereo"),
  fx.querySelector('[aria-label="Clip noise reduction"]').closest("[hidden]") !== null &&
  fx.querySelector('[aria-label="Shot cut frames"]').closest("[hidden]") !== null &&
  fx.querySelector('[aria-label="Stereo disparity"]').value === "32")`)
		check(`(setEffect("Stereo layout","half-sbs"),setEffect("Stereo disparity",16),setEffect("Stereo convergence",0.375),
  setEffect("Preview start frame",4),setEffect("Preview frames",8),buttonFor("Preview range").click(),true)`)
		settle(`fx.querySelector(".ab-scrub")?.disabled === false`)
		check(`(buttonFor("Export full MP4").click(),true)`)
		settle(`!!fx.querySelector('a[download="finished.mp4"]')`)
		want := media.ClipEnhancement{Source: source, Stereo: "half-sbs", Disparity: 16, Convergence: 0.375, From: 4, To: 12}
		if len(stereo) != 2 {
			t.Fatalf("got %d stereo renders", len(stereo))
		}
		for range 2 {
			if got := <-stereo; got != want {
				t.Errorf("stereo got %+v, want %+v", got, want)
			}
			want.From, want.To = 0, 0
		}
		check(`(setEffect("Clip finishing method",""),setEffect("Clip noise reduction",""),
  fx.querySelector('[aria-label="Stereo layout"]').closest("[hidden]") !== null && !fx.querySelector("video,a[download]"))`)
	})
	settle(`!!buttonFor("Preview range")?.disabled`)
	check(`(setEffect("Clip noise reduction",2),setEffect("Preview start frame",4),setEffect("Preview frames",8),buttonFor("Preview range").click(),true)`)
	settle(`fx.querySelector(".ab-scrub")?.disabled === false`)
	check(`(() => {
  const bar = fx.querySelector(".ab-scrub");
  if (!bar) throw Error(fx.textContent);
  bar.value = 500;
  bar.dispatchEvent(new Event("input"));
  return true;
})()`)
	settle(`(() => {
  const [a,b] = fx.querySelectorAll("video");
  return !a.seeking && !b.seeking && a.currentTime - b.currentTime === 0.25;
})()`)
	check(`(buttonFor("Export full MP4").click(),true)`)
	settle(`!!fx.querySelector('a[download="finished.mp4"]')`)
	check(`(setEffect("Clip noise reduction",1),!fx.querySelector("video,a[download]"))`)
	check(`(setEffect("Clip finishing method","2.25"),setEffect("Shot cut frames","6, 10"),
  fx.querySelector('[aria-label="Clip noise reduction"]').closest("[hidden]") !== null &&
  fx.textContent.includes("256×256") && !buttonFor("Export full MP4").disabled)`)
	check(`(buttonFor("Export full MP4").click(),true)`)
	settle(`!!fx.querySelector('a[download="finished.mp4"]')`)
	check(`(setEffect("Clip finishing method",""),!fx.querySelector("video,a[download]") &&
  fx.querySelector('[aria-label="Shot cut frames"]').closest("[hidden]") !== null)`)
	if len(vsr) != 1 {
		t.Fatal("VSR export did not reach the renderer")
	}
}

func savedClips(t *testing.T) (*Handler, *nativeMediaWorkspace, runrecord.Run, runrecord.Run) {
	t.Helper()
	mediaHandler, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := mediaHandler.config.Repository

	clipAData := syntheticPlayableMP4Variant(t, 160, 120, 16, 16, false)
	clipBData := syntheticPlayableMP4Variant(t, 160, 120, 16, 16, true)
	clipAID := testutil.ArtifactBytesID(t, artifact.KindOutput, clipAData)
	clipBID := testutil.ArtifactBytesID(t, artifact.KindOutput, clipBData)
	videoRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-compare-recipe")
	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	envContent := testcheck.Must(env.Content())(t)

	request := func(prompt string) artifact.Content {
		return testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.video-input.v1"}, map[string]string{"prompt": prompt}))(t)
	}
	first, second := request("clip one"), request("clip two")
	runA := testcheck.Must(runrecord.NewBoundRun(videoRecipe, runrecord.OutcomeSucceeded, []artifact.ID{first.Descriptor.ID}, []artifact.ID{clipAID}, "", "0123456789abcdef0123456789abcdef01234567", env.ID, 1_000_000_000, nil))(t)
	runB := testcheck.Must(runrecord.NewBoundRun(videoRecipe, runrecord.OutcomeSucceeded, []artifact.ID{second.Descriptor.ID}, []artifact.ID{clipBID}, "", "0123456789abcdef0123456789abcdef01234567", env.ID, 1_200_000_000, nil))(t)
	runAContent := testcheck.Must(runA.Content())(t)
	runBContent := testcheck.Must(runB.Content())(t)

	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "video-compare/fixture",
		Artifacts: []artifact.Descriptor{{ID: videoRecipe}},
		Contents: []artifact.Content{
			envContent, first, second,
			{Descriptor: artifact.Descriptor{ID: clipAID, Size: uint64(len(clipAData)), MediaType: media.MP4MediaType}, Data: clipAData},
			{Descriptor: artifact.Descriptor{ID: clipBID, Size: uint64(len(clipBData)), MediaType: media.MP4MediaType}, Data: clipBData},
			runAContent,
			runBContent,
		},
		Lineage: append(runA.Lineage(), runB.Lineage()...),
	}))(t)

	workspace.capabilities = []WorkflowCapability{{
		Task:    recipe.TaskVideoGen,
		Recipe:  videoRecipe,
		Name:    "fixture-video",
		Outputs: []recipe.Output{{Name: "video", Data: recipe.DataVideo}},
		Stages:  []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.video"}}},
		Controls: []workflowControl{
			{Name: "prompt", Type: workflowControlText, Required: true},
		},
	}}
	return mediaHandler, workspace, runA, runB
}

// scrubClipMidpoint checks the decoded frames of savedClips after both
// seeks. The container lasts 17/16 s. Chromium may report the requested
// time (0.53125 s) or the frame start (0.5 s) on either playback clock.
// Playback also seeks both clips. Its queued event can arrive during the
// scrub. Wait for the active seek, then check the clock and presented frame.
func scrubClipMidpoint(panel string) string {
	return `(async () => {
  const compare = document.querySelector("#panel-` + panel + ` .ab-compare");
  const bar = compare.querySelector(".ab-scrub");
  const clips = [...compare.querySelectorAll(".ab-clip-video")];
  if (clips.length !== 2 || clips.some(v => !v.paused)) throw new Error("expected a paused pair");
  bar.value = "500";
  bar.dispatchEvent(new Event("input", { bubbles: true }));
  // Chromium clears seeking before it dispatches seeked. Read the active
  // state on refresh, independent of queued events from playback.
  while (clips.some(v => v.seeking)) await new Promise(requestAnimationFrame);
  const expected = 8 / 16;
  const frames = await Promise.all(clips.map(async v => {
    if (!v.paused || v.seeking || v.currentTime < expected || v.currentTime >= expected + 1 / 16)
      throw new Error("wrong midpoint seek: " + v.currentTime + " paused=" + v.paused + " seeking=" + v.seeking);
    // A completed seek can have no presented frame yet under concurrent decoding.
    // Use the same presentation check as for an older frame still on screen.
    try {
      const frame = new VideoFrame(v);
      const timestamp = frame.timestamp;
      frame.close();
      if (timestamp === expected * 1000000) return timestamp;
    } catch (err) {
      if (err.name !== "InvalidStateError") throw err;
    }
    const presented = overgo.awaited();
    return new Promise((resolve, reject) => {
      const fail = () => reject(new Error("midpoint frame unavailable"));
      v.addEventListener("error", fail, { once: true });
      v.requestVideoFrameCallback((_, meta) => {
        v.removeEventListener("error", fail);
        resolve(meta.mediaTime * 1000000);
      });
    }).finally(presented);
  }));
  if (frames.some(stamp => stamp !== expected * 1000000)) throw new Error(JSON.stringify(frames));
  return true;
})()`
}

// TestWebUIBrowserVideoComparesTwoClips holds video-page/compare: the workbench's shared A/B compare renders
// two clips side by side, plays and pauses them together, scrubs both to the same frame under one scrub bar,
// and passes the layout audit at desktop and phone viewports.
func TestWebUIBrowserVideoComparesTwoClips(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "video-page/compare runs in Chromium through cmd/webui-lane")
	mediaHandler, workspace, runA, runB := savedClips(t)
	clipAID, clipBID := runA.Outputs[0], runB.Outputs[0]
	setCompletion := func(runID, outputID artifact.ID) {
		workspace.mu.Lock()
		defer workspace.mu.Unlock()
		workspace.completion[recipe.TaskVideoGen] = operation.Completion{Run: runID, Outputs: []artifact.ID{outputID}}
	}
	setCompletion(runA.ID, clipAID)

	server := httptest.NewServer(mediaHandler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()

	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"] option')`)
	runClip := func(prompt string) {
		t.Helper()
		check(`(() => {
  const panel = document.querySelector('#panel-generation');
  const input = panel.querySelector('.control-grid textarea[required], .control-grid input.text[required]');
  input.value = ` + "`" + prompt + "`" + `;
  input.dispatchEvent(new Event('input', { bubbles: true }));
  [...panel.querySelectorAll('button')].find((button) => button.textContent === 'Run').click();
  return true;
})()`)
	}

	// First run holds clip A alone.
	runClip("clip one")
	settle(`(() => {
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  return !!v && v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
})()`)

	// Second run produces clip B and opens the A/B clip compare with A and B side by side.
	setCompletion(runB.ID, clipBID)
	runClip("clip two")
	settle(`(() => {
  const videos = [...document.querySelectorAll('#panel-generation .ab-compare .ab-clip-video')];
  return videos.length === 2 && videos.every((v) => v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && Number.isFinite(v.duration) && v.duration > 0);
})()`)

	// Play and pause both clips in step.
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{
		"expression":  `(() => { document.querySelector('#panel-generation .ab-compare button[aria-label="Play or pause A/B clips"]').click(); return true; })()`,
		"userGesture": true,
	}, nil))
	settle(`(() => {
  const videos = [...document.querySelectorAll('#panel-generation .ab-compare .ab-clip-video')];
  const btn = document.querySelector('#panel-generation .ab-compare button[aria-label="Play or pause A/B clips"]');
  return videos.every((v) => !v.paused) && btn.textContent === 'Pause';
})()`)
	check(`(() => {
  document.querySelector('#panel-generation .ab-compare button[aria-label="Play or pause A/B clips"]').click();
  const videos = [...document.querySelectorAll('#panel-generation .ab-compare .ab-clip-video')];
  const btn = document.querySelector('#panel-generation .ab-compare button[aria-label="Play or pause A/B clips"]');
  return videos.every((v) => v.paused) && btn.textContent === 'Play';
})()`)

	check(scrubClipMidpoint("generation"))

	// Side-by-side clip compare passes the layout audit at desktop and phone sizes.
	for _, viewport := range webuilane.ScreenViewports {
		testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, viewport))
		for _, finding := range testcheck.Must(browser.LayoutAudit(ctx))(t) {
			t.Errorf("%s: video compare layout: %s", viewport.Name, finding)
		}
	}
}
