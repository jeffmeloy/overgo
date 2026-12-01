package server

import (
	"bytes"
	"image"
	"image/color"
	"image/color/palette"
	"image/gif"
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

func syntheticPlayableMP4(t *testing.T, width, height, frames, fps int) []byte {
	t.Helper()
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	encoder := testcheck.Must(latentvideo.NewMP4Encoder(t.Context(), ffmpeg, fps, latentvideo.UnitPixels))(t)
	defer func() { _ = encoder.Close() }()
	plane := width * height
	buf := make([]float32, 3*plane)
	for frame := range frames {
		phase := float32(frame) / float32(max(1, frames-1))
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

func syntheticAnimatedGIF(t *testing.T, width, height, frames, delayCS int) []byte {
	t.Helper()
	out := &gif.GIF{
		Image: make([]*image.Paletted, frames),
		Delay: make([]int, frames),
	}
	for frame := range frames {
		img := image.NewPaletted(image.Rect(0, 0, width, height), palette.Plan9)
		fill := color.RGBA{R: uint8(40 + frame*40), G: 120, B: uint8(220 - frame*40), A: 255}
		for y := range height {
			for x := range width {
				img.Set(x, y, fill)
			}
		}
		out.Image[frame] = img
		out.Delay[frame] = delayCS
	}
	var buf bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&buf, out))
	return buf.Bytes()
}

// TestWebUIBrowserVideoRunPlaysItsClip holds video-page/player: a text-to-video run in the generation workbench
// plays its MP4 as a video and its GIF as a picture, shows each clip's size, frames, rate, and seconds, and keeps
// held clips newest first as the workbench keeps pictures.
func TestWebUIBrowserVideoRunPlaysItsClip(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "video-page/player runs in Chromium through cmd/webui-lane")
	mediaHandler, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := mediaHandler.config.Repository

	mp4Data := syntheticPlayableMP4(t, 160, 120, 8, 16)
	gifData := syntheticAnimatedGIF(t, 64, 48, 4, 10)
	mp4ID := testutil.ArtifactBytesID(t, artifact.KindOutput, mp4Data)
	gifID := testutil.ArtifactBytesID(t, artifact.KindOutput, gifData)
	videoRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-player-recipe")

	env := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	envContent := testcheck.Must(env.Content())(t)
	mp4Run := testcheck.Must(runrecord.NewBoundRun(videoRecipe, runrecord.OutcomeSucceeded, nil, []artifact.ID{mp4ID}, "", "0123456789abcdef0123456789abcdef01234567", env.ID, 1_500_000_000, nil))(t)
	gifRun := testcheck.Must(runrecord.NewBoundRun(videoRecipe, runrecord.OutcomeSucceeded, nil, []artifact.ID{gifID}, "", "0123456789abcdef0123456789abcdef01234567", env.ID, 2_250_000_000, nil))(t)
	mp4RunContent := testcheck.Must(mp4Run.Content())(t)
	gifRunContent := testcheck.Must(gifRun.Content())(t)

	testcheck.Must(store.Commit(t.Context(), artifact.Batch{
		Key:       "video-player/fixture",
		Artifacts: []artifact.Descriptor{{ID: videoRecipe}},
		Contents: []artifact.Content{
			envContent,
			{Descriptor: artifact.Descriptor{ID: mp4ID, Size: uint64(len(mp4Data)), MediaType: media.MP4MediaType}, Data: mp4Data},
			{Descriptor: artifact.Descriptor{ID: gifID, Size: uint64(len(gifData)), MediaType: media.GIFMediaType}, Data: gifData},
			mp4RunContent,
			gifRunContent,
		},
		Lineage: append(mp4Run.Lineage(), gifRun.Lineage()...),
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
	setCompletion := func(runID, outputID artifact.ID) {
		workspace.mu.Lock()
		defer workspace.mu.Unlock()
		workspace.completion[recipe.TaskVideoGen] = operation.Completion{Run: runID, Outputs: []artifact.ID{outputID}}
	}
	setCompletion(mp4Run.ID, mp4ID)

	server := httptest.NewServer(mediaHandler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#generation")
	defer browser.Close()

	settle(webuilane.TabBuilt("generation") + ` && !!document.querySelector('#panel-generation [aria-label="capability"] option')`)
	check(`(() => {
  const panel = document.querySelector('#panel-generation');
  const prompt = panel.querySelector('.control-grid textarea[required], .control-grid input.text[required]');
  prompt.value = 'a fox trotting across snow';
  prompt.dispatchEvent(new Event('input', { bubbles: true }));
  [...panel.querySelectorAll('button')].find((button) => button.textContent === 'Run').click();
  return true;
})()`)

	settle(`(() => {
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  return !!v && v.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
})()`)
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{
		"expression":  `(async()=>{const v=document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]'); v.muted=true; await v.play(); return true;})()`,
		"userGesture": true, "awaitPromise": true,
	}, nil))
	settle(`(() => {
  const v = document.querySelector('#panel-generation .workbench-outputs video[aria-label="Generated clip"]');
  return !!v && v.videoWidth === 160 && v.videoHeight === 120 && !v.paused && v.currentTime > 0;
})()`)
	check(`(() => {
  const figs = document.querySelector('#panel-generation .clip-figures')?.textContent || '';
  const held = [...document.querySelectorAll('#panel-generation .held-clip-item')].map((el) => el.dataset.clipId);
  return figs.includes('160×120') && figs.includes('8 frames') && figs.includes('16 fps') && figs.includes('1.5 s') &&
    held.length === 1 && held[0] === ` + "`" + mp4ID.String() + "`" + `;
})()`)

	// Second run returns an animated GIF: drawn as an <img> with its figures and kept newest-first beside the MP4.
	setCompletion(gifRun.ID, gifID)
	check(`(() => {
  const panel = document.querySelector('#panel-generation');
  const prompt = panel.querySelector('.control-grid textarea[required], .control-grid input.text[required]');
  prompt.value = 'a small red boat';
  prompt.dispatchEvent(new Event('input', { bubbles: true }));
  [...panel.querySelectorAll('button')].find((button) => button.textContent === 'Run').click();
  return true;
})()`)
	settle(`(() => {
  const img = document.querySelector('#panel-generation .workbench-outputs img.workbench-output[alt="Generated clip"]');
  return !!img && img.complete && img.naturalWidth === 64 && img.naturalHeight === 48;
})()`)
	check(`(() => {
  const figs = document.querySelector('#panel-generation .clip-figures')?.textContent || '';
  const held = [...document.querySelectorAll('#panel-generation .held-clip-item')].map((el) => el.dataset.clipId);
  return figs.includes('64×48') && figs.includes('4 frames') && figs.includes('10 fps') && figs.includes('2.25 s') &&
    held.length === 2 && held[0] === ` + "`" + gifID.String() + "`" + ` && held[1] === ` + "`" + mp4ID.String() + "`" + `;
})()`)
	webuilane.Leg(t, "video-run-plays", "MP4 clip played in workbench with size/frames/rate/seconds, GIF displayed as picture with figures, and workbench held clips newest first")
}
