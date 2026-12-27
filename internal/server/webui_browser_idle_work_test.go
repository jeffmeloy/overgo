package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/webuilane"
)

// TestWebUIBrowserIdleWaitCountsSoundAndFrames holds the browser tests' wait to counting, as the page's work, a frame
// the page asked for, a sound it plays and a worklet it made, and the page to running no interval at rest
// (page-speed/status-events). A wait ends once the page is idle, and the page is idle only once every interval has fired
// since it was last busy, so the status line's ten-second interval had given every wait up to ten seconds of patience
// it had not earned: with the interval taken out (2026-11-25), eight browser tests failed in one run of them all, each
// waiting for a recording made through a worklet, a sound played to its end, or a layout that settles a frame after a
// fold opens, none of which the wait counted. The interval went back the same hour. Here the page at rest runs no
// interval; a frame asked for is one piece of work until it runs or is cancelled, and a frame asked for inside a frame,
// a loop's next turn, is none; and a wait for the end of a sound of over a second, and for a worklet disconnected over
// a second after it was made, by a clock the wait does not count, each ends with what it waited for.
func TestWebUIBrowserIdleWaitCountsSoundAndFrames(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the idle-work leg uses Chromium through cmd/webui-lane")
	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(webuilane.TabBuilt("chat") + ` && !!document.querySelector('#panel-chat .composer textarea')`)

	settle(`!__laneIdle.busy()`)
	// A fetch can finish draining in the lane before the app consumes
	// its copy. A tab waiting on that response cannot be idle yet.
	check(`(async () => {
  const original = window.fetch;
  let release, reading;
  const started = new Promise(resolve => { reading = resolve; });
  const body = new Promise(resolve => { release = resolve; });
  window.fetch = async () => ({ok: true, text: () => { reading(); return body; }});
  let pending;
  try {
    pending = overgo.api.get("/workspace/manifest");
    await started;
    return overgo.api.inFlight() > 0 && !laneTabBuilt("chat") && __laneIdle.busy();
  } finally {
    window.fetch = original;
    release("{}");
    await pending;
  }
})()`)
	settle(webuilane.TabBuilt("chat"))

	// At rest the page runs no interval: the status line follows the server's events.
	check(`(() => { if (__laneIdle.intervals.size !== 0) throw new Error('the page at rest runs ' + __laneIdle.intervals.size + ' intervals'); return true; })()`)

	// A frame asked for is work until it runs or is cancelled; one asked for inside a frame is a loop's turn and is not.
	check(`(() => {
  const before = __laneIdle.work;
  const cancelled = requestAnimationFrame(() => { window.cancelledFrameRan = true; });
  if (__laneIdle.work !== before + 1) throw new Error('a frame asked for counted as ' + (__laneIdle.work - before) + ' pieces of work');
  cancelAnimationFrame(cancelled);
  if (__laneIdle.work !== before) throw new Error('a cancelled frame is still counted');
  window.frameWorkBefore = before;
  requestAnimationFrame(() => {
    const inside = __laneIdle.work;
    const turn = requestAnimationFrame(() => { window.frameTurnRan = true; });
    window.frameTurnCounted = __laneIdle.work !== inside;
    window.frameRan = true;
  });
  return true;
})()`)
	settle(`window.frameRan === true && window.frameTurnRan === true`)
	check(`(() => {
  if (window.cancelledFrameRan) throw new Error('a cancelled frame ran');
  if (window.frameTurnCounted) throw new Error('a frame asked for inside a frame was counted as work, so a loop drawn each frame would keep the page busy for ever');
  return true;
})()`)

	// A sound is heard to its end. The page takes the sound on a person's act, as a browser asks: a key pressed in the
	// message box.
	check(`(() => { document.querySelector('#panel-chat .composer textarea').focus(); return true; })()`)
	pressKey(t, ctx, browser, "a", 65)
	check(`(async () => {
  window.soundEnded = false;
  const context = window.idleContext = new AudioContext();
  await context.resume();
  const source = context.createBufferSource();
  source.buffer = context.createBuffer(1, Math.round(context.sampleRate * 1.25), context.sampleRate);
  source.connect(context.destination);
  source.addEventListener('ended', () => { window.soundEnded = true; });
  source.start();
  return true;
})()`)
	settle(`window.soundEnded === true`)

	// A worklet is work until it is disconnected, the page's own, which the capture dialog records through: the end
	// comes by a clock the wait does not count.
	check(`(async () => {
  window.workletDone = false;
  const context = window.idleContext;
  await context.audioWorklet.addModule('/pcm_capture.js');
  const node = new AudioWorkletNode(context, 'pcm-capture', { processorOptions: { maxSamples: context.sampleRate * 4, chunkSamples: context.sampleRate } });
  node.connect(context.destination);
  __laneIdle.native.setTimeout(() => { node.disconnect(); window.workletDone = true; }, 1250);
  return true;
})()`)
	settle(`window.workletDone === true`)
	check(`(async () => { await window.idleContext.close(); return window.overgo.errors.length === 0; })()`)

	// A clip fed by a live stream is loading until its first frame is in (page-speed/preview-counted): the capture
	// dialog shows its camera preview on that frame. The stream here gives no frame until it is asked for one, over a
	// second on, by a clock the wait does not count.
	check(`(() => {
  window.previewShown = false;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 16;
  canvas.getContext('2d').fillRect(0, 0, 16, 16);
  const stream = canvas.captureStream(0), video = window.idlePreview = document.createElement('video');
  video.muted = true; video.srcObject = stream;
  video.addEventListener('loadeddata', () => { window.previewShown = true; });
  document.body.append(video);
  video.play().catch(() => {});
  __laneIdle.native.setTimeout(() => { canvas.getContext('2d').fillRect(0, 0, 8, 8); stream.getVideoTracks()[0].requestFrame(); }, 1250);
  return true;
})()`)
	settle(`window.previewShown === true`)
	check(`(() => { for (const track of window.idlePreview.srcObject.getTracks()) track.stop(); window.idlePreview.remove(); return window.overgo.errors.length === 0; })()`)
}
