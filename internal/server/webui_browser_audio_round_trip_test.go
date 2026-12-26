package server

import (
	"context"
	"encoding/json"
	"fmt"
	"image/color"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioAudioRoundTrip(t *testing.T) {
	// Serial: studioFixture sets the data root for FFmpeg.
	requireWebUILane(t, "stop and resume a recording export in Chromium")
	png, wav, clip := avatarClipFixture(t)
	h, _, raw := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	portrait := shotAttachment(t, h, media.PNGMediaType, png)
	guide := shotAttachment(t, h, media.WAVMediaType, wav)
	// Each saved window runs one sample past frame 54. The mix changes
	// pitch every eighth second, unlike the guide and the take's own sound.
	const rate, fps = 44100, 24
	const join = 54*rate/fps + 1
	mix := make([]float32, 2*join)
	for i := range mix {
		freq := 220 + i/(rate/8)*31
		mix[i] = media.StoredPCM16(float32(.35 * math.Sin(2*math.Pi*float64(i*freq)/rate)))
	}
	original := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(mix, rate))(t))
	create := fmt.Sprintf(`{"title":"Crossing","production":{"mode":"avatar-audio","avatar":%q,
		"presenter":"Reader","presenters":[{"id":"Reader","framing":"bust","layout":"full","portrait":%q,"likeness_consent":true},
		{"id":"Inset","framing":"headshot","layout":"pip","portrait":%q,"likeness_consent":true}],
		"recording":%q,"stem":[{"parts":[%q]},{"parts":[%q]}],
		"ranges":[{"from":0,"to":%d,"speaker":"Reader"},{"from":%d,"to":%d,"speaker":"Reader"}]}}`,
		ws.capabilities[len(ws.capabilities)-1].Recipe, portrait, portrait, original, guide, guide, join, join, len(mix))
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)

	// Hold the encoder at its first published checkpoint until the page's
	// stop request reaches the real handler, independent of encoding speed.
	waiting, release := context.WithCancel(t.Context())
	defer release()
	changed := h.studio.Changed
	h.studio.Changed = func() {
		changed()
		s, err := h.studio.State(t.Context(), "crossing")
		if err == nil && s.Pending != nil && s.Run.Running && s.Run.Lines == 1 {
			<-waiting.Done()
		}
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h.ServeHTTP(w, r)
		if r.URL.Path == "/bookstudio/stop" {
			release()
		}
	}))
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Timeline shot"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.press = name => pressStudio(panel,name);
  window.takes = () => get("Recorded take").options;
  return true;
})()`)
	}
	open()
	check(`(press("Animate speakers"),true)`)
	settle(`statusOfFilm()==="Everything is made." && takes().length===2`)
	check(`(press("Approve recorded take"),true)`)
	settle(`takes()[0].text.includes("Approved")`)
	check(`(press("Approve recorded take"),true)`)
	settle(`takes()[1].text.includes("Approved")`)
	check(`(choose(get("Timeline shot"),get("Timeline shot").options[1].value),
  choose(get("Active presenter"),"Inset"),press("Save performance"),true)`)
	settle(`statusOfFilm().includes("shots 1") && !get("Original picture").src`)
	check(`(press("Animate speakers"),true)`)
	settle(`statusOfFilm()==="Everything is made." && get("Original picture")?.readyState>0`)
	check(`takes()[0].text.includes("Approved") && takes()[1].text.includes("Review")`)
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": `press("Review take")`, "userGesture": true}, nil))
	settle(`get("Current performance").textContent.startsWith("Inset speaking") && !get("Recorded performance").paused`)
	check(`(press("Approve recorded take"),true)`)
	settle(`takes()[1].text.includes("Approved")`)
	check(`(choose(get("Output quality"),"final"),press("Export MP4"),true)`)
	settle(`get("Output progress").textContent==="Rendered picture 1 of 2"`)
	check(`(press("Stop render"),true)`)
	settle(`get("Output progress").textContent==="it was stopped"`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(!get("Rendered output") && get("Output range").value==="production" && (press("Resume render"),true))`)
	settle(`get("Rendered output")?.readyState>0`)
	run := testcheck.Must(h.studio.Progress(ctx, "crossing", 0))(t)
	if len(run.Said) < 2 || run.Said[0] != "Reused picture 1 of 2" || run.Said[1] != "Rendered picture 2 of 2" {
		t.Fatalf("expected one reused window after resume: %+v", run)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`get("Rendered output")?.readyState>0`)
	state := testcheck.Must(h.studio.State(ctx, "crossing"))(t)
	if len(ws.inputs) != 3 || state.Production.Recording != original || len(state.Recorded) != 2 ||
		state.Recorded[0].Clip != raw || state.Recorded[1].Clip == raw {
		t.Fatalf("expected just one replacement and the original mix: %v, %+v", ws.executed, state.Recorded)
	}
	for _, in := range ws.inputs {
		var shot latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(in, &shot))
		if shot.DrivingAudio != guide {
			t.Fatalf("expected speech stem to drive the picture: %s", in)
		}
	}
	dir := t.TempDir()
	testcheck.NoError(t, browser.DownloadTo(ctx, dir))
	check(`(panel.querySelector('a[download="crossing-production.mp4"]').click(),!overgo.errors.length)`)
	testcheck.NoError(t, browser.AwaitDownload(ctx, "crossing-production.mp4"))
	checkRecordingExport(t, filepath.Join(dir, "crossing-production.mp4"), mix)
}

func checkRecordingExport(t *testing.T, path string, mix []float32) {
	t.Helper()
	ctx := t.Context()
	const rate, fps = 44100, 24
	shape := testcheck.Must(media.DecodeMP4Shape(testcheck.Must(os.ReadFile(path))(t)))(t)
	if shape.FPS != fps || shape.Frames != 109 {
		t.Fatalf("expected 55 full frames and 54 inset frames: %+v", shape)
	}
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, path, "", fps, shape.Frames, 32, 18))(t)
	if len(frames) != shape.Frames {
		t.Fatalf("decoded %d of %d frames", len(frames), shape.Frames)
	}
	// The portrait (grey level 113) moves from the centre to the lower
	// right against black. Check both positions through the join.
	for i, frame := range frames {
		lit := func(x, y int) bool { return color.GrayModel.Convert(frame.At(x, y)).(color.Gray).Y > 60 }
		if lit(16, 9) != (i < 55) || lit(29, 15) != (i >= 55) {
			t.Fatalf("wrong picture at frame %d", i)
		}
	}
	data := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t),
		Args: []string{"-v", "error", "-i", path, "-map", "0:a", "-ac", "1", "-f", "f32le", "pipe:1"}}))(t)
	heard := testcheck.Must(media.DecodeFloat32LE(data))(t)
	if len(heard) < len(mix) || len(heard)-len(mix) >= 1024 {
		t.Fatalf("decoded %d samples, expected %d plus AAC padding", len(heard), len(mix))
	}
	// As in TestBookStudioAvatarChapterExport, allow less than one
	// full-scale sample's squared error per frame for lossy AAC.
	for start := 0; start < len(mix); start += rate / fps {
		var residual float64
		for i := start; i < min(start+rate/fps, len(mix)); i++ {
			d := float64(heard[i] - mix[i])
			residual += d * d
		}
		if residual >= 1 {
			t.Fatalf("changed mix at sample %d: squared error %g", start, residual)
		}
	}
}
