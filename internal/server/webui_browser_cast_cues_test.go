package server

import (
	"encoding/json"
	"fmt"
	"image/color"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserBookStudioCastCues(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "direct an exchange in Chromium with saved performances")
	png, wav, clip := avatarClipFixture(t)
	h, _, raw := avatarStudioFixture(t, png, wav, clip)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	blue := shotAttachment(t, h, media.PNGMediaType, png)
	red := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 480, 576, color.RGBA{R: 255, A: 255}))
	mix := shotAttachment(t, h, media.WAVMediaType, wav)
	wave, _, err := media.DecodeAudio(t.Context(), wav, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	end := len(wave.Samples)
	clear(wave.Samples[:end/8])
	reply := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(wave.Samples, 44100))(t))
	create := fmt.Sprintf(`{"title":"Exchange","production":{"mode":"avatar-audio","avatar":%q,"speech":%q,
		"presenter":"Blue","presenters":[{"id":"Blue","framing":"bust","layout":"full","portrait":%q,"likeness_consent":true},
		{"id":"Red","framing":"headshot","layout":"full","portrait":%q,"likeness_consent":true}],
		"recording":%q,"sources":[{"title":"Question","parts":[%q]},{"title":"Answer","parts":[%q]}],
		"ranges":[{"from":0,"to":%d,"speaker":"Blue","text":"Who is there?","performance":{"listener":"Red"}},
		{"from":%d,"to":%d,"speaker":"Blue","text":"It is me."}]}}`,
		ws.capabilities[len(ws.capabilities)-1].Recipe, ws.capabilities[1].Recipe, blue, red, mix, mix, reply, end, end, 2*end)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Timeline shot"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.set = (label,value) => choose(get(label),value);
  window.press = name => pressStudio(panel,name);
  window.answer = () => set("Timeline shot",get("Timeline shot").options[1].value);
  return !!get("Active presenter") && laneShown(get("Active presenter"));
})()`)
	}
	open()
	check(`(get("Silent listener").value==="Red" && get("Camera").textContent.includes("bust") && get("Neutral camera prompt")?.checked===false)`)
	check(`(() => {
  answer(); set("Active presenter","Red"); set("Silent listener","Blue");
  get("Neutral camera prompt").click();
  if (!get("Camera").textContent.includes("headshot")) return false;
  const seek = get("Scrub timeline");
  seek.value = 11025; seek.dispatchEvent(new Event("input"));
  press("Add cue at playhead");
  if (get("Cue start").valueAsNumber !== .25) return false;
  set("Cue end",1); set("Gaze","left"); set("Gesture","wave"); set("Facial expression","smile");
  press("Save performance");
  return true;
})()`)
	settle(`get("Timeline shot")?.selectedOptions[0]?.text.includes("Red") && get("Gesture")?.value==="wave"`)
	check(`(press("Animate speakers"),true)`)
	settle(`statusOfFilm()==="Everything is made." && get("Original picture")?.readyState>0`)
	state := testcheck.Must(h.studio.State(ctx, "exchange"))(t)
	if len(ws.inputs) != 2 || len(state.Recorded) != 2 || state.Recorded[0].Clip == raw || state.Recorded[1].Clip == raw || state.Recorded[0].Clip == state.Recorded[1].Clip {
		t.Fatalf("expected two composed turns, got %+v (%v)", state.Recorded, ws.executed)
	}
	request := func(n int, portrait, audio artifact.ID, want string) {
		t.Helper()
		var r struct {
			Portrait artifact.ID `json:"reference_1"`
			Audio    artifact.ID `json:"driving_audio"`
			Prompt   string
		}
		testcheck.NoError(t, json.Unmarshal(ws.inputs[n], &r))
		if r.Portrait != portrait || r.Audio != audio || !strings.Contains(r.Prompt, want) {
			t.Fatalf("request %d: %+v, want %q", n, r, want)
		}
	}
	request(0, blue, mix, "directly to camera")
	request(1, red, reply, "Steady front-facing headshot of the person in <Picture 1> looking directly at the camera. From 0.250000 to 1.000000 seconds, expression: smile. gaze: left. gesture: wave.")
	settle(`get("Current performance").textContent.startsWith("Blue speaking") && get("Source recording").readyState>0`)
	// Two paused samples twenty milliseconds apart straddle frame six.
	// Wait for the audio seek to reach the monitor before checking the
	// muted video. A playback drift allowance would leave frame five up.
	settle(`get("Recorded performance")?.readyState>=2`)
	for _, at := range []int{240, 260, 240} {
		check(fmt.Sprintf(`(async () => {
  const audio = get("Source recording"), video = get("Recorded performance");
  const target = %d / 1000;
  await new Promise(resolve => {
    audio.addEventListener("seeked", resolve, { once:true });
    audio.currentTime = target;
  });
  return audio.paused && video.paused && video.muted && !audio.muted && video.currentTime === target;
})()`, at))
		settle(fmt.Sprintf(`(() => {
  const video = get("Recorded performance");
  if (video.seeking || video.readyState < 2) return false;
  const frame = new VideoFrame(video);
  const index = Math.round(frame.timestamp * 24 / 1e6);
  frame.close();
  return index === %d;
})()`, at*24/1000))
	}
	testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{"expression": `
  window.first = get("Source recording"); first.currentTime = 2; first.play()`, "userGesture": true}, nil))
	settle(`get("Source recording")!==first && !get("Source recording").paused && get("Recorded performance").muted &&
  !get("Recorded performance").paused && get("Current performance").textContent.startsWith("Red speaking") &&
  get("Current performance").textContent.includes("Blue held") && get("Current performance").textContent.includes("wave")`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(answer(),get("Neutral camera prompt").checked && get("Silent listener").value==="Blue" && get("Gesture").value==="wave" && get("Original picture").muted && !get("Timeline sound").muted)`)
	check(`(set("Gesture","nod"),press("Save performance"),true)`)
	settle(`statusOfFilm().includes("shots 1") && !get("Original picture").src`)
	edited := testcheck.Must(h.studio.State(ctx, "exchange"))(t)
	if edited.Recorded[0] != state.Recorded[0] || edited.Recorded[1].Raw.Valid() || edited.Recorded[1].Clip.Valid() || edited.Production.Recording != mix || edited.Screens[1].Sound != reply {
		t.Fatalf("wrong invalidation: %+v", edited.Recorded)
	}
	check(`(press("Animate speakers"),true)`)
	settle(`statusOfFilm()==="Everything is made."`)
	if len(ws.inputs) != 3 {
		t.Fatal(ws.executed)
	}
	request(2, red, reply, "gesture: nod.")

	// A visual word cue keeps the accepted script audition and its voice.
	check(`(() => {
  const form = [...panel.querySelectorAll("details")].find(d => d.firstChild.textContent === "Project Settings");
  form.open = true; choose(modeOf(form),"avatar-script");
  inputOf(form,"Reading script").value="Turn back now."; pressStudio(form,"Save settings"); return true;
})()`)
	settle(`!!get("Script line")`)
	check(`(press("Audition this line"),true)`)
	settle(`get("Line audio")?.readyState>0`)
	check(`(press("Accept line"),true)`)
	settle(`get("Line status")?.textContent.startsWith("Accepted")`)
	check(`(get("Neutral camera prompt").click(),press("Add visual cue"),set("Cue word","1"),set("Gaze","down"),press("Save line"),true)`)
	settle(`!get("Script line").disabled && get("Gaze")?.value==="down" && get("Line status").textContent.startsWith("Accepted")`)
	check(`(press("Render this line"),true)`)
	settle(`get("Line take")?.readyState>0`)
	if len(ws.inputs) != 5 {
		t.Fatal(ws.executed)
	}
	request(4, blue, mix, "looking directly at the camera. From 0.750000 to 1.500021 seconds, gaze: down.")
	check(`!overgo.errors.length`)
}
