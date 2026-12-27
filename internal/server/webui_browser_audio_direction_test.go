package server

import (
	"encoding/base64"
	"fmt"
	"image/color"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioAudioDirection(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "direct a recording in Chromium without rendering")
	png, wav, clip := avatarClipFixture(t)
	h, _, _ := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	blue := shotAttachment(t, h, media.PNGMediaType, png)
	red := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 480, 576, color.RGBA{R: 255, A: 255}))
	wave, _, err := media.DecodeAudio(t.Context(), wav, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	const rate = 44100
	clear(wave.Samples[:rate/4])
	mix := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(wave.Samples, rate))(t))
	create := fmt.Sprintf(`{"title":"Duet","production":{"mode":"avatar-audio","avatar":%q,"recording":%q,
		"presenter":"Blue","presenters":[{"id":"Blue","framing":"bust","layout":"full","portrait":%q,"likeness_consent":true},
		{"id":"Red","framing":"headshot","layout":"full","portrait":%q,"likeness_consent":true}],
		"ranges":[{"from":11025,"to":88200,"speaker":"Blue","text":"Hello."}]}}`,
		ws.capabilities[len(ws.capabilities)-1].Recipe, mix, blue, red)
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
  window.findButton = name => [...panel.querySelectorAll("button")].find(b => b.textContent === name && laneShown(b) && !b.disabled);
  window.press = name => { const button = findButton(name); button.focus(); button.click(); };
  window.has = text => !!findButton(text);
  window.move = (side,value) => {
    const handle = get(side + " handle");
    handle.value = value;
    handle.dispatchEvent(new Event("input"));
  };
  return has("Unassigned · 0.000 s – 0.250 s");
})()`)
	}
	open()
	check(`(press("Blue · 0.250 s – 2.000 s"), press("Listener and cues"), set("Silent listener","Red"),
  press("Add cue at playhead"), set("Cue start",.25), set("Cue end",1.5),
  set("Gaze","left"), set("Gesture","wave"), set("Facial expression","smile"), has("Add pause cue"))`)
	check(`(() => {
  press("Add pause cue");
  const rows = () => [...panel.querySelectorAll('[aria-label="Facial expression"]')].filter(laneShown);
  const pause = rows().at(-1);
  if (rows().length !== 2 || pause.value !== "lips gently closed, relaxed jaw" || pause.disabled) return false;
  press("Add pause cue");
  if (rows().length !== 2 || !panel.textContent.includes("already has a cue")) return false;
  choose(pause, "lips gently closed");
  press("Save performance");
  return true;
})()`)
	settle(`get("Facial expression")?.value==="lips gently closed" && panel.textContent.includes("Red listening")`)
	check(`(press("Blue · 0.250 s – 2.000 s"), move("End",44100), press("Split range"), true)`)
	settle(`has("Blue · 1.000 s – 2.000 s")`)
	check(`(press("Blue · 0.250 s – 1.000 s"),press("Merge with next"), true)`)
	settle(`has("Blue · 0.250 s – 2.000 s")`)
	check(`(press("Undo the last change"),true)`)
	settle(`has("Blue · 1.000 s – 2.000 s")`)
	check(`(press("Blue · 1.000 s – 2.000 s"), move("Start",55124), get("Start handle").focus(), true)`)
	pressKey(t, ctx, browser, "ArrowRight", 39)
	check(`get("Start sample").valueAsNumber===55125 && (set("Range speaker","Red"),press("Save range"),true)`)
	settle(`has("Red · 1.250 s – 2.000 s")`)
	check(`(press("Red · 1.250 s – 2.000 s"),press("Listener and cues"),get("Gesture").value==="wave" &&
  get("Cue start").valueAsNumber===0 && get("Cue end").valueAsNumber===.5 &&
  (set("Silent listener","Blue"),press("Save performance"),true))`)
	settle(`panel.textContent.includes("Blue listening")`)

	// Give the instrumental break a picture without driving either face.
	check(`(press("Unassigned · 1.000 s – 1.250 s"), !get("Range speaker").value && (press("Save range"),true))`)
	settle(`has("Hold · 1.000 s – 1.250 s")`)
	check(`(() => {
  press("Hold · 1.000 s – 1.250 s");
  press("Edit cutaway");
  const menu = get("Cutaway source");
  const portrait = [...menu.options].find(o => o.text === "Portrait · Red");
  if (!portrait || portrait.value !== "` + red.String() + `" || get("Cutaway file").files.length) return false;
  choose(menu, portrait.value);
  press("Place picture");
  return true;
})()`)
	settle(`has("Cutaway · 1.000 s – 1.250 s") && panel.querySelector('img[alt="Cutaway"]')?.naturalWidth>0`)
	still := testcheck.Must(h.studio.State(ctx, "duet"))(t)
	if cuts := still.Production.Cuts; len(cuts) != 1 || cuts[0].Picture != red || cuts[0].Inset != 0 || cuts[0].From != 0 || cuts[0].To != rate/4 ||
		len(still.Recorded) != 2 || len(still.Screens) != 3 || still.Screens[1].Sound != mix || still.Screens[1].SoundOffset != rate || len(ws.inputs) != 0 {
		t.Fatalf("portrait changed the recording or drove another take: %+v", cuts)
	}
	check(`(press("Undo the last change"),true)`)
	settle(`has("Hold · 1.000 s – 1.250 s")`)
	check(`(press("Hold · 1.000 s – 1.250 s"),press("Edit cutaway"),
  attachStudio(panel,"Cutaway file","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),press("Place picture"),true)`)
	settle(`panel.querySelector('img[alt="Cutaway"]')?.naturalWidth>0`)
	check(`(press("Cutaway · 1.000 s – 1.250 s"),move("Start",48510),press("Move shared boundary"),true)`)
	settle(`has("Blue · 0.250 s – 1.100 s") && has("Cutaway · 1.100 s – 1.250 s")`)
	shifted := testcheck.Must(h.studio.State(ctx, "duet"))(t)
	if cuts := shifted.Production.Cuts; len(cuts) != 2 || cuts[0].Offset != rate/10 || cuts[0].To != 3*rate/20 ||
		cuts[1].From != 3*rate/4 || cuts[1].To != 17*rate/20 {
		t.Fatalf("cutaway lost its source time at a shared boundary: %+v", cuts)
	}
	check(`(press("Undo the last change"),true)`)
	settle(`has("Cutaway · 1.000 s – 1.250 s") && !overgo.errors.length`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`has("Cutaway · 1.000 s – 1.250 s") && !overgo.errors.length`)
	s := testcheck.Must(h.studio.State(ctx, "duet"))(t)
	r := s.Production.Ranges
	if s.Production.Recording != mix || s.Soundtrack.Samples != len(wave.Samples) || len(s.Soundtrack.Mix) != 1 || s.Soundtrack.Mix[0].File != mix ||
		len(ws.inputs) != 0 || len(s.Recorded) != 2 || s.Recorded[0].From != rate/4 || s.Recorded[0].To != rate ||
		s.Recorded[1].From != 5*rate/4 || s.Recorded[1].To != 2*rate || len(s.Screens) != 3 || s.Screens[1].Sound != mix ||
		len(s.Screens[1].Pictures) != 1 || s.Screens[1].Pictures[0].Picture != blue || s.Screens[1].Pictures[0].To != rate/4 {
		t.Fatalf("wrong mix, cutaway or mouth animation: %+v, %+v", s.Recorded, s.Screens)
	}
	if len(r) != 3 || r[0].Speaker != "Blue" || r[0].Performance.Listener != "Red" || r[0].Text != "Hello." ||
		r[1].Speaker != "" || r[2].Speaker != "Red" || r[2].Performance.Listener != "Blue" || r[2].Text != "" ||
		len(r[0].Performance.Cues) != 2 || len(r[2].Performance.Cues) != 1 {
		t.Fatalf("wrong directions: %+v", r)
	}
	pause, first, last := r[0].Performance.Cues[0], r[0].Performance.Cues[1], r[2].Performance.Cues[0]
	if pause.From != 0 || pause.To != rate/4 || pause.Expression != "lips gently closed" {
		t.Fatalf("pause did not end at the next direction: %+v", pause)
	}
	if first.From != rate/4 || first.To != 3*rate/4 || last.From != 0 || last.To != rate/2 ||
		last.Gaze != "left" || last.Gesture != "wave" || last.Expression != "smile" {
		t.Fatalf("cue moved or lost across the split: %+v, %+v", first, last)
	}
}
