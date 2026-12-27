package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/color"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioSpeakerTurns(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "cast anonymous turns and render a duet in Chromium")
	png, wav, clip := avatarClipFixture(t)
	h, _, raw := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	blue := shotAttachment(t, h, media.PNGMediaType, png)
	red := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 480, 576, color.RGBA{R: 255, A: 255}))
	wave, _, err := media.DecodeAudio(t.Context(), wav, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	const rate = 44100
	end := len(wave.Samples)
	// The mix has a noisy lead-in. Both isolated guides start at sample zero.
	clear(wave.Samples[:rate])
	reply := testcheck.Must(media.EncodeWAVPCM16(wave.Samples, rate))(t)
	for i := range wave.Samples[:rate/4] {
		wave.Samples[i] = float32(i%17-8) / 128
	}
	mix := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(wave.Samples, rate))(t))
	create := fmt.Sprintf(`{"title":"Podcast","production":{"mode":"avatar-audio","avatar":%q,"recording":%q,
 "sections":[{"title":"Opening","from":0,"to":11025},{"title":"Question","from":11025,"to":44100}],
 "presenter":"Blue","presenters":[{"id":"Blue","framing":"bust","layout":"full","portrait":%q,"likeness_consent":true},
 {"id":"Red","framing":"headshot","layout":"full","portrait":%q,"likeness_consent":true}]}}`, ws.capabilities[len(ws.capabilities)-1].Recipe, mix, blue, red)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Source recording"]')`)
		check(`(() => {
 window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
 window.get = label => inputOf(panel,label);
 window.previewShows = text => get("Lip sync preview")?.textContent.includes(text);
 window.set = (label,value) => choose(get(label),value);
 window.findTurn = name => [...panel.querySelectorAll("button")].find(b => b.textContent === name && laneShown(b) && !b.disabled);
 window.press = name => {const b=findTurn(name); b.focus(); b.click()};
 window.boundary = (name,value) => {const n=get(name+" sample"); n.value=value; n.dispatchEvent(new Event("input"))};
 return !!findTurn("Suggest turns");
 })()`)
	}
	open()
	check(`(previewShows("Opening · 00:00") && (get("Recording sections").querySelectorAll("button")[1].click(),true))`)
	settle(`get("Source recording").currentTime===.25 && previewShows("Question · 00:00")`)
	check(`(press("Full recording"),press("Suggest turns"),true)`)
	settle(`get("Turn suggestions")?.textContent.includes("No saved detections")`)
	check(`(boundary("End",11025),set("Range speaker",""),press("Save range"),true)`)
	settle(`!!findTurn("Hold · 0.000 s – 0.250 s")`)
	source := recipecontract.AudioReference{Audio: mix, Profile: testutil.ArtifactID(t, artifact.KindProfile, "format")}
	publish := func(schema string, result any) {
		c := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindOutput, schema), result))(t)
		batch := testcheck.Must(artifact.NewDocumentBatch("podcast/"+c.Descriptor.ID.String(), []artifact.Content{c}, artifact.DependencyLineage(c.Descriptor.ID, mix), nil))(t)
		testcheck.Must(artifact.Publish(ctx, h.config.Repository, batch))(t)
	}
	publish("overgo/audio-activity/v1", recipecontract.ActivitySegments{Source: source, Segments: []recipecontract.ActivitySegment{{Span: recipecontract.SampleSpan{Start: rate / 4, End: 2 * rate}}}})
	check(`(press("Suggest turns"),true)`)
	settle(`!!findTurn("Unknown voice · 0.250 s – 2.000 s")`)
	publish("overgo/speech-turns/v1", recipecontract.SpeechTurns{Source: source, Turns: []recipecontract.SpeechTurn{
		{Span: recipecontract.SampleSpan{End: rate + rate/2}, Speaker: "Red"},
		{Span: recipecontract.SampleSpan{Start: rate, End: 2 * rate}, Speaker: "untrusted-name"},
	}})
	check(`(press("Suggest turns"),true)`)
	settle(`!!findTurn("Voice 1 · 0.250 s – 1.000 s") && !!findTurn("Overlap · Voice 1 + Voice 2 · 1.000 s – 1.500 s") && !!findTurn("Voice 2 · 1.500 s – 2.000 s")`)
	check(`(press("Voice 1 · 0.250 s – 1.000 s"),!get("Range speaker").value && !panel.textContent.includes("untrusted-name") &&
 (set("Range speaker","Blue"),set("Range transcript","Hello"),press("Save range"),true))`)
	settle(`!!findTurn("Blue · 0.250 s – 1.000 s")`)
	check(`(press("Blue · 0.250 s – 1.000 s"),boundary("End",22050),press("Split range"),true)`)
	settle(`!!findTurn("Blue · 0.500 s – 1.000 s")`)
	check(`(press("Blue · 0.250 s – 0.500 s"),press("Merge with next"),true)`)
	settle(`!!findTurn("Blue · 0.250 s – 1.000 s")`)
	check(`(press("Blue · 0.250 s – 1.000 s"),set("Range speaker","Red"),press("Save range"),true)`)
	settle(`!!findTurn("Red · 0.250 s – 1.000 s")`)
	check(`(press("Suggest turns"),true)`)
	settle(`!!findTurn("Overlap · Voice 1 + Voice 2 · 1.000 s – 1.500 s")`)
	check(`(!findTurn("Voice 1 · 0.250 s – 1.000 s") && (press("Red · 0.250 s – 1.000 s"),get("Range transcript").value==="Hello"))`)
	// Replace the podcast edit with one duet spanning the full fixture.
	check(`(press("Hold · 0.000 s – 0.250 s"),press("Remove range"),true)`)
	settle(`!!findTurn("Unassigned · 0.000 s – 0.250 s")`)
	check(fmt.Sprintf(`(press("Red · 0.250 s – 1.000 s"),boundary("Start",0),boundary("End",%d),set("Overlap speaker","Blue"),press("Save range"),true)`, end))
	settle(`!!findTurn("Red + Blue · 0.000 s – 2.250 s") && panel.textContent.includes("separate guides")`)
	check(`previewShows("Guides needed") && previewShows("Red + Blue")`)
	for _, g := range []struct {
		name string
		data []byte
		want string
	}{{"Red", reply, "Guides needed"}, {"Blue", reply, "Identical guides"}, {"Blue", wav, "Separate guides"}} {
		check(`(get("Guide presenter").closest("details").open=true,set("Guide presenter","` + g.name + `"),attachStudio(panel,"Presenter guide","audio/wav","` + base64.StdEncoding.EncodeToString(g.data) + `"),press("Save guide"),true)`)
		settle(`panel.textContent.includes("` + g.name + ` · Guide saved") && previewShows("` + g.want + `")`)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(press("Red + Blue · 0.000 s – 2.250 s"),get("Overlap speaker").value==="Blue" && get("Silent listener").disabled && get("Camera").textContent.includes("Red + Blue") && (press("Animate speakers"),true))`)
	settle(`statusOfFilm()==="Everything is made." && get("Recorded performance")?.readyState>0`)
	check(`get("Recorded performance").muted && !get("Source recording").muted && !overgo.errors.length`)
	state := testcheck.Must(h.studio.State(ctx, "podcast"))(t)
	if len(ws.inputs) != 2 || len(state.Recorded) != 1 || len(state.Screens) != 1 || state.Screens[0].Sound != mix || state.Screens[0].Samples != end || state.Screens[0].Clip == raw || !state.Screens[0].Clip.Valid() {
		t.Fatalf("duet requests %d, screens %+v", len(ws.inputs), state.Screens)
	}
	for i, data := range [][]byte{reply, wav} {
		var in struct {
			Portrait artifact.ID `json:"reference_1"`
			Audio    artifact.ID `json:"driving_audio"`
		}
		testcheck.NoError(t, json.Unmarshal(ws.inputs[i], &in))
		if in.Portrait != []artifact.ID{red, blue}[i] || in.Audio != testutil.ArtifactBytesID(t, artifact.KindFile, data) {
			t.Fatalf("performer %d got %+v", i, in)
		}
	}
}
