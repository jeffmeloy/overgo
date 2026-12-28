package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/color"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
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
	left := testcheck.Must(media.EncodeWAVPCM16(wave.Samples, rate))(t)
	path := filepath.Join(t.TempDir(), "two-mics.wav")
	testcheck.Must(processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
		Path: testcheck.Must(media.FFmpeg())(t), Stdin: bytes.NewReader(left),
		Args: []string{"-i", "pipe:0", "-af", "pan=stereo|c0=c0|c1=-1*c0", path},
	}))(t)
	mix := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(os.ReadFile(path))(t))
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
		c := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: schema}, result))(t)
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
	for _, pair := range [][2]string{{"Red", "1"}, {"Blue", "1"}, {"Blue", "2"}} {
		check(`(get("Guide presenter").closest("details").open=true,set("Guide presenter","` + pair[0] + `"),set("Guide source","` + pair[1] + `"),!laneShown(get("Presenter guide")) && (press("Save guide"),true))`)
		settle(`panel.textContent.includes("` + pair[0] + ` · Guide saved · Channel ` + pair[1] + `")`)
		if pair == [2]string{"Blue", "1"} {
			check(`previewShows("Identical guides")`)
		}
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	// Channel two is the first microphone with reversed polarity.
	check(`previewShows("Identical guides")`)
	track := testcheck.Must(h.studio.State(ctx, "podcast"))(t).Soundtrack
	if track.Mix[0].File != mix || len(ws.inputs) != 0 {
		t.Fatal("choosing microphones changed the mix or ran a model")
	}
	for i, who := range []string{"Red", "Blue"} {
		file := testcheck.Must(artifact.RequireTypedContent(ctx, h.repository.ReadAtHead(), track.Guides[who][0].File))(t)
		audio, _, err := media.DecodeAudio(ctx, file.Data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		if i == 1 {
			for j := range wave.Samples {
				wave.Samples[j] = -wave.Samples[j]
			}
		}
		if audio.Format.Channels != 1 || audio.Format.SampleRate != rate || !slices.Equal(audio.Samples, wave.Samples) {
			t.Fatalf("wrong microphone or sample clock for %s", who)
		}
	}
	check(`(get("Guide presenter").closest("details").open=true,set("Guide presenter","Blue"),get("Guide source").value==="2" &&
 (set("Guide source","difference"),get("Guide presenter").closest("details").innerText.includes("Shared voices cancel") && (press("Save guide"),true)))`)
	settle(`panel.textContent.includes("Blue · Guide saved · Stereo difference")`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	// Half the difference of opposite channels must reproduce the left
	// microphone exactly. The overlap still needs a second voice.
	diff := testcheck.Must(h.studio.State(ctx, "podcast"))(t).Soundtrack
	if diff.Guides["Blue"][0].MonoSignal != track.Guides["Red"][0].MonoSignal || diff.Mix[0].File != mix || len(ws.inputs) != 0 {
		t.Fatal("stereo difference changed the signal, mix or model run count")
	}
	check(`(get("Guide presenter").closest("details").open=true,set("Guide presenter","Blue"),get("Guide source").value==="difference" && previewShows("Identical guides") && (press("Remove guide"),true))`)
	settle(`previewShows("Guides needed")`)
	for _, g := range []struct {
		name string
		data []byte
		want string
	}{{"Red", reply, "Guides needed"}, {"Blue", reply, "Identical guides"}, {"Blue", wav, "Separate guides"}} {
		check(`(get("Guide presenter").closest("details").open=true,set("Guide presenter","` + g.name + `"),set("Guide source",""),attachStudio(panel,"Presenter guide","audio/wav","` + base64.StdEncoding.EncodeToString(g.data) + `"),press("Save guide"),true)`)
		settle(`panel.textContent.includes("` + g.name + ` · Guide saved") && !panel.textContent.includes("` + g.name + ` · Guide saved · Channel") && previewShows("` + g.want + `")`)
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

	// With louder backing on the right, measure the balance on a pause
	// that excludes a left-only pulse. Restore the saved span on reload.
	path = filepath.Join(t.TempDir(), "backing.wav")
	testcheck.Must(processcontrol.CombinedOutput(ctx, processcontrol.Command{
		Path: testcheck.Must(media.FFmpeg())(t),
		Args: []string{"-f", "lavfi", "-i", fmt.Sprintf("aevalsrc=0.25+if(eq(n\\,44100)\\,0.375\\,0)|0.5:s=44100,atrim=end_sample=%d", end), "-c:a", "pcm_f32le", path},
	}))(t)
	backing := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(os.ReadFile(path))(t))
	next := state.Production
	next.Recording, next.Guides = backing, nil
	body := testcheck.Must(json.Marshal(map[string]any{"film": "podcast", "at": []string{"production"}, "was": state.Production, "to": next}))(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/edit", string(body)), http.StatusOK)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(boundary("Start",11025),boundary("End",33075),get("Guide presenter").closest("details").open=true,
 set("Guide presenter","Red"),set("Guide source","balance"),press("Save guide"),true)`)
	settle(`panel.textContent.includes("Red · Guide saved · Background 0.250 s – 0.750 s")`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(set("Guide presenter","Red"),get("Guide source").value==="balance" && panel.textContent.includes("Background 0.250 s – 0.750 s"))`)
	matched := testcheck.Must(h.studio.State(ctx, "podcast"))(t).Soundtrack
	file := testcheck.Must(artifact.RequireTypedContent(ctx, h.repository.ReadAtHead(), matched.Guides["Red"][0].File))(t)
	voice, _, err := media.DecodeAudio(ctx, file.Data, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	want := make([]float32, end)
	want[rate] = .25
	if !slices.Equal(voice.Samples, want) || matched.Mix[0].File != backing || len(ws.inputs) != 2 {
		t.Fatal("the balanced guide moved the pulse, changed the mix or ran the model")
	}
}
