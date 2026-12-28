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
	"overgo/internal/dataset"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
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
 return !!findTurn("Analyze recording");
 })()`)
	}
	open()
	check(`(previewShows("Opening · 00:00") && (get("Recording sections").querySelectorAll("button")[1].click(),true))`)
	settle(`get("Source recording").currentTime===.25 && previewShows("Question · 00:00")`)
	check(`(press("Full recording"),press("Analyze recording"),true)`)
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
	check(`(press("Analyze recording"),true)`)
	settle(`!!findTurn("Unknown voice · 0.250 s – 2.000 s")`)
	publish("overgo/speech-turns/v1", recipecontract.SpeechTurns{Source: source, Turns: []recipecontract.SpeechTurn{
		{Span: recipecontract.SampleSpan{End: rate + rate/2}, Speaker: "Red"},
		{Span: recipecontract.SampleSpan{Start: rate, End: 2 * rate}, Speaker: "untrusted-name"},
	}})
	check(`(press("Analyze recording"),true)`)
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
	check(`(press("Analyze recording"),true)`)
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

func TestWebUIBrowserStudioRecordingAnalysis(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "review saved recording evidence and edit word subtitles in Chromium")
	h, _ := studioFixture(t)
	const rate = 16000
	wav := testcheck.Must(media.EncodeWAVPCM16(make([]float32, rate), rate))(t)
	mix := shotAttachment(t, h, media.WAVMediaType, wav)
	create := fmt.Sprintf(`{"title":"Interview","production":{"mode":"avatar-audio","recording":%q,"locks":{"captions":true},
	"presenter":"Host","presenters":[{"id":"Host","description":"Blue glasses","framing":"bust","layout":"full"}]}}`, mix)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=interview")
	defer browser.Close()
	open := studioPage(t, check, settle, `!!document.querySelector('#panel-bookstudio [aria-label="Source recording"]')`, `
 window.btn = name => [...panel.querySelectorAll("button")].find(b => b.textContent===name && laneShown(b));
 window.hit = name => { const b=btn(name); if(!b || b.disabled) return false; b.focus(); b.click(); return true; };
 window.review = () => get("Turn suggestions").innerText;
 window.first = "Hold · 0.100 s – 0.500 s";
 return !!btn("Analyze recording");`)
	open()
	check(`hit("Analyze recording")`)
	settle(`review().includes("No saved word timestamps")`)
	check(`!btn("Save timed ranges")`)

	// Real inspection and run lineage. Neither speaker token grants
	// permission to animate a presenter or appears in the review.
	store := h.config.Repository
	inspection := testcheck.Must(dataset.InspectAudio(ctx, store, wav, dataset.AudioPayloadOrigin{Container: mix}, dataset.AudioInspectionPolicy{
		MaximumEncodedBytes: uint64(len(wav)), MaximumSamples: rate, ClipThreshold: 1, Admission: recipecontract.AudioAdmissionPolicy{MinimumChannels: 1, MaximumChannels: 1},
	}))(t)
	source := inspection.Signal.Source
	alignment := recipecontract.TimestampedAlignment{Source: source, Transcription: testutil.ArtifactID(t, artifact.KindOutput, "transcript"), Items: []recipecontract.AlignedText{
		{Text: "take", Span: recipecontract.SampleSpan{Start: 1600, End: 3200}},
		{Text: "two", Span: recipecontract.SampleSpan{Start: 6000, End: 8000}},
		{Text: "two", Span: recipecontract.SampleSpan{Start: 11200, End: 14400}},
	}}
	turns := recipecontract.SpeechTurns{Source: source, Turns: []recipecontract.SpeechTurn{
		{Speaker: "private-A", Span: recipecontract.SampleSpan{End: 8000}}, {Speaker: "private-B", Span: recipecontract.SampleSpan{Start: 8000, End: rate}},
	}}
	track := testcheck.Must(artifact.JSONContent(speechactivity.SpeechTurnsContract(), turns))(t)
	aligned := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment/v1"}, alignment))(t)
	report := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/timed-words/v1"}, speechactivity.TimedWords{
		Source: source, Alignment: aligned.Descriptor.ID, TextSource: "heard", Speakers: track.Descriptor.ID, SpeakerTerms: "CC-BY-NC-4.0", Words: testcheck.Must(speechactivity.AttributeWords(ctx, alignment, turns, nil))(t),
	}))(t)
	recipe := testutil.ArtifactID(t, artifact.KindRecipe, "recognizer")
	testutil.PublishArtifact(t, store, recipe)
	request := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-alignment-request/v1"}, speechactivity.AlignmentRequest{
		Span: recipecontract.SampleSpan{End: rate}, Timing: speechactivity.WordTiming{WindowSamples: rate, Diarization: testutil.ArtifactID(t, artifact.KindRecipe, "speakers")},
	}))(t)
	run := testcheck.Must(runrecord.NewRun(recipe, runrecord.OutcomeSucceeded, []artifact.ID{request.Descriptor.ID, inspection.SignalID, track.Descriptor.ID, mix, source.Profile}, []artifact.ID{aligned.Descriptor.ID, report.Descriptor.ID}, ""))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "interview/words", Contents: []artifact.Content{request, track, aligned, report, testcheck.Must(run.Content())(t)}, Lineage: run.Lineage()}))(t)
	check(`hit("Analyze recording")`)
	settle(`!!btn("Save timed ranges")`)
	check(`btn("Save timed ranges").disabled && review().includes("CC-BY-NC-4.0") && review().includes("Voice 1") && review().includes("Voice 2") && !review().includes("private-") && hit("Unlock captions")`)
	settle(`!!btn("Lock captions") && !btn("Save timed ranges")`)
	check(`hit("Analyze recording")`)
	settle(`!!get("Align pasted text")`)
	check(`(choose(get("Align pasted text"),"two"),review().includes("more than once") && btn("Save timed ranges").disabled)`)
	check(`(choose(get("Align pasted text"),"wrong words"),review().includes("No match") && btn("Save timed ranges").disabled)`)
	check(`(choose(get("Align pasted text"),"two two"),hit("Voice 1 · 0.375 s – 0.500 s") &&
 get("Range transcript").value==="two" && !get("Range speaker").value && +get("Start sample").value===6000)`)
	check(`(choose(get("Align pasted text"),"Take two! Two?"),review().includes("Take two!") && hit("Save timed ranges"))`)
	settle(`!!btn(first) && !!btn("Hold · 0.700 s – 0.900 s")`)
	check(`hit(first) && !get("Range speaker").value && get("Range transcript").value==="Take two!"`)
	check(`(() => {
  const words=get("Range transcript");
  words.value="Take another three!";
  words.dispatchEvent(new Event("input"));
  if (!btn("Save range").disabled) return false;
  words.value="Take three!";
  words.dispatchEvent(new Event("input"));
  return hit("Save range");
})()`)
	settle(`get("Shot caption").value==="Take three!"`)
	check(`hit("Undo the last change")`)
	settle(`get("Shot caption").value==="Take two!"`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`hit(first) && get("Range transcript").value==="Take two!" && get("Snap to").textContent.includes("Word (timed)")`)
	settle(`get("Source recording").readyState > 0 && !get("Source recording").seeking && get("Current transcript").textContent==="Take"`)
	check(`(get("Source recording").currentTime=.4,true)`)
	settle(`get("Current transcript").textContent==="two!"`)
	check(`(get("Source recording").currentTime=.3,true)`)
	settle(`get("Current transcript").textContent===""`)
	check(`(() => {
  choose(get("Snap to"), "Word");
  const seek = get("Scrub timeline");
  seek.value=4300;
  seek.dispatchEvent(new Event("input"));
  return +seek.value===4400 && !!panel.querySelector('a[download][href*="part=export"]');
})()`)
	read := recordingArchive(t, h, "interview")
	want := "1\n00:00:00,100 --> 00:00:00,200\nTake\n\n2\n00:00:00,375 --> 00:00:00,500\ntwo!\n\n3\n00:00:00,700 --> 00:00:00,900\nTwo?\n\n"
	if got := string(read("subtitles.srt")); got != want || !bytes.Equal(read("recordings/mix-1.wav"), wav) {
		t.Fatalf("wrong subtitles or recording after undo: %q", got)
	}
	state := testcheck.Must(h.studio.State(ctx, "interview"))(t)
	if state.Soundtrack.Mix[0].File != mix || len(state.Production.Ranges) != 2 || len(state.Recorded) != 0 || len(h.config.Workflows.(*nativeMediaWorkspace).inputs) != 0 {
		t.Fatal("review changed the recording, cast a speaker or ran a model")
	}
	// Limit this presenter's scope after review. The recording editor
	// must retire its own archive link along with the output controls.
	check(`(() => {
  const name = get("New pack ID"), library = name.closest("details");
  library.open = true;
  name.value = "host";
  name.dispatchEvent(new Event("input"));
  library.querySelector('[type=checkbox]').click();
  return hit("Save pack");
})()`)
	settle(`panel.innerText.includes("no permission for transfer") && !panel.querySelector('a[download][href*="part=export"]')`)
	requireStatus(t, serveTestRequest(h, http.MethodGet, "/bookstudio/file?film=interview&part=export", ""), http.StatusUnprocessableEntity)
}
