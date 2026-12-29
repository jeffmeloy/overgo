package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/color"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognition"
	"overgo/internal/speechsynth"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

type avatarPage struct {
	h                *Handler
	browser          *webuilane.Browser
	check, settle    func(string)
	png, recording   []byte
	draws, cancelled atomic.Int32
	sound            artifact.ID
}

// Keep the initial draws open until Chromium disconnects. The rest
// replay saved colours and the supplied recording on the real SSE clock.
func openAvatarPage(t *testing.T, held int32, failPreview bool) *avatarPage {
	t.Helper()
	requireWebUILane(t, "avatar turns use Chromium and saved host media")
	const rate, samples = 16000, 16001
	pcm := make([]float32, samples)
	for i := range pcm {
		pcm[i] = float32(i%64) / 128
	}
	png := syntheticSolidPNG(t, 32, 32, color.RGBA{R: 100, A: 255})
	base, _ := studioFixture(t)
	voice := testcheck.Must(speechsynth.WAVContent(speechsynth.Audio{PCM: pcm, Channels: 1, SampleRate: rate, Complete: true}))(t)
	ws := base.config.Workflows.(*nativeMediaWorkspace)
	ws.completion[recipe.TaskSpeech] = operation.Completion{Run: ws.completion[recipe.TaskSpeech].Run, Outputs: []artifact.ID{voice.Descriptor.ID}}
	video := &ws.capabilities[len(ws.capabilities)-1]
	bindAvatarFixture(t, base, video)
	page := &avatarPage{png: png, recording: voice.Data, sound: voice.Descriptor.ID}
	saved := make([][]float32, 2)
	for i := range saved {
		saved[i] = make([]float32, 288*384*3)
		for j := range 288 * 384 {
			saved[i][j] = float32(2*i - 1)
		}
	}
	video.avatar.Stream = func(ctx context.Context, _ string, r media.AvatarRequest, send func(media.AvatarFrame) error) error {
		draw := page.draws.Add(1)
		if failPreview && draw == 5 {
			if r.NextSpeech == nil {
				t.Error("preview was not driven by the speech workflow")
			}
			return fmt.Errorf("video is unavailable")
		}
		clock, err := video.avatar.Plan(r)
		if err != nil {
			return err
		}
		if draw <= held {
			defer func() {
				if ctx.Err() != nil {
					page.cancelled.Add(1)
				}
			}()
		}
		for i := range clock.VisibleFrames {
			if err := send(media.AvatarFrame{Index: i, SampleStart: clock.SampleAt(i), SampleEnd: clock.SampleAt(i + 1), RGB: saved[i%2]}); err != nil {
				return err
			}
		}
		if draw <= held {
			<-ctx.Done()
			return ctx.Err()
		}
		return nil
	}
	store := base.config.Repository
	hearing := testutil.ArtifactID(t, artifact.KindRecipe, "avatar-hearing")
	batch := artifact.Batch{Key: "avatar/hearing", Contents: []artifact.Content{voice}, Artifacts: []artifact.Descriptor{{ID: hearing}, {ID: testutil.ArtifactID(t, artifact.KindModel, "response-model")}}}
	var answers []operation.Completion
	for i, segments := range [][]recipecontract.ActivitySegment{{{Span: recipecontract.SampleSpan{End: rate}, Confidence: 0.9}}, {}} {
		spans := testcheck.Must(speechactivity.SegmentsContent(segments))(t)
		run := testutil.ArtifactID(t, artifact.KindRun, fmt.Sprint("avatar-hearing-", i))
		batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: run})
		batch.Contents = append(batch.Contents, spans)
		answers = append(answers, operation.Completion{Run: run, Outputs: []artifact.ID{spans.Descriptor.ID}})
	}
	testcheck.Must(store.Commit(t.Context(), batch))(t)
	ws.capabilities = append(ws.capabilities, WorkflowCapability{
		Task: recipe.TaskTranscription, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "avatar-asr"),
		Outputs: []recipe.Output{{Name: "transcript", Data: recipe.DataTranscription}},
		Stages:  []recipe.Stage{{Node: recipe.Node{ID: "transcribe", Module: "test.transcribe"}}},
	}, WorkflowCapability{
		Task: recipe.TaskActivityDetection, Recipe: hearing,
		Outputs: []recipe.Output{{Name: "segments", Data: recipe.DataActivitySegments}},
		Stages:  []recipe.Stage{{Node: recipe.Node{ID: "detect", Module: "test.hear"}}},
		Controls: []workflowControl{{Name: "recording", Type: workflowControlArtifact, Media: "audio", Audio: &speechrecognition.InputRequirements{
			Format: recipecontract.AudioFormat{SampleRate: rate, Channels: 1, Encoding: "pcm-f32le"}, MaximumEncodedBytes: speechactivity.PageMemoryBytes, MaximumSamples: speechactivity.PageSamples,
		}}},
	})
	var ask atomic.Int32
	ws.answer = func(c WorkflowCapability, _ json.RawMessage) (operation.Completion, bool) {
		if c.Task == recipe.TaskActivityDetection {
			return answers[(ask.Add(1)-1)%2], true
		}
		return operation.Completion{}, false
	}
	h := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Good", " morning.\n", "Welcome!"}}), func(c *Config) {
		c.Workflows, c.OvergoDBPath, c.FFmpegPath = ws, ws.root, testcheck.Must(media.FFmpeg())(t)
		c.MaxConcurrent = 4
	})
	portrait := shotAttachment(t, h, media.PNGMediaType, png)
	create := fmt.Sprintf(`{"title":"Live","production":{"mode":"avatar-script","reading":"Offline line.","speech":%q,"avatar":%q,"presenter":"Alex","presenters":[{"id":"Alex","portrait":%q,"likeness_consent":true,"framing":"headshot","layout":"full"}]}}`, ws.capabilities[1].Recipe, video.Recipe, portrait)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	t.Cleanup(server.Close)
	_, browser, check, settle := openBrowserLeg(t, server.URL)
	t.Cleanup(func() { browser.Close() })
	settle(webuilane.TabBuilt("chat") + ` && !!document.querySelector('#panel-chat .composer textarea')`)
	check(`(() => {
  window.panel = document.querySelector('#panel-chat');
` + projectControls + `
  window.button = text => [...panel.querySelectorAll("button")].find(b => b.textContent === text);
  window.get = label => inputOf(panel, label);
  window.probe = {starts:[], stops:0, live:0, pictures:[], requests:[], speech:[], videoUploads:0, audioUploads:0, mic:0, turn:0};
  const Native = window.AudioContext;
  window.AudioContext = class extends Native {
    createBufferSource() {
      const source = super.createBufferSource(), start = source.start.bind(source), stop = source.stop.bind(source), disconnect = source.disconnect.bind(source);
      source.start = at => { probe.live++; probe.starts.push({n:source.buffer.length, first:source.buffer.getChannelData(0)[0], at}); return start(at); };
      source.stop = () => { probe.stops++; stop(); };
      source.disconnect = () => { probe.live--; disconnect(); };
      return source;
    }
  };
  const draw = CanvasRenderingContext2D.prototype.putImageData;
  CanvasRenderingContext2D.prototype.putImageData = function(p,...args) { if(this.canvas.matches('.live-avatar')) probe.pictures.push(p.data[0]); return draw.call(this,p,...args); };
  navigator.mediaDevices.getUserMedia = async () => {
    probe.turn++;
    const c = new Native(); await c.resume();
    const sound = c.createOscillator(), out = c.createMediaStreamDestination();
    sound.connect(out); sound.start(); probe.mic++;
    const track = out.stream.getAudioTracks()[0], stop = track.stop.bind(track);
    track.stop = () => { probe.mic--; stop(); c.close(); };
    return out.stream;
  };
  const real = window.fetch;
  window.fetch = async (url, opts) => {
    if (url === '/v1/audio/transcriptions') return new Response(JSON.stringify({text:"Another question"}));
    if (url === '/v1/videos/generations') probe.requests.push({body:JSON.parse(opts.body),signal:opts.signal});
    if (url === '/generation/run') {
      const request = JSON.parse(opts.body);
      if (request.task === 'speech') probe.speech.push(request.input);
      if (request.task === 'activity-detection') await probe.onVoice?.[probe.turn];
    }
    if (url === '/artifacts/intake' && opts.body.type === 'video/mp4') probe.videoUploads++;
    if (url === "/artifacts/intake" && opts.body.type === "audio/wav") probe.audioUploads++;
    return real(url,opts);
  };
  return button('Live avatar')?.getAttribute('aria-pressed') === 'false';
})()`)
	page.h, page.browser, page.check, page.settle = h, browser, check, settle
	return page
}

func TestWebUIBrowserAvatarTurns(t *testing.T) {
	t.Parallel()
	page := openAvatarPage(t, 2, true)
	ctx, browser, check, settle := t.Context(), page.browser, page.check, page.settle
	say(t, ctx, browser, "Text alone")
	settle(`!!document.querySelector('.msg.assistant .read-aloud') && !document.querySelector('.send-button').disabled`)
	check(`probe.requests.length === 0 && probe.speech.length === 0 && probe.mic === 0`)
	check(`(() => { get('Avatar portrait').click = () => {}; button('Live avatar').click(); attachStudio(panel, 'Avatar portrait','image/png','` + base64.StdEncoding.EncodeToString(page.png) + `'); return true; })()`)
	say(t, ctx, browser, "Show me")
	settle(`probe.starts.length >= 2 && probe.pictures.length && !document.querySelector('.send-button').disabled`)
	check(`(() => {
    if(probe.speech.length !== 1 || probe.speech[0].text !== "Good morning." || probe.requests[0].body.record) throw Error(JSON.stringify(probe));
    button("Stop avatar").click();
    return !probe.live && probe.stops && probe.requests[0].signal.aborted && get("Live presenter").hidden;
  })()`)
	// Let the second utterance interrupt a visible reply, even if encoding
	// its first pictures takes longer than the microphone's first chunk.
	// Keep the next detection behind switching voice turns off.
	check(`(() => {
    probe.onVoice = {
      2:new Promise(resolve => probe.interrupt = resolve),
      3:new Promise(resolve => probe.finish = resolve)
    };
    button("Voice turns").click();
    panel.querySelector('.dictate-button').click();
    return true;
  })()`)
	settle(`probe.requests.length === 2 && !get("Live presenter").hidden`)
	check(`(probe.interrupt(), true)`)
	settle(`probe.requests[1].signal.aborted && !probe.live && get("Live presenter").hidden`)
	settle(`probe.requests.length === 3 && probe.mic === 1`)
	check(`(() => { button('Voice turns').click(); probe.finish(); return true; })()`)
	settle(`probe.requests.length === 4 && !probe.live && button("Stop avatar").hidden`)
	check(`probe.requests.every(r => !r.body.record && r.body.width === 288 && r.body.height === 384) && probe.speech.map(s=>s.text).join('|') === 'Good morning.|Good morning.|Good morning.|Welcome!' &&
    probe.starts.slice(-25).every((s,i)=>s.n === (i===24?1:Math.floor((i+1)*16000/24)-Math.floor(i*16000/24)) && s.first === (Math.floor(i*16000/24)%64)/128) &&
    probe.videoUploads === 0 && probe.pictures.includes(255) && !overgo.errors.length`)
	if page.cancelled.Load() != 2 {
		t.Fatalf("server observed %d of two cancellations", page.cancelled.Load())
	}
	// A failed first picture falls back to exactly one speech buffer. Stop
	// while it is playing, before the next phrase can take over.
	check(`(window.beforeFallback = probe.starts.length, button("Fast preview · 192 × 256").click(), true)`)
	say(t, ctx, browser, "Keep talking")
	settle(`panel.textContent.includes("playing speech only") && probe.live === 1`)
	check(`(() => {
    button('Stop avatar').click();
    return probe.requests[4].body.speech.input.text === "Good morning." && !probe.requests[4].body.driving_audio &&
      probe.requests[4].body.width === 192 && probe.requests[4].body.height === 256 &&
      probe.starts.length === beforeFallback+1 && !probe.live && get("Live presenter").hidden;
  })()`)
	if page.draws.Load() != 5 {
		t.Fatalf("preview failed before the requested draw, saw %d draws", page.draws.Load())
	}
}

func TestWebUIBrowserStudioLiveInsert(t *testing.T) {
	t.Parallel()
	const rate = 16000
	page := openAvatarPage(t, 1, false)
	check, settle := page.check, page.settle
	check(`(location.hash = "bookstudio",true)`)
	settle(`!!document.querySelector("#panel-bookstudio [aria-label='Rehearsal status']")`)
	check(`(() => {
    window.panel = document.querySelector('#panel-bookstudio');
    probe.audioUploads = 0;
    get('Rehearsal status').closest('details').open = true;
    window.statusIs = text => get("Rehearsal status")?.textContent.includes(text);
    get('Rehearsal question').value = 'Say hello';
    window.micSource=navigator.mediaDevices.getUserMedia;
    navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException("Blocked","NotAllowedError")};
    button("Record microphone").focus();
    return document.activeElement === button("Record microphone");
  })()`)
	pressKey(t, t.Context(), page.browser, "Enter", 13)
	settle(`statusIs("Microphone access denied") && !probe.mic && !probe.requests.length`)
	check(`(() => {
    navigator.mediaDevices.getUserMedia=micSource;
    button("Review offline options").click();
    if (document.activeElement!==button("Audition line")) return false;
    button("Rehearse reply").click();
    return true;
  })()`)
	settle(`probe.requests.length===1 && probe.live>0`)
	check(`(button("Stop rehearsal").click(),probe.requests[0].signal.aborted && !probe.live)`)
	settle(`statusIs("not recording")`)
	check(`(button("Rehearse reply").click(),true)`)
	settle(`statusIs("no take recorded")`)
	check(`!probe.requests.at(-1).body.record && probe.videoUploads === 0 && !laneShown(button("Insert take"))`)
	if page.cancelled.Load() != 1 {
		t.Fatal("interrupted rehearsal kept its stream")
	}
	check(`(() => {
    attachStudio(panel, "Recorded reply","audio/wav","` + base64.StdEncoding.EncodeToString(page.recording) + `");
    button("Record from file").click();
    return true;
  })()`)
	settle(`statusIs("take ready") && +get("End sample").value===16001`)
	check(`(button("Discard take").click(), !probe.audioUploads && !probe.videoUploads && !probe.mic)`)
	check(`(button("Record microphone").click(),true)`)
	settle(`statusIs("recording · 1 s")`)
	check(`(button("Stop rehearsal").click(), true)`)
	settle(`statusIs("take ready") && probe.mic === 0`)
	check(`(button('Retake').click(), !laneShown(button("Insert take")) && probe.videoUploads === 0)`)
	settle(`statusIs("recording · 1 s")`)
	check(`(button("Stop rehearsal").click(), true)`)
	settle(`statusIs("take ready")`)
	check(`(button("Discard take").click(),button("Record reply").click(),true)`)
	settle(`statusIs("take ready")`)
	check(`(() => {
    if(probe.audioUploads || probe.videoUploads || !probe.requests.at(-1).body.record || +get("End sample").value !== 16001) return false;
    get("First sample").value = 101; get("End sample").value = 15005; button("Insert take").click(); button("Insert take").click(); return true;
  })()`)
	settle(`!!get('Timeline shot') && get('Timeline sound')?.readyState > 0 && get("Original picture")?.readyState >= 2`)
	// Sample 1000 lies inside the second picture, whose red channel is full.
	// A re-encoded or re-timed take can have the right duration and still
	// show the wrong frame at this point.
	check(`(() => {
    const scrub = get("Scrub timeline"); scrub.value = (1000 - 101) * 3;
    scrub.dispatchEvent(new Event("input"));
    return true;
  })()`)
	settle(`!get("Original picture").seeking && get("Original picture").readyState >= 2 &&
    Math.abs(get("Timeline sound").currentTime - 1000/16000) < 1/16000`)
	check(`(() => {
    const c = document.createElement("canvas").getContext("2d"), v = get("Original picture");
    c.drawImage(v,0,0); const red = c.getImageData(0,0,1,1).data[0];
    if(red < 200) throw Error("Wrong picture at sample 1000: " + red + " at " + v.currentTime + " of " + v.duration);
    return true;
  })()`)
	check(`probe.videoUploads === 1 && probe.mic === 0 && !probe.live && !overgo.errors.length`)
	state := testcheck.Must(page.h.studio.State(t.Context(), "live"))(t)
	if len(state.Screens) != 1 || state.Production.Reading != "Offline line." {
		t.Fatalf("unexpected inserted take: %+v", state.Production)
	}
	s := state.Screens[0]
	if !strings.HasPrefix(s.Shot, "rehearsal/") || s.Rate != 3*rate || s.Samples != 3*(15005-101) || s.Offset != 3*101 || s.SoundOffset != 3*101 || state.Output.Samples != s.Samples || s.Sound != page.sound || s.Speaker != "Alex" {
		t.Fatalf("shifted performance: %+v", s)
	}
	// Changing a presenter during capture must release the microphone.
	check(`(get("Rehearsal status").closest("details").open=true, button("Record microphone").click(), true)`)
	settle(`statusIs("Mic on") && probe.mic===1`)
	check(`(() => {
    const identity = get("Presenter ID");
    identity.value = "Taylor";
    identity.dispatchEvent(new Event("input", {bubbles:true}));
    if (probe.mic || laneShown(get("Rehearsal status"))) return false;
    overgo.capabilities().live_avatars=[];
    button("Save presenter").click();
    return true;
  })()`)
	settle(`!!get("Offline rehearsal") && !get("Rehearsal status") && get("Presenter").value==="Taylor"`)
	after := testcheck.Must(page.h.studio.State(t.Context(), "live"))(t)
	if len(after.Production.Rehearsals) != 1 || after.Production.Rehearsals[0].Speaker != "Alex" || after.Production.Presenter != "Taylor" {
		t.Fatal("changing presenters rewrote the accepted take", after.Production)
	}
	check(`!!button("Review offline options") && !probe.mic && !probe.live && probe.videoUploads===1 && !overgo.errors.length`)
}

// Replace the microphone at the server while the original browser is still
// receiving a picture. No Stop click or local speech detector cancels it.
func TestWebUIBrowserChatConversationSession(t *testing.T) {
	t.Parallel()
	page := openAvatarPage(t, 1, false)
	check, settle := page.check, page.settle
	settle(`!button("Voice turns").hidden && !panel.querySelector(".dictate-button").hidden`)
	check(`(() => {
    const send = window.fetch;
    probe.handles = [];
    window.fetch = (url, opts) => {
      if (url === "/interactions/voice") probe.micID = JSON.parse(opts.body).session_id;
      if (url === "/v1/responses" || url === "/v1/videos/generations" ||
          (url === "/generation/run" && JSON.parse(opts.body).task === "speech")) {
        probe.handles.push(opts.headers["X-Overgo-Voice-Turn"]);
      }
      return send(url, opts);
    };
    get("Avatar portrait").click = () => {};
    button("Live avatar").click();
    attachStudio(panel,"Avatar portrait","image/png","` + base64.StdEncoding.EncodeToString(page.png) + `");
    probe.onVoice = { 2: new Promise(resolve => probe.resume = resolve) };
    button("Voice turns").click();
    return true;
  })()`)
	pressOn(t, t.Context(), page.browser, `panel.querySelector(".dictate-button")`)
	check(`panel.querySelector(".dictate-button").getAttribute("aria-pressed") === "true"`)
	settle(`probe.requests.length === 1 && probe.pictures.length && probe.live && probe.turn === 2`)
	check(`(() => {
    if (!probe.micID || probe.handles.length !== 3 || !probe.handles[0] ||
        !probe.handles.every(id => id === probe.handles[0])) throw Error(JSON.stringify(probe.handles));
    probe.replacement = new AbortController();
    overgo.api.stream("/interactions/voice", {session_id:probe.micID},
        {signal:probe.replacement.signal, events:true}).then(() => probe.ready = true);
    return true;
  })()`)
	settle(`probe.ready && probe.requests[0].signal.aborted && !probe.live && get("Live presenter").hidden`)
	check(`(() => {
    probe.replacement.abort();
    probe.frozen = [probe.starts.length,probe.pictures.length];
    button("Voice turns").click();
    probe.resume();
    return true;
  })()`)
	settle(`!probe.mic && overgo.api.inFlight() === 0`)
	check(`probe.frozen[0] === probe.starts.length && probe.frozen[1] === probe.pictures.length &&
    probe.requests.length === 1 && probe.speech.length === 1 && !overgo.errors.length`)
	if page.cancelled.Load() != 1 {
		t.Fatalf("renderer cancellations = %d", page.cancelled.Load())
	}
}
