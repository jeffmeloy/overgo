package server

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
	"overgo/internal/speechrecognition"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserAVoiceTurnEndsWhenTheSpeakerStops holds a voice turn that ends with no press
// (page-voice/hears-stop). With voice turns on and a model that hears speech listed, the microphone is recorded at
// the rate that model reads, each recorded second is stored once and asked of it, and the turn is sent when a second
// of silence has followed the last speech it heard: here the first second holds speech to its end, the second holds
// speech that ends half way through, and the third holds none, so the turn ends after the third and not before. The
// reply is read and the microphone taken again; the seconds of that turn hold no speech, and silence before any speech
// sends nothing: after ten such seconds the microphone is given back, since each second asked is a run of the model.
// With voice turns off a dictation asks the model nothing and ends at the press, its words left in the draft. The
// sound is a synthetic source, and what the model answers of each second is given here.
func TestWebUIBrowserAVoiceTurnEndsWhenTheSpeakerStops(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the hears-stop leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	store := media.config.Repository
	workspace.capabilities[1].Controls = []workflowControl{{Name: "text", Type: workflowControlText, Required: true}}
	const rate = 16000
	// What the model answers of each second asked, in order; the last stands for every second after it.
	heard := [][]recipecontract.ActivitySegment{
		{{Span: recipecontract.SampleSpan{Start: rate / 4, End: rate}, Confidence: 0.9}},
		{{Span: recipecontract.SampleSpan{Start: 0, End: rate / 2}, Confidence: 0.9}},
		{},
	}
	hearing := testutil.ArtifactID(t, artifact.KindRecipe, "hears-stop-hearing-recipe")
	batch := artifact.Batch{Key: "hears-stop/fixture", Artifacts: []artifact.Descriptor{{ID: hearing}}}
	answers := make([]operation.Completion, len(heard))
	for index, segments := range heard {
		spans := testcheck.Must(speechactivity.SegmentsContent(segments))(t)
		run := testutil.ArtifactID(t, artifact.KindRun, "hears-stop-run-"+string(rune('a'+index)))
		batch.Artifacts, batch.Contents = append(batch.Artifacts, artifact.Descriptor{ID: run}), append(batch.Contents, spans)
		answers[index] = operation.Completion{Run: run, Outputs: []artifact.ID{spans.Descriptor.ID}}
	}
	testcheck.Must(store.Commit(t.Context(), batch))(t)
	workspace.capabilities = append(workspace.capabilities,
		WorkflowCapability{
			Task: recipe.TaskTranscription, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "hears-stop-transcribing-recipe"),
			Outputs: []recipe.Output{{Name: "transcript", Data: recipe.DataTranscription}},
			Stages:  []recipe.Stage{{Node: recipe.Node{ID: "transcribe", Module: "test.transcribe"}}},
		},
		WorkflowCapability{
			Task: recipe.TaskActivityDetection, Recipe: hearing, Name: "fixture-hearer", Outputs: []recipe.Output{{Name: "segments", Data: recipe.DataActivitySegments}},
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "detect", Module: "test.hear"}}},
			// The control as the catalog declares it: a stored recording, of the sound the detector reads.
			Controls: []workflowControl{{Name: "recording", Type: workflowControlArtifact, Required: true, Label: "recording", Media: "audio", Audio: &speechrecognition.InputRequirements{
				Format: recipecontract.AudioFormat{SampleRate: rate, Channels: 1, Encoding: "pcm-f32le"}, MaximumEncodedBytes: speechactivity.PageMemoryBytes, MaximumSamples: speechactivity.PageSamples,
			}}},
		})
	var asking sync.Mutex
	var asked []json.RawMessage
	workspace.answer = func(capability WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		if capability.Task != recipe.TaskActivityDetection {
			return operation.Completion{}, false
		}
		asking.Lock()
		defer asking.Unlock()
		asked = append(asked, bytes.Clone(input))
		return answers[min(len(asked), len(answers))-1], true
	}
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"It is sunny where you are."}}), func(config *Config) { config.Workflows = workspace })
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('#panel-chat .composer textarea') && overgo.api.inFlight() === 0`)
	check(`(() => {
  window.micTaken = 0; window.micRates = [];
  const Context = window.AudioContext;
  window.AudioContext = function (options) { micRates.push(options ? options.sampleRate : 0); return new Context(options); };
  navigator.mediaDevices.getUserMedia = async () => {
    window.micTaken++;
    const context = new Context(); await context.resume();
    const oscillator = context.createOscillator(), gain = context.createGain(), destination = context.createMediaStreamDestination();
    gain.gain.value = .25; oscillator.connect(gain).connect(destination); oscillator.start();
    const track = destination.stream.getAudioTracks()[0], stop = track.stop.bind(track);
    track.stop = () => { stop(); context.close().catch(() => {}); };
    return destination.stream;
  };
  window.hearingPosts = []; window.speechPosts = []; window.heard = 'what is the weather';
  const real = window.fetch;
  window.fetch = async function (url, options) {
    if (String(url).includes('/v1/audio/transcriptions')) return new Response(JSON.stringify({ text: window.heard }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    if (String(url).includes('/generation/run')) { const body = JSON.parse(options.body); (body.task === 'activity-detection' ? hearingPosts : speechPosts).push(body); }
    return real.call(this, url, options);
  };
  window.box = () => document.querySelector('#panel-chat .composer');
  window.micButton = () => box().querySelector('.dictate-button');
  window.listening = () => micButton().getAttribute('aria-pressed') === 'true';
  window.turnsButton = () => [...box().querySelectorAll('button[data-action-kind="chip"]')].find((button) => button.textContent === 'Voice turns');
  window.draft = () => box().querySelector('textarea');
  window.sent = () => [...document.querySelectorAll('#panel-chat .chat-log .msg.user')].map((message) => message.querySelector('.body').textContent.trim());
  // toldStop is whether the note beside the microphone ever said the turn is sent when the speaker stops.
  window.toldStop = false;
  new MutationObserver(() => { if (/sent when you stop speaking/.test(box().textContent)) window.toldStop = true; }).observe(box(), { subtree: true, childList: true, characterData: true });
  return true;
})()`)
	settle(`!!micButton() && !micButton().hidden && !!turnsButton() && !turnsButton().hidden`)
	rest := `!listening() && !micButton().disabled && overgo.api.inFlight() === 0`

	// One press begins the turn. The speaker stops, and the turn is sent with no second press: after the third second
	// asked, the first to leave a second of silence behind the last speech heard.
	pressOn(t, ctx, browser, `turnsButton()`)
	check(`turnsButton().getAttribute('aria-pressed') === 'true'`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`sent().length === 1`)
	check(`(() => {
  if (sent()[0] !== 'what is the weather' || !toldStop) throw new Error('sent ' + JSON.stringify(sent()) + ', told ' + toldStop);
  if (hearingPosts.length !== 3 || new Set(hearingPosts.map((post) => post.input.recording)).size !== 3 || hearingPosts.some((post) => post.recipe !== ` + "`" + hearing.String() + "`" + ` || !/^file:/.test(post.input.recording)))
    throw new Error('the model that hears was asked ' + JSON.stringify(hearingPosts));
  if (micRates[0] !== ` + "16000" + `) throw new Error('the microphone was recorded at ' + JSON.stringify(micRates));
  return true;
})()`)

	// The reply is read and the microphone taken again. The seconds of this turn hold no speech. Silence before any
	// speech sends nothing, however long: after ten such seconds the microphone is given back, and the turns rest.
	settle(`speechPosts.length === 1 && micTaken === 2 && (listening() || hearingPosts.length > 3)`)
	settle(rest + ` && hearingPosts.length > 3`)
	check(`(() => {
  if (hearingPosts.length !== 13 || sent().length !== 1 || micTaken !== 2 || !/Nothing was heard/.test(box().textContent))
    throw new Error('after a turn of silence the model was asked ' + hearingPosts.length + ' times, ' + sent().length + ' sent, the box says ' + JSON.stringify(box().textContent));
  return true;
})()`)

	// With voice turns off a dictation asks the model nothing: the press ends it, and its words stand in the draft.
	var before int
	testcheck.NoError(t, browser.Evaluate(ctx, `hearingPosts.length`, &before))
	pressOn(t, ctx, browser, `turnsButton()`)
	check(`turnsButton().getAttribute('aria-pressed') === 'false'`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`/Listening · [2-9]/.test(box().textContent) || !listening()`)
	check(`listening()`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(rest + ` && draft().value.includes('what is the weather')`)
	var after int
	testcheck.NoError(t, browser.Evaluate(ctx, `hearingPosts.length`, &after))
	if after != before {
		t.Fatalf("a dictation with voice turns off asked the model that hears speech %d times", after-before)
	}
	check(`sent().length === 1 && window.overgo.errors.length === 0`)
	asking.Lock()
	defer asking.Unlock()
	if len(asked) != after || len(asked) != 13 {
		t.Fatalf("the model that hears speech ran %d times and the page asked %d, want 13 of each", len(asked), after)
	}
	webuilane.Leg(t, "hears-stop", "with voice turns on and a model that hears speech listed, one press began a turn recorded at the model's rate, each recorded second was asked of the model, and the turn was sent with no second press after the third, the first to leave a second of silence behind the last speech; a turn of ten silent seconds gave the microphone back with nothing sent, and with voice turns off the model was asked nothing")
}
