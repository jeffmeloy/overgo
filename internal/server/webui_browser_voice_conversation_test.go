package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserAVoiceConversationTakesTurns holds a conversation by voice that goes on by itself
// (page-voice/converse). With voice turns on, a spoken message is sent when the speaker stops and its reply is read
// aloud; the reply heard to its end, the microphone is taken again with no press, and the press that ends the next
// thing said sends it. The turns end where the person takes over: a key pressed in the message box gives back the
// microphone the turns opened, with nothing sent; a press of a reply's speaker button while it is read stops the
// reading, and so does a key pressed in the message box, and the microphone is not taken after either. The speaker's stop is the person's press here: the fixture lists no model that hears speech, and
// the turn such a model ends with no press is held beside this one (page-voice/hears-stop). The sound is a synthetic source and the transcription's answer is given here; a reading is held open
// here where the test stops it.
func TestWebUIBrowserAVoiceConversationTakesTurns(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the voice-turns leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	workspace.capabilities[1].Controls = []workflowControl{{Name: "text", Type: workflowControlText, Required: true}}
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskTranscription, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "voice-conversation-hearing-recipe"),
		Outputs: []recipe.Output{{Name: "transcript", Data: recipe.DataTranscription}},
		Stages:  []recipe.Stage{{Node: recipe.Node{ID: "transcribe", Module: "test.transcribe"}}},
	})
	handler := newTestHandlerForRepository(t, media.config.Repository, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"It is sunny where you are."}}), func(config *Config) { config.Workflows = workspace })
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('#panel-chat .composer textarea') && overgo.api.inFlight() === 0`)
	check(`(() => {
  window.micTaken = 0;
  navigator.mediaDevices.getUserMedia = async () => {
    window.micTaken++;
    const context = new AudioContext(); await context.resume();
    const oscillator = context.createOscillator(), gain = context.createGain(), destination = context.createMediaStreamDestination();
    gain.gain.value = .25; oscillator.connect(gain).connect(destination); oscillator.start();
    const track = destination.stream.getAudioTracks()[0], stop = track.stop.bind(track);
    track.stop = () => { stop(); context.close().catch(() => {}); };
    return destination.stream;
  };
  // A reading is the server's own, heard at once, unless holdSpeech keeps it open until the page stops it.
  window.speechPosts = []; window.heard = 'what is the weather'; window.holdSpeech = false;
  const real = window.fetch;
  window.fetch = async function (url, options) {
    if (String(url).includes('/v1/audio/transcriptions')) return new Response(JSON.stringify({ text: window.heard }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    if (!String(url).includes('/generation/run')) return real.call(this, url, options);
    speechPosts.push(JSON.parse(options.body));
    if (!holdSpeech) return real.call(this, url, options);
    const held = new ReadableStream({ start(controller) { options.signal.addEventListener('abort', () => controller.error(new DOMException('The reading was stopped.', 'AbortError'))); } });
    return new Response(held, { status: 200, headers: { 'Content-Type': 'text/event-stream', 'X-Overgo-Operation': 'operation:held-reading' } });
  };
  window.box = () => document.querySelector('#panel-chat .composer');
  window.micButton = () => box().querySelector('.dictate-button');
  window.listening = () => micButton().getAttribute('aria-pressed') === 'true';
  window.turnsButton = () => [...box().querySelectorAll('button[data-action-kind="chip"]')].find((button) => button.textContent === 'Voice turns');
  window.draft = () => box().querySelector('textarea');
  window.sent = () => [...document.querySelectorAll('#panel-chat .chat-log .msg.user')].map((message) => message.querySelector('.body').textContent.trim());
  window.readers = () => [...document.querySelectorAll('#panel-chat .chat-log .msg.assistant .read-aloud')];
  window.beingRead = () => readers().filter((button) => button.getAttribute('aria-pressed') === 'true');
  return true;
})()`)
	settle(`!!micButton() && !micButton().hidden && !!turnsButton() && !turnsButton().hidden`)
	heardSome := `/Listening · [1-9]/.test(box().querySelector('.chat-controls').textContent)`
	rest := `!listening() && !micButton().disabled && beingRead().length === 0 && overgo.api.inFlight() === 0`

	// The first turn is begun and ended by a press; its reply heard to its end, the microphone is taken again.
	pressOn(t, ctx, browser, `turnsButton()`)
	check(`turnsButton().getAttribute('aria-pressed') === 'true'`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(heardSome + ` || !listening()`)
	check(`listening() && micTaken === 1`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`sent().length === 1 && speechPosts.length === 1 && micTaken === 2 && listening()`)
	check(`sent()[0] === 'what is the weather' && speechPosts[0].task === 'speech' && speechPosts[0].input.text === 'It is sunny where you are.' && beingRead().length === 0`)

	// The press that ends the next thing said sends it, and the turns go on.
	check(`(() => { window.heard = 'and tomorrow'; return true; })()`)
	settle(heardSome + ` || !listening()`)
	check(`listening()`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`sent().length === 2 && speechPosts.length === 2 && micTaken === 3 && listening()`)
	check(`sent()[1] === 'and tomorrow'`)

	// A key pressed in the message box gives back the microphone the turns opened, and nothing is sent.
	check(`(() => { draft().focus(); return document.activeElement === draft(); })()`)
	pressKey(t, ctx, browser, "a", 65)
	settle(rest)
	check(`sent().length === 2 && speechPosts.length === 2 && micTaken === 3 && turnsButton().getAttribute('aria-pressed') === 'true'`)

	// A reply's speaker button pressed while it is read stops the reading, and the microphone is not taken after it.
	check(`(() => { window.holdSpeech = true; window.heard = 'tell me more'; return true; })()`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(heardSome + ` || !listening()`)
	check(`listening() && micTaken === 4`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`sent().length === 3 && speechPosts.length === 3 && beingRead().length === 1`)
	pressOn(t, ctx, browser, `beingRead()[0]`)
	settle(rest)
	check(`micTaken === 4 && sent().length === 3`)

	// A key typed in the message box while a reply is read stops the reading too, and the microphone is not taken.
	check(`(() => { window.heard = 'and then'; return true; })()`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(heardSome + ` || !listening()`)
	check(`listening() && micTaken === 5`)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`sent().length === 4 && speechPosts.length === 4 && beingRead().length === 1`)
	check(`(() => { draft().focus(); return document.activeElement === draft(); })()`)
	pressKey(t, ctx, browser, "b", 66)
	settle(rest)
	check(`micTaken === 5 && sent().length === 4 && window.overgo.errors.length === 0`)
	webuilane.Leg(t, "voice-turns", "with voice turns on, each reply heard to its end took the microphone again and the press that ended what was said sent it; a typed key gave the microphone back, and a reading stopped by its button or by a typed key did not take it")
}
