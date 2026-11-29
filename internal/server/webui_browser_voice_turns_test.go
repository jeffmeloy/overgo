package server

import (
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserVoiceTurnsSendAndReadAloud holds a conversation taken by voice, a press a turn (page-voice/turns). On a page
// whose store holds a model that hears and one that speaks, the message box offers Voice turns beside the microphone.
// With it off, dictation fills the draft and sends nothing, as it did. With it on, a press of the microphone listens,
// the next press sends what was said as the person's message, and the reply that comes is read aloud as it stands
// finished, once, with no press of its speaker button; a second spoken turn does the same, its microphone taken by
// the page once the first reply is heard (page-voice/converse). Where no model speaks,
// Voice turns is not offered. The sound is a synthetic source and the transcription's answer is given here; the
// recorder, the message sent and the reading asked for are the page's own.
func TestWebUIBrowserVoiceTurnsSendAndReadAloud(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the voice-turns leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	workspace.capabilities[1].Controls = []workflowControl{{Name: "text", Type: workflowControlText, Required: true}}
	// A model that hears stands beside the one that speaks; its answer is given in the page below.
	workspace.capabilities = append(workspace.capabilities, WorkflowCapability{
		Task: recipe.TaskTranscription, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "voice-turns-hearing-recipe"),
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
  navigator.mediaDevices.getUserMedia = async () => {
    const context = new AudioContext(); await context.resume();
    const oscillator = context.createOscillator(), gain = context.createGain(), destination = context.createMediaStreamDestination();
    gain.gain.value = .25; oscillator.connect(gain).connect(destination); oscillator.start();
    const track = destination.stream.getAudioTracks()[0], stop = track.stop.bind(track);
    track.stop = () => { stop(); context.close().catch(() => {}); };
    return destination.stream;
  };
  window.speechPosts = []; window.heard = 'what is the weather';
  const real = window.fetch;
  window.fetch = async function (url, options) {
    if (String(url).includes('/v1/audio/transcriptions')) return new Response(JSON.stringify({ text: window.heard }), { status: 200, headers: { 'Content-Type': 'application/json' } });
    if (String(url).includes('/generation/run')) speechPosts.push(JSON.parse(options.body));
    return real.call(this, url, options);
  };
  window.box = () => document.querySelector('#panel-chat .composer');
  window.micButton = () => box().querySelector('.dictate-button');
  window.turnsButton = () => [...box().querySelectorAll('button[data-action-kind="chip"]')].find((button) => button.textContent === 'Voice turns');
  window.draft = () => box().querySelector('textarea');
  window.sent = () => [...document.querySelectorAll('#panel-chat .chat-log .msg.user')].map((message) => message.querySelector('.body').textContent.trim());
  window.replies = () => document.querySelectorAll('#panel-chat .chat-log .msg.assistant .read-aloud').length;
  return true;
})()`)
	settle(`!!micButton() && !micButton().hidden && !!turnsButton() && !turnsButton().hidden && turnsButton().getAttribute('aria-pressed') === 'false'`)
	say := func() {
		t.Helper()
		pressOn(t, ctx, browser, `micButton()`)
		settle(`/Listening · [1-9]/.test(box().querySelector('.chat-controls').textContent) || micButton().getAttribute('aria-pressed') === 'false'`)
		check(`micButton().getAttribute('aria-pressed') === 'true'`)
		pressOn(t, ctx, browser, `micButton()`)
	}

	// Off: what is said fills the draft, and nothing is sent or read.
	say()
	settle(`draft().value === 'what is the weather' && !micButton().disabled`)
	check(`sent().length === 0 && speechPosts.length === 0`)
	check(`(() => { draft().value = ''; draft().dispatchEvent(new Event('input', { bubbles: true })); return true; })()`)

	// On: what is said is sent when the speaker stops, and the reply is read aloud once it stands.
	pressOn(t, ctx, browser, `turnsButton()`)
	check(`turnsButton().getAttribute('aria-pressed') === 'true'`)
	say()
	settle(`sent().length === 1 && replies() === 1 && speechPosts.length === 1`)
	check(`(() => {
  if (sent()[0] !== 'what is the weather' || draft().value !== '') throw new Error('the message sent was ' + JSON.stringify(sent()) + ' with the draft ' + JSON.stringify(draft().value));
  const post = speechPosts[0];
  if (post.task !== 'speech' || post.input.text !== 'It is sunny where you are.') throw new Error('the reading asked for was ' + JSON.stringify(post));
  return true;
})()`)
	// The reply heard to its end, the microphone is taken again (page-voice/converse): one press ends the second thing said.
	heardAgain := `/Listening · [1-9]/.test(box().querySelector('.chat-controls').textContent) && micButton().getAttribute('aria-pressed') === 'true'`
	check(`(() => { window.heard = 'and tomorrow'; return true; })()`)
	settle(heardAgain)
	pressOn(t, ctx, browser, `micButton()`)
	settle(`sent().length === 2 && replies() === 2 && speechPosts.length === 2`)
	check(`sent()[1] === 'and tomorrow' && window.overgo.errors.length === 0`)

	// Off again: what the microphone the turns took is hearing is a draft.
	settle(heardAgain)
	pressOn(t, ctx, browser, `turnsButton()`)
	check(`(() => { window.heard = 'never mind'; return turnsButton().getAttribute('aria-pressed') === 'false'; })()`)
	// The message box as it stands while a dictation is heard, at a desk and on a phone (page-close/real-use: the
	// microphone's icon had stood as a dot, squeezed by its button's padding, and on a phone what the microphone says
	// stood broken into letters beside a chip on two lines). The icon is drawn whole and the layout holds.
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "voice-listening")
		if err != nil || len(findings) != 0 {
			t.Fatalf("%s: %v %v", viewport.Name, findings, err)
		}
		check(`(() => {
  const icon = micButton().querySelector('svg').getBoundingClientRect(), said = box().querySelector('.chat-controls > .note'), chip = turnsButton().getBoundingClientRect();
  if (icon.width < 18 || icon.height < 18) throw new Error('the microphone icon is drawn ' + icon.width + ' by ' + icon.height);
  const line = parseFloat(getComputedStyle(said).lineHeight) || 2 * parseFloat(getComputedStyle(said).fontSize);
  if (!/Listening/.test(said.textContent) || said.getBoundingClientRect().height > 1.5 * line) throw new Error('what the microphone says, ' + JSON.stringify(said.textContent) + ', stands ' + said.getBoundingClientRect().height + 'px tall');
  if (chip.height > 48) throw new Error('the Voice turns chip stands ' + chip.height + 'px tall');
  return true;
})()`)
	}
	pressOn(t, ctx, browser, `micButton()`)
	settle(`draft().value === 'never mind' && !micButton().disabled`)
	check(`sent().length === 2 && speechPosts.length === 2`)
	webuilane.Leg(t, "voice-turns-press", "with voice turns on, two spoken messages were each sent as the speaker stopped and each reply read aloud once; with it off, what was said stayed a draft")
}
