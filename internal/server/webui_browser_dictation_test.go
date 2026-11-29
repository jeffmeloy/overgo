package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserDictationFillsTheDraft holds dictation in the message box (page-voice/dictate, the owner's ask of
// 2026-11-25: voice input by a microphone button, there when a registered speech-recognition model is available).
// On a page whose store holds one, the box shows a microphone button, a drawn icon made by the action part. A press
// takes the microphone and says it is listening; the next press gives the microphone back, sends what was recorded,
// a WAV file, to the transcription route under the chosen model, and puts the words into the draft where the cursor
// stood, a space before them, with nothing sent and nothing attached. An answer with no words says so and leaves the
// draft as it was. The sound is a synthetic source and the route's answer is given here: the recorder, the request
// and the draft are the page's own. The button is pressed with a key, as a person presses it: a browser starts sound
// only on a person's act. The fixture's model transcribes no stream, and the server says so to the first chunk the
// page sends it while listening (page-voice/live), so every dictation here is transcribed whole when it ends.
func TestWebUIBrowserDictationFillsTheDraft(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the dictation leg uses Chromium through cmd/webui-lane")
	fixture := newTranscriptionHTTPFixture(t, nil)
	handler := testcheck.Must(New(Config{Repository: fixture.store, RuntimePolicy: testRuntimePolicy(), Workflows: fixture.workspace}, &fakeGenerator{}))(t)
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('#panel-chat .composer textarea')`)
	check(`(() => {
  window.micStopped = 0;
  navigator.mediaDevices.getUserMedia = async () => {
    const context = new AudioContext(); await context.resume();
    const oscillator = context.createOscillator(), gain = context.createGain(), destination = context.createMediaStreamDestination();
    gain.gain.value = .25; oscillator.connect(gain).connect(destination); oscillator.start();
    const track = destination.stream.getAudioTracks()[0], stop = track.stop.bind(track);
    track.stop = () => { window.micStopped++; stop(); context.close().catch(() => {}); };
    return destination.stream;
  };
  window.dictationPosts = [];
  const real = window.fetch;
  window.fetch = async function (url, options) {
    if (!String(url).endsWith('/v1/audio/transcriptions')) return real.call(this, url, options);
    const file = options.body.get('file');
    dictationPosts.push({ model: options.body.get('model'), bytes: file.size, type: file.type });
    return new Response(JSON.stringify({ text: window.dictationAnswer }), { status: 200, headers: { 'Content-Type': 'application/json' } });
  };
  window.dictateButton = () => document.querySelector('#panel-chat .composer .dictate-button');
  window.draft = () => document.querySelector('#panel-chat .composer textarea');
  window.said = () => document.querySelector('#panel-chat .composer .chat-controls').textContent;
  return true;
})()`)
	settle(`!!dictateButton() && !dictateButton().hidden && dictateButton().dataset.actionKind === 'secondary' && !!dictateButton().querySelector('svg') && dictateButton().getAttribute('aria-label') === 'Dictate'`)
	press := func() {
		t.Helper()
		check(`(() => { dictateButton().focus(); return document.activeElement === dictateButton(); })()`)
		pressKey(t, ctx, browser, "Enter", 13)
	}
	// listening waits until the microphone is taken, and says why where the page refused it.
	listening := func() {
		t.Helper()
		settle(`/Listening · [1-9]/.test(said()) || dictateButton().getAttribute('aria-pressed') === 'false'`)
		check(`(() => {
  if (dictateButton().getAttribute('aria-pressed') !== 'true' || dictateButton().getAttribute('aria-label') !== 'Stop dictating') throw new Error('the microphone was not taken: ' + said());
  return true;
})()`)
	}

	// A press listens; the next puts the words where the cursor stood.
	check(`(() => { draft().value = 'Summarise this:'; draft().setSelectionRange(15, 15); window.dictationAnswer = ' the quick brown fox '; return true; })()`)
	press()
	listening()
	press()
	settle(`dictationPosts.length === 1 && draft().value === 'Summarise this: the quick brown fox' && dictateButton().getAttribute('aria-pressed') === 'false' && !dictateButton().disabled`)
	check(`(() => {
  const post = dictationPosts[0];
  if (post.bytes <= 44 || post.type !== 'audio/wav' || !post.model) throw new Error('the recording sent was ' + JSON.stringify(post));
  if (micStopped !== 1) throw new Error('the microphone was given back ' + micStopped + ' times');
  if (draft().selectionStart !== draft().value.length || document.activeElement !== draft()) throw new Error('the cursor does not stand after the words in the draft');
  if (document.querySelectorAll('#panel-chat .attachment-row').length || document.querySelectorAll('#panel-chat .chat-log .msg').length) throw new Error('dictation attached or sent something');
  return true;
})()`)

	// Words go in where the cursor is, in the middle of a draft too.
	check(`(() => { draft().value = 'Tell me about today.'; draft().setSelectionRange(13, 13); window.dictationAnswer = 'the weather'; return true; })()`)
	press()
	listening()
	press()
	settle(`dictationPosts.length === 2 && draft().value === 'Tell me about the weather today.'`)

	// An answer with no words says so, and the draft stays.
	check(`(() => { window.dictationAnswer = ''; return true; })()`)
	press()
	listening()
	press()
	settle(`dictationPosts.length === 3 && /Nothing was heard/.test(said()) && draft().value === 'Tell me about the weather today.' && micStopped === 3 && window.overgo.errors.length === 0`)
	webuilane.Leg(t, "dictation", "a press of the microphone button listens and the next puts the words into the draft at the cursor, nothing sent or attached; an answer with no words says so")
}
