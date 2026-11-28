package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserDictationShowsWordsAsSpoken holds live dictation in the message box (page-voice/live). With a
// model that transcribes a stream, the words of each chunk stand in the draft while the microphone is still taken:
// the page stores each chunk as it is recorded and asks the live route for its words, the first request naming no
// source and each later one the source and the checkpoint the one before answered with, the chunks' samples end to
// end; the press that stops sends the flush that ends the stream, and the whole recording is sent nowhere. A chunk
// the server refuses ends the stream, and the recording is then transcribed whole over the words the stream had put
// in the draft. A model that says it has no stream is transcribed whole and is sent no chunk the next time. The
// sound is a synthetic source and the two routes' answers are given here: the recorder, the chunks, the requests and
// the draft are the page's own, and the server's side of the live route is held by
// TestLiveTranscriptionTakesAChunkARequest.
func TestWebUIBrowserDictationShowsWordsAsSpoken(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the live-dictation leg uses Chromium through cmd/webui-lane")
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
  // The live route answers each chunk with the words it added, by the chunk's place, and the flush with the last.
  window.livePosts = []; window.wholePosts = 0; window.liveWords = [' It', ' is sun', 'ny']; window.liveFailsAt = -1; window.liveRefuses = false;
  const answered = (status, body) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
  const real = window.fetch;
  window.fetch = async function (url, options) {
    const path = String(url);
    if (path.endsWith('/v1/audio/transcriptions')) { wholePosts++; return answered(200, { text: 'the whole recording' }); }
    if (!path.endsWith('/v1/audio/transcriptions/live')) return real.call(this, url, options);
    const asked = JSON.parse(options.body);
    livePosts.push(asked);
    if (liveRefuses) return answered(501, { error: { message: 'live transcription: the model\'s stream is unavailable' } });
    if (asked.chunk.sequence === liveFailsAt) return answered(400, { error: { message: 'audio stream: chunk refused' } });
    return answered(200, { text: asked.chunk.final ? ' today.' : liveWords[asked.chunk.sequence] || '', final: !!asked.chunk.final,
      source: asked.source || { audio: asked.chunk.audio, profile: 'profile:fixture' }, checkpoint: 'checkpoint:' + asked.chunk.sequence });
  };
  window.dictateButton = () => document.querySelector('#panel-chat .composer .dictate-button');
  window.draft = () => document.querySelector('#panel-chat .composer textarea');
  window.said = () => document.querySelector('#panel-chat .composer .chat-controls').textContent;
  window.taken = () => dictateButton().getAttribute('aria-pressed') === 'true';
  return true;
})()`)
	settle(`!!dictateButton() && !dictateButton().hidden`)
	press := func() {
		t.Helper()
		check(`(() => { dictateButton().focus(); return document.activeElement === dictateButton(); })()`)
		pressKey(t, ctx, browser, "Enter", 13)
	}
	stopped := `!taken() && !dictateButton().disabled`

	// The words of each chunk stand in the draft while the microphone is still taken.
	check(`(() => { draft().value = 'Note:'; draft().setSelectionRange(5, 5); return true; })()`)
	press()
	settle(`draft().value === 'Note: It' || !taken()`)
	check(`(() => { if (!taken()) throw new Error('the microphone was not taken: ' + said()); return draft().value === 'Note: It'; })()`)
	settle(`draft().value === 'Note: It is sunny' || !taken()`)
	check(`taken() && draft().value === 'Note: It is sunny' && wholePosts === 0`)
	press()
	settle(`draft().value === 'Note: It is sunny today.' && ` + stopped)
	check(`(() => {
  const sound = livePosts.filter((asked) => !asked.chunk.final), flush = livePosts[livePosts.length - 1];
  if (sound.length < 3 || sound.length !== livePosts.length - 1 || !flush.chunk.final || flush.chunk.audio) throw new Error('the chunks sent were ' + JSON.stringify(livePosts.map((asked) => asked.chunk)));
  if ('source' in livePosts[0] || 'resume' in livePosts[0]) throw new Error('the first chunk named a stream: ' + JSON.stringify(livePosts[0]));
  let end = 0;
  for (const [place, asked] of livePosts.entries()) {
    const chunk = asked.chunk, whole = !chunk.final;
    if (chunk.sequence !== place || chunk.span.start !== (whole ? end : flush.chunk.span.end) || (whole && (chunk.span.end <= chunk.span.start || !chunk.audio)) || !asked.model) throw new Error('chunk ' + place + ' was ' + JSON.stringify(asked));
    if (place && (asked.source.audio !== livePosts[0].chunk.audio || asked.resume !== 'checkpoint:' + (place - 1))) throw new Error('chunk ' + place + ' resumed from ' + JSON.stringify([asked.source, asked.resume]));
    end = chunk.span.end;
  }
  if (new Set(sound.map((asked) => asked.chunk.audio)).size !== sound.length) throw new Error('two chunks named one stored sound');
  if (wholePosts !== 0 || micStopped !== 1) throw new Error('the whole recording was sent ' + wholePosts + ' times and the microphone given back ' + micStopped + ' times');
  if (draft().selectionStart !== draft().value.length || document.activeElement !== draft()) throw new Error('the cursor does not stand after the words in the draft');
  if (document.querySelectorAll('#panel-chat .attachment-row').length || document.querySelectorAll('#panel-chat .chat-log .msg').length) throw new Error('dictation attached or sent something');
  return true;
})()`)

	// A chunk the server refuses ends the stream: the whole recording is transcribed, over the words the stream gave.
	check(`(() => { draft().value = 'Heard:'; draft().setSelectionRange(6, 6); livePosts.length = 0; liveFailsAt = 1; return true; })()`)
	press()
	settle(`(draft().value === 'Heard: It' && livePosts.length >= 2) || !taken()`)
	check(`taken() && draft().value === 'Heard: It'`)
	press()
	settle(`draft().value === 'Heard: the whole recording' && ` + stopped)
	check(`wholePosts === 1 && livePosts.length === 2 && micStopped === 2`)

	// A model that says it has no stream is transcribed whole, and is sent no chunk the next time.
	check(`(() => { draft().value = ''; livePosts.length = 0; liveFailsAt = -1; liveRefuses = true; return true; })()`)
	press()
	settle(`livePosts.length === 1 || !taken()`)
	check(`taken() && draft().value === ''`)
	press()
	settle(`draft().value === 'the whole recording' && ` + stopped)
	check(`(() => { draft().value = ''; return wholePosts === 2 && livePosts.length === 1; })()`)
	press()
	settle(`/Listening · [1-9]/.test(said()) || !taken()`)
	check(`taken()`)
	press()
	settle(`draft().value === 'the whole recording' && ` + stopped)
	check(`wholePosts === 3 && livePosts.length === 1 && micStopped === 4 && window.overgo.errors.length === 0`)
	webuilane.Leg(t, "live-dictation", "with a model that transcribes a stream each chunk's words stood in the draft while the microphone was taken, the chunks resumed one from another and ended with a flush, and the whole recording was sent only when a chunk was refused or the model had no stream")
}
