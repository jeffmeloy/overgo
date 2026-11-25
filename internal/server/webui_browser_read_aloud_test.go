package server

import (
	"net/http/httptest"
	"testing"

	"overgo/internal/webuilane"
)

// TestWebUIBrowserAReplyIsReadAloud holds reading a reply aloud (page-voice/read-aloud). On a page whose store holds a
// speech model, a reply carries a speaker button, a drawn icon made by the action part; a press runs the speech model
// on the reply's own words, through the route and the player the speech mode uses, and the button stands unpressed
// again once the reading ends. A block of code in a reply is named and not read out. Speech had been a mode of the
// message box alone: words typed there were spoken, and a reply could not be heard.
func TestWebUIBrowserAReplyIsReadAloud(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the read-aloud leg uses Chromium through cmd/webui-lane")
	media, workspace, _, _ := nativeMediaProtocolFixture(t)
	// The speech capability reads its text from a control named text, as a synthesizer declares it.
	workspace.capabilities[1].Controls = []workflowControl{{Name: "text", Type: workflowControlText, Required: true}}
	// The page's conversation is answered by the fixture generator, over the store the speech model stands in.
	reply := "Gradient descent steps downhill.\n\n```go\nx -= rate * gradient\n```\n\nThat is all."
	handler := newTestHandlerForRepository(t, media.config.Repository, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{reply}}), func(config *Config) { config.Workflows = workspace })
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('#panel-chat .composer textarea') && overgo.api.inFlight() === 0`)
	check(`(() => {
  window.speechPosts = [];
  const real = window.fetch;
  window.fetch = function (url, options) {
    if (String(url).includes('/generation/run')) speechPosts.push(JSON.parse(options.body));
    return real.call(this, url, options);
  };
  window.readButton = () => document.querySelector('#panel-chat .chat-log .msg.assistant .read-aloud');
  const input = document.querySelector('#panel-chat .composer textarea');
  input.value = 'What is gradient descent?'; input.dispatchEvent(new Event('input', { bubbles: true }));
  document.querySelector('#panel-chat .send-button').click();
  return true;
})()`)
	settle(`!!readButton() && !readButton().hidden`)
	check(`(() => {
  const button = readButton();
  if (button.dataset.actionKind !== 'plain' || !button.querySelector('svg') || button.getAttribute('aria-label') !== 'Read aloud' || button.getAttribute('aria-pressed') !== 'false') throw new Error('the speaker button stands as ' + button.outerHTML);
  button.focus();
  return document.activeElement === button;
})()`)
	// Pressed with a key, as a person presses it: a browser plays sound only on a person's act.
	pressKey(t, ctx, browser, "Enter", 13)
	settle(`speechPosts.length === 1 && readButton().getAttribute('aria-pressed') === 'false' && readButton().getAttribute('aria-label') === 'Read aloud'`)
	check(`(() => {
  const post = speechPosts[0], spoken = post.input.text;
  if (post.task !== 'speech' || !post.recipe) throw new Error('the reading ran ' + JSON.stringify(post));
  if (!spoken.startsWith('Gradient descent steps downhill.') || !spoken.endsWith('That is all.') || spoken.includes('rate * gradient') || !spoken.includes('a block of code')) throw new Error('the words read were ' + JSON.stringify(spoken));
  return window.overgo.errors.length === 0;
})()`)
	webuilane.Leg(t, "read-aloud", "a reply's speaker button runs the speech model on the reply's words, its block of code named and not read, and stands unpressed once the reading ends")
}
