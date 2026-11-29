package server

import (
	"encoding/json"
	"maps"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserAReplyIsKeptAsAnExample drives the chat in a real browser (page-teach/keep-turn): a reply carries
// Add to dataset, which opens a form under the reply with the reply's words to correct and the datasets the server
// keeps examples in to pick among, or a new one to name. A corrected reply kept under a new name is a dataset of
// one example, the conversation the server stored with the corrected words; asked for again the form closes, and
// opened once more it offers the dataset just made, where the reply as it stands joins as a second example. The page
// sends the response and no messages: the files are read here from the server's datasets directory.
func TestWebUIBrowserAReplyIsKeptAsAnExample(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the kept-example leg uses Chromium through cmd/webui-lane")
	store := overgodbtest.Open(t, t.TempDir())
	datasets := filepath.Join(t.TempDir(), "datasets")
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Paris, I think."}}), func(config *Config) {
		config.LibraryIntake.DatasetRoot = datasets
	})
	server := httptest.NewServer(handler)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!document.querySelector('.composer textarea')`)
	check(`(() => {
  window.keepButton = () => [...document.querySelectorAll('.chat-log .msg.assistant button')].find(button => button.textContent === 'Add to dataset');
  window.keepForm = () => document.querySelector('.chat-log .msg.assistant [role=group][aria-label="Add to dataset"]');
  window.keepControl = (label) => keepForm() && keepForm().querySelector('[aria-label="' + label + '"]');
  window.keepRun = () => keepForm() && [...keepForm().querySelectorAll('button')].find(button => button.textContent === 'Keep example');
  window.keepSaid = () => (keepControl('kept example') || { textContent: '' }).textContent;
  window.keepPost = overgo.api.post; window.keepRequests = [];
  overgo.api.post = async function (path, body, options) { if (path === '/datasets/keep') keepRequests.push(body); return keepPost.call(this, path, body, options); };
  const input = document.querySelector('.composer textarea');
  input.value = 'What is the capital of France?'; input.dispatchEvent(new Event('input', { bubbles: true }));
  document.querySelector('.send-button').click();
  return true;
})()`)

	// The reply carries the action; the form shows the reply's words and, with no dataset held, a new one to name.
	settle(`[...document.querySelectorAll('.chat-log .msg.assistant .body')].some(body => body.textContent.includes('Paris, I think.')) && !!keepButton()`)
	check(`(() => { keepButton().click(); return true; })()`)
	settle(`!!keepRun() && laneShown(keepControl('New dataset name')) && keepControl('Reply to keep').value === 'Paris, I think.' &&
  JSON.stringify([...keepControl('Dataset to add to').options].map(option => [option.value, option.textContent])) === JSON.stringify([['', 'A new dataset']])`)
	check(`(() => {
  for (const [label, value] of [['New dataset name', 'capitals'], ['Reply to keep', 'Paris.']]) {
    const control = keepControl(label);
    control.value = value; control.dispatchEvent(new Event('input', { bubbles: true }));
  }
  return true;
})()`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "kept-example")
		if err != nil || len(findings) != 0 {
			t.Fatalf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	check(`(() => { keepRun().click(); return true; })()`)
	settle(`keepSaid().includes('Kept in capitals, which holds 1 example.')`)
	examples := func() map[string][]dataset.ChatMessage {
		t.Helper()
		held := map[string][]dataset.ChatMessage{}
		for _, name := range directoryNames(t, filepath.Join(datasets, "capitals")) {
			var conversation dataset.Conversation
			testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(datasets, "capitals", name)))(t), &conversation))
			held[name] = conversation.Messages
		}
		return held
	}
	corrected := []dataset.ChatMessage{{Role: "user", Content: "What is the capital of France?"}, {Role: "assistant", Content: "Paris."}}
	first := examples()
	if len(first) != 1 {
		t.Fatalf("the dataset holds %d files after one kept reply: %v", len(first), first)
	}
	for name, messages := range first {
		if !strings.HasPrefix(name, "kept-resp_") || !slices.Equal(messages, corrected) {
			t.Fatalf("the kept example %s holds %+v, want a file named for its response holding %+v", name, messages, corrected)
		}
	}

	// Asked for again the form closes; opened once more it offers the dataset just made, and the reply as it stands joins it.
	check(`(() => { keepButton().click(); return true; })()`)
	settle(`!keepForm()`)
	check(`(() => { keepButton().click(); return true; })()`)
	settle(`!!keepRun() && !laneShown(keepControl('New dataset name')) && keepControl('Dataset to add to').value === 'capitals' &&
  JSON.stringify([...keepControl('Dataset to add to').options].map(option => [option.value, option.textContent])) === JSON.stringify([['capitals', 'capitals · 1 example'], ['', 'A new dataset']])`)
	check(`(() => { keepRun().click(); return true; })()`)
	settle(`keepSaid().includes('Kept in capitals, which holds 2 examples.')`)
	asItStands := []dataset.ChatMessage{{Role: "user", Content: "What is the capital of France?"}, {Role: "assistant", Content: "Paris, I think."}}
	second := examples()
	holds := func(want []dataset.ChatMessage) bool {
		return slices.ContainsFunc(slices.Collect(maps.Values(second)), func(messages []dataset.ChatMessage) bool { return slices.Equal(messages, want) })
	}
	if len(second) != 2 || !holds(asItStands) || !holds(corrected) {
		t.Fatalf("the dataset holds %v after the reply joined it as it stands, want the corrected example and that one", second)
	}

	// The page named the response and sent no messages; the correction went only where the words were changed.
	check(`(() => {
  const [first, second] = keepRequests;
  return keepRequests.length === 2 && first.name === 'capitals' && first.reply === 'Paris.' && /^resp_/.test(first.response) && !('messages' in first) &&
    second.name === 'capitals' && second.response === first.response && !('reply' in second) && overgo.errors.length === 0;
})()`)
	webuilane.Leg(t, "kept-example", "a reply's Add to dataset kept the reply corrected as a new dataset of one example and then as it stands in the same dataset, the page naming the response and sending no messages")
}
