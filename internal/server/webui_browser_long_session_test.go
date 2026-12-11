package server

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestWebUIBrowserLongSessionStaysBounded holds what a long session costs the browser: a conversation of many messages
// renders each once, and a tool's streamed output costs in proportion to what arrives, keeping a bounded tail on the
// page: 4 MiB of it took 32.9 seconds before each piece became its own text node. The cost is counted, not timed: the
// page writes each character of 16 MiB of output into its text once, where rewriting the whole text for each piece
// writes the first piece's thousands of times. A 5 s bound on the stream's wall had held it serial, which the web UI
// lane's parallel tests beside it broke (SQA-714: 6.5 s), and no machine's load moves a count (SQA-760).
func TestWebUIBrowserLongSessionStaysBounded(t *testing.T) {
	t.Parallel()
	const (
		assistants = 500
		keptOutput = 1<<20 + 4096
	)
	requireWebUILane(t, "the long session leg uses Chromium through cmd/webui-lane")
	store := overgodbtest.Open(t, t.TempDir())
	server := httptest.NewServer(newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{})))
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	defer browser.Close()
	settle(`!!window.overgo && !!window.overgo.thread`)
	check(`(() => {
  (async () => {
    const heap = () => performance.memory ? performance.memory.usedJSHeapSize : 0;
    const host = document.createElement('div');
    host.style.height = '400px';
    document.body.append(host);
    const thread = overgo.thread(host);
    const realMD = overgo.md;
    let rendered = 0;
    overgo.md = (text) => { rendered++; return realMD(text); };
    const heapBefore = heap();
    const started = performance.now();
    const paragraph = 'a word of an answer '.repeat(30);
    for (let index = 0; index < 1000; index++) {
      if (index % 50 === 0) await new Promise((resume) => setTimeout(resume));
      thread.add(index % 2 ? 'assistant' : 'user', index + ' ' + paragraph, { response: 'response-' + index });
    }
    const conversation = performance.now() - started;
    const nodes = host.querySelectorAll('*').length;
    const card = thread.toolCard({ name: 'tool', arguments: {} });
    const chunk = 'x'.repeat(4096);
    // Every character the page writes into the output's text: a node it adds there, or a node's text it changes, whole.
    let written = 0;
    const count = (records) => {
      for (const record of records) {
        if (record.type === 'characterData' && record.target.parentNode?.matches('.tool-output')) written += record.target.length;
        if (record.target.matches?.('.tool-output')) for (const node of record.addedNodes) written += node.textContent.length;
      }
    };
    const writes = new MutationObserver(count);
    writes.observe(host, { childList: true, subtree: true, characterData: true });
    const streaming = performance.now();
    let streamed = 0;
    for (let index = 0; index < 4096; index++) {
      if (index % 64 === 0) await new Promise((resume) => setTimeout(resume));
      card.output(chunk);
      streamed += chunk.length;
    }
    const output = performance.now() - streaming;
    count(writes.takeRecords());
    writes.disconnect();
    const shown = host.querySelector('.tool-output').textContent.length;
    overgo.md = realMD;
    window.measured = { conversation, nodes, rendered, output, streamed, written, shown, heapBefore, heapAfter: heap() };
  })().catch((err) => { window.measured = { failed: String(err) }; });
  return true;
})()`)
	settle(`!!window.measured`)
	var text string
	testcheck.NoError(t, browser.Evaluate(context.WithoutCancel(ctx), `JSON.stringify(window.measured)`, &text))
	var measured struct {
		Conversation, Output                      float64
		Nodes, Rendered, Shown, Streamed, Written int
		HeapBefore, HeapAfter                     int
		Failed                                    string
	}
	testcheck.NoError(t, json.Unmarshal([]byte(text), &measured))
	t.Logf("%s", text)
	if measured.Failed != "" {
		t.Fatal(measured.Failed)
	}
	if measured.Rendered != assistants {
		t.Fatalf("%d assistant messages rendered %d times", assistants, measured.Rendered)
	}
	if measured.Shown > keptOutput || measured.Streamed == 0 || measured.Written != measured.Streamed {
		t.Fatalf("%d characters of tool output kept %d, and the page wrote %d characters into its text for them; want each written once and at most %d kept", measured.Streamed, measured.Shown, measured.Written, keptOutput)
	}
}
