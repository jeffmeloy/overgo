package webuilane

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"sync"
	"syscall"
	"testing"

	"overgo/internal/apimanifest"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
	"overgo/internal/webuilane/chromium"
)

// heldStreamPage holds one subscription open, at the workbench's activity stream's address, and keeps each event it
// hears (heard) and the snapshots among them; connect drops the subscription and opens another, as the workbench's
// reconnect does. What it hears changes no element: a wait reads it from the page's variables alone.
const heldStreamPage = `<body><div id="panels">stream</div><script>
window.heard = [];
window.snapshots = 0;
let controller = null;
window.connect = () => {
  if (controller) controller.abort();
  controller = new AbortController();
  fetch("/runtime/activity/stream", { signal: controller.signal }).then(async (response) => {
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffered = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      buffered += decoder.decode(value, { stream: true });
      for (let at; (at = buffered.indexOf("\n\n")) >= 0; buffered = buffered.slice(at + 2)) {
        const data = buffered.slice("data: ".length, at);
        heard.push(data);
        if (data === "snapshot") snapshots++;
      }
    }
  }).catch(() => {});
};
connect();
</script></body>`

// heldStreams is a server slow to push: each subscription holds every event published to it, its first snapshot
// among them, and writes them only when its reader asks for its account, which answers the bytes written by then. A
// page that does not ask is never sent them.
type heldStreams struct {
	t        testing.TB
	mu       sync.Mutex
	numbered int
	open     map[string]*heldStream
}

// heldStream is one subscription: the events it holds, and the asks for its account it answers.
type heldStream struct {
	held  []string
	asked chan chan int
	ended chan struct{}
}

// publish holds event for every open subscription.
func (streams *heldStreams) publish(event string) {
	streams.mu.Lock()
	defer streams.mu.Unlock()
	for _, stream := range streams.open {
		stream.held = append(stream.held, event)
	}
}

// serve answers a subscription, or the account a query names.
func (streams *heldStreams) serve(w http.ResponseWriter, r *http.Request) {
	if held := r.URL.Query().Get("held"); held != "" {
		streams.mu.Lock()
		stream := streams.open[held]
		streams.mu.Unlock()
		written := 0
		if stream != nil {
			reply := make(chan int, 1)
			select {
			case stream.asked <- reply:
				written = <-reply
			case <-stream.ended:
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]int{"written": written})
		return
	}
	streams.mu.Lock()
	streams.numbered++
	number := strconv.Itoa(streams.numbered)
	stream := &heldStream{held: []string{"snapshot"}, asked: make(chan chan int), ended: make(chan struct{})}
	streams.open[number] = stream
	streams.mu.Unlock()
	defer func() {
		streams.mu.Lock()
		delete(streams.open, number)
		streams.mu.Unlock()
		close(stream.ended)
	}()
	w.Header().Set(apimanifest.HeldOpenHeader, "1")
	// The account's header is spelled out, as a page's server sends it, so the check builds against a lane without it.
	w.Header().Set("X-Overgo-Held-Account", "?held="+number)
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	flusher := w.(http.Flusher)
	flusher.Flush()
	written := 0
	for {
		select {
		case <-r.Context().Done():
			return
		case reply := <-stream.asked:
			streams.mu.Lock()
			held := stream.held
			stream.held = nil
			streams.mu.Unlock()
			for _, event := range held {
				n, err := fmt.Fprintf(w, "data: %s\n\n", event)
				if err != nil {
					// A page that dropped this subscription (its reconnect) fails a write; nothing else may.
					if !errors.Is(err, syscall.EPIPE) && !errors.Is(err, syscall.ECONNRESET) && r.Context().Err() == nil {
						streams.t.Errorf("the held stream failed to write to a page still subscribed: %v", err)
					}
					reply <- written
					return
				}
				written += n
			}
			flusher.Flush()
			reply <- written
		}
	}
}

// TestWebUIBrowserAWaitOnAStreamedEventOutlastsASlowServer holds the lane's idle verdict to what a subscription the page holds open
// still owes it: a server that has not yet pushed an event the page waits for, its first snapshot, an event published
// later, or a reconnect's snapshot, keeps the wait going until the page has it. The lane had left the workbench's
// activity stream uncounted, so a wait whose predicate needed the stream's next event read the page idle whenever the
// server was slow to push it (2026-12-12: TestWebUIBrowserServingStream's reconnect, TestWebUIBrowserTaskEffort's
// decision, under load). The server here pushes nothing until the page asks for its account, so a lane that does not
// ask reads the page idle at the first wait.
func TestWebUIBrowserAWaitOnAStreamedEventOutlastsASlowServer(t *testing.T) {
	t.Parallel()
	if os.Getenv("OVERGO_WEBUI_LANE") != "1" {
		testskip.NotApplicable(t, "the idle script runs in a real page through the web UI lane")
	}
	ctx := t.Context()
	streams := &heldStreams{t: t, open: map[string]*heldStream{}}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/runtime/activity/stream" {
			streams.serve(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write([]byte(heldStreamPage))
	}))
	defer server.Close()
	browser := testcheck.Must(Open(ctx, testcheck.Must(chromium.Find(os.Getenv("OVERGO_BROWSER")))(t), server.URL+"/"))(t)
	defer browser.Close()
	testcheck.NoError(t, browser.Eventually(ctx, `snapshots === 1`))
	streams.publish("turn")
	testcheck.NoError(t, browser.Eventually(ctx, `heard.includes("turn")`))
	testcheck.NoError(t, browser.Evaluate(ctx, `(() => { connect(); return true; })()`, nil))
	testcheck.NoError(t, browser.Eventually(ctx, `snapshots === 2`))
	var heard []string
	testcheck.NoError(t, browser.Evaluate(ctx, `heard`, &heard))
	if fmt.Sprint(heard) != "[snapshot turn snapshot]" {
		t.Fatalf("the page heard %v; want its snapshot, the turn, and its reconnect's snapshot", heard)
	}
}
