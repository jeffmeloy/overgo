package server

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"overgo/internal/apimanifest"
	"overgo/internal/testcheck"
)

// TestAStreamsAccountCountsWhatItHasSent holds the activity stream's account (apimanifest.HeldAccountHeader) to the
// bytes on the wire: asked, it answers once the stream has sent what it held, its first snapshots and an event
// published after them, so a reader that reads exactly that many bytes has them all; the ask is itself no request the
// stream then owes a notice of, and a stream that has ended owes nothing.
func TestAStreamsAccountCountsWhatItHasSent(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, &fakeGenerator{})
	defer handler.Close()
	server := httptest.NewServer(handler)
	defer server.Close()
	stream := testcheck.Must(http.Get(server.URL + "/runtime/activity/stream"))(t)
	defer stream.Body.Close()
	address := stream.Header.Get(apimanifest.HeldAccountHeader)
	if stream.Header.Get(apimanifest.HeldOpenHeader) == "" || address == "" {
		t.Fatalf("the stream answered headers %v; want it held open with an account", stream.Header)
	}
	account := testcheck.Must(url.Parse(server.URL + "/runtime/activity/stream"))(t).ResolveReference(testcheck.Must(url.Parse(address))(t)).String()
	written := func() int {
		t.Helper()
		answer := testcheck.Must(http.Get(account))(t)
		defer answer.Body.Close()
		if answer.Header.Get(apimanifest.HeldOpenHeader) != "" {
			t.Fatalf("the account's answer says it is held open")
		}
		var body struct{ Written int }
		testcheck.NoError(t, json.NewDecoder(answer.Body).Decode(&body))
		return body.Written
	}
	read := func(bytes int) string {
		t.Helper()
		data := make([]byte, bytes)
		testcheck.Must(io.ReadFull(stream.Body, data))(t)
		return string(data)
	}
	first := written()
	if sent := read(first); !strings.HasSuffix(sent, "event: resync\ndata: {}\n\n") {
		t.Fatalf("the stream's first %d bytes are %q; want its snapshots, ending in the resync", first, sent)
	}
	handler.events.publish("workspace.changed", workspaceChange{Inventory: "/agents"})
	then := written()
	if sent := read(then - first); sent != "event: workspace.changed\ndata: {\"inventory\":\"/agents\"}\n\n" {
		t.Fatalf("after a publication the stream sent %q", sent)
	}
	if again := written(); again != then {
		t.Fatalf("asked again with nothing published, the account says %d bytes, then %d", then, again)
	}
	stream.Body.Close()
	handler.events.close()
	if ended := written(); ended != 0 {
		t.Fatalf("a stream that has ended owes %d bytes", ended)
	}
}
