package server

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestConversationSessionCancelsOnSpeech(t *testing.T) {
	t.Parallel()
	// Read the handle before request EOF, just as a duplex microphone does.
	open := func(server *httptest.Server, session string) (string, *io.PipeWriter) {
		t.Helper()
		reader, writer := io.Pipe()
		t.Cleanup(func() { writer.Close() })
		body := io.MultiReader(strings.NewReader(`{"session_id":"`+session+`"}`+"\n"), reader)
		req := testcheck.Must(http.NewRequestWithContext(t.Context(), http.MethodPost, server.URL+"/interactions/voice", body))(t)
		req.Header.Set("Content-Type", "application/x-ndjson")
		res := testcheck.Must(server.Client().Do(req))(t)
		t.Cleanup(func() { res.Body.Close() })
		events := bufio.NewScanner(res.Body)
		if res.StatusCode != http.StatusOK || !events.Scan() || events.Text() != "event: voice.ready" || !events.Scan() {
			t.Fatalf("opening voice turn: %s %s", res.Status, events.Text())
		}
		var ready struct {
			ID string `json:"turn_id"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(strings.TrimPrefix(events.Text(), "data: ")), &ready))
		if ready.ID == "" {
			t.Fatal("missing turn identity")
		}
		return ready.ID, writer
	}

	generator := &responseControlGenerator{
		recipeInspectorGenerator: responseRecipeGenerator(t, &fakeGenerator{}),
		starts:                   make(chan context.Context), prefix: "Partial answer",
	}
	base, speech := newSpeechOutputFixture(t)
	speech.gate = make(chan struct{})
	h := newTestHandlerForRepository(t, base.config.Repository, generator, func(c *Config) {
		c.MaxConcurrent, c.Workflows = 2, speech
	})
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/interactions/voice", `{}`), http.StatusBadRequest)
	const handle = "X-Overgo-Voice-Turn"
	server := httptest.NewServer(h)
	t.Cleanup(server.Close)
	first, boundary := open(server, "desk")
	second, other := open(server, "phone")
	excess := serveTestRequest(h, http.MethodPost, "/interactions/voice", `{"session_id":"extra"}`)
	requireStatus(t, excess, http.StatusTooManyRequests)
	text := func(id string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(`{"input":"hello","max_output_tokens":2,"store":true,"stream":true}`))
		r.Header.Set(handle, id)
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		return w
	}
	start := func(id string) (context.Context, <-chan *httptest.ResponseRecorder) {
		t.Helper()
		done := make(chan *httptest.ResponseRecorder, 1)
		go func() { done <- text(id) }()
		select {
		case execution := <-generator.starts:
			return execution, done
		case w := <-done:
			t.Fatalf("no generation: %s", w.Body)
			return nil, nil
		}
	}
	execution, done := start(first)
	requireStatus(t, text(first), http.StatusConflict)
	audio := func(w http.ResponseWriter) {
		request := speechOutputRequest(speech, false)
		request.Header.Set(handle, first)
		h.ServeHTTP(w, request)
	}
	entered, release := make(chan struct{}), make(chan struct{})
	close(release)
	out := &heldSpeechResponse{ResponseRecorder: httptest.NewRecorder(), entered: entered, release: release}
	finished := make(chan struct{})
	go func() { defer close(finished); audio(out) }()
	select {
	case <-entered:
	case <-finished:
		t.Fatalf("speech ended before audio: %s", out.Body)
	}
	rejectAudio := func() {
		t.Helper()
		w := httptest.NewRecorder()
		audio(w)
		requireStatus(t, w, http.StatusConflict)
	}
	rejectAudio()
	testcheck.NoError(t, json.NewEncoder(boundary).Encode(map[string]bool{"speech": true}))
	<-execution.Done()
	<-finished
	<-speech.cancelled
	if strings.Count(out.Body.String(), "event: audio") != 1 || strings.Contains(out.Body.String(), "event: completed") {
		t.Fatal("stale audio after speech boundary")
	}
	w := <-done
	if !strings.Contains(w.Body.String(), "event: response.cancelled") || generator.calls.Load() != 1 {
		t.Fatalf("interrupted generation = %s", w.Body)
	}
	rejectAudio()
	requireStatus(t, text(first), http.StatusConflict)
	third, _ := open(server, "desk")
	reconnected, ended := start(third)
	fourth, disconnect := open(server, "desk")
	<-reconnected.Done()
	<-ended
	requireStatus(t, text(third), http.StatusConflict)
	current, stopped := start(fourth)
	testcheck.NoError(t, disconnect.Close())
	<-current.Done()
	<-stopped
	// The independent control connection must still admit its own reply.
	isolated, last := start(second)
	if isolated.Err() != nil {
		t.Fatal("another microphone was stopped")
	}
	testcheck.NoError(t, other.Close())
	<-isolated.Done()
	<-last
	server.Close()
	// Both slots must be reusable by entirely new microphones.
	stream := httptest.NewServer(h)
	t.Cleanup(stream.Close)
	open(stream, "one")
	open(stream, "two")
}
