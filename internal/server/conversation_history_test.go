package server

import (
	"bufio"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// A real store with more leaves than one configured page, duplicate titles,
// a parent chain longer than a page, and an independently identified model.
func conversationHistoryFixture(t testing.TB) (*Handler, string, string) {
	t.Helper()
	store := overgodbtest.Open(t, t.TempDir())
	h := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Stored answer"}}))
	h.config.MaxStoredResponses = 2
	respond := func(input, previous string) string {
		body := testcheck.Must(json.Marshal(map[string]any{"input": input, "previous_response_id": previous, "max_output_tokens": 1}))(t)
		response := serveTestRequest(h, http.MethodPost, "/v1/responses", string(body))
		var result responsesResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &result) != nil {
			t.Fatalf("seed response: %d %s", response.Code, response.Body)
		}
		return result.ID
	}
	root := respond("Older title", "")
	respond("Duplicate", "")
	respond("Duplicate", "")
	respond("Recent title", "")
	latest := root
	for range 4 {
		latest = respond("Next history turn", latest)
	}
	otherRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "history-other-recipe")
	otherModel := testutil.ArtifactID(t, artifact.KindModel, "history-other-model")
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "history/other", Artifacts: []artifact.Descriptor{{ID: otherRecipe}, {ID: otherModel}}}); err != nil {
		t.Fatal(err)
	}
	if _, err := runrecord.PublishInteraction(t.Context(), store, runrecord.Interaction{Response: "resp_other", Recipe: otherRecipe, Model: otherModel, Node: "respond"},
		[]runrecord.InteractionMessage{{Role: "user", Content: "Other model history"}, {Role: "assistant", Content: "An answer from another model"}}, runrecord.OutcomeSucceeded); err != nil {
		t.Fatal(err)
	}
	return h, root, latest
}

// listedConversations reads the first page of /interactions as the page
// reads it; a refusal (a 409 history_changed among them) fails the test
// with its status and body instead of decoding as an empty list.
func listedConversations(t testing.TB, handler http.Handler) conversationListResponse {
	t.Helper()
	response := serveTestRequest(handler, http.MethodGet, "/interactions", "")
	var listed conversationListResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listed) != nil {
		t.Fatalf("/interactions = %d %s", response.Code, response.Body)
	}
	return listed
}

// A stored turn held in generation (the generator's release, never a wait)
// is listed by its reservation, and its final record is still owed: a
// reader then races that commit, as the front-surfaces browser check did
// when it settled on the user row's inspect button, which the page shows
// at response.created. Once the client reads response.completed the final
// record is committed: the next read lists the turn as completed.
func TestAnInteractionIsListedOnceItsResponseCompletes(t *testing.T) {
	t.Parallel()
	generator := &fakeGenerator{pieces: []string{"Held answer"}, started: make(chan struct{}), release: make(chan struct{})}
	handler := newTestHandlerForRepository(t, overgodbtest.Open(t, t.TempDir()), responseRecipeGenerator(t, generator))
	server := httptest.NewServer(handler)
	defer server.Close()
	response := testcheck.Must(http.Post(server.URL+"/v1/responses", "application/json", strings.NewReader(`{"input":"Hold me","stream":true,"store":true,"max_output_tokens":4}`)))(t)
	defer response.Body.Close()
	events := bufio.NewScanner(response.Body)
	readThrough := func(event string) {
		for events.Scan() {
			if events.Text() == "event: "+event {
				return
			}
		}
		t.Fatalf("the stream ended before %s: %d %v", event, response.StatusCode, events.Err())
	}
	readThrough("response.created")
	<-generator.started
	held := listedConversations(t, handler)
	if len(held.Conversations) != 1 {
		t.Fatalf("the held turn's reservation is not listed: %+v", held)
	}
	id := held.Conversations[0].Latest
	var chain conversationMessagesResponse
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(handler, http.MethodGet, "/interactions/messages?response="+id, "").Body.Bytes(), &chain))
	if chain.Status == "completed" {
		t.Fatalf("the held turn %s reads completed before its final record: %+v", id, chain)
	}
	close(generator.release)
	readThrough("response.completed")
	listed := listedConversations(t, handler)
	if len(listed.Conversations) != 1 || listed.Conversations[0].Latest != id {
		t.Fatalf("after response.completed the list is %+v, want %s", listed, id)
	}
	chain = conversationMessagesResponse{}
	testcheck.NoError(t, json.Unmarshal(serveTestRequest(handler, http.MethodGet, "/interactions/messages?response="+id, "").Body.Bytes(), &chain))
	if chain.Status != "completed" || len(chain.Messages) != 2 || chain.Messages[1].Content != "Held answer" {
		t.Fatalf("after response.completed the turn reads %+v", chain)
	}
}

func TestConversationHistoryPaging(t *testing.T) {
	t.Parallel()
	h, root, latest := conversationHistoryFixture(t)
	list := func(path string) conversationListResponse {
		t.Helper()
		response := serveTestRequest(h, http.MethodGet, path, "")
		var result conversationListResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &result) != nil {
			t.Fatalf("list: %d %s", response.Code, response.Body)
		}
		return result
	}
	first := list("/interactions?view=active")
	if len(first.Conversations) != 2 || first.Next == "" {
		t.Fatalf("first page: %+v", first)
	}
	seen := map[string]bool{}
	page := first
	for {
		for _, item := range page.Conversations {
			if seen[item.Latest] {
				t.Fatalf("duplicate leaf: %s", item.Latest)
			}
			seen[item.Latest] = true
			if item.Latest == latest && (item.Root != root || item.Turns != 5 || item.Title != "Older title") {
				t.Fatalf("page-truncated ancestry: %+v", item)
			}
		}
		if page.Next == "" {
			break
		}
		page = list("/interactions?view=active&cursor=" + url.QueryEscape(page.Next))
	}
	if len(seen) != 5 || !seen[latest] {
		t.Fatalf("history lost leaves: %v", seen)
	}
	if matches := list("/interactions?q=duplicate&view=active"); len(matches.Conversations) != 2 {
		t.Fatalf("duplicate-title search: %+v", matches)
	}
	if empty := list("/interactions?q=absent&view=active"); len(empty.Conversations) != 0 || empty.Next != "" {
		t.Fatalf("empty search: %+v", empty)
	}
	for _, path := range []string{"/interactions?limit=0", "/interactions?view=wrong", "/interactions?cursor=bad", "/interactions?view=active&q=changed&cursor=" + url.QueryEscape(first.Next)} {
		if response := serveTestRequest(h, http.MethodGet, path, ""); response.Code != http.StatusBadRequest {
			t.Errorf("invalid query %s: %d", path, response.Code)
		}
	}
	label := `{"root":"` + root + `","title":"Renamed","archived":true}`
	for range 2 {
		if response := serveTestRequest(h, http.MethodPost, "/interactions/label", label); response.Code != http.StatusOK {
			t.Fatalf("idempotent label: %d %s", response.Code, response.Body)
		}
	}
	if response := serveTestRequest(h, http.MethodGet, "/interactions?view=active&cursor="+url.QueryEscape(first.Next), ""); response.Code != http.StatusConflict {
		t.Fatalf("stale page accepted: %d", response.Code)
	}
	archived := list("/interactions?view=archived")
	if len(archived.Conversations) != 1 || archived.Conversations[0].Root != root {
		t.Fatalf("archive: %+v", archived)
	}
	if response := serveTestRequest(h, http.MethodPost, "/interactions/label", `{"root":"`+root+`","title":"Renamed","archived":false}`); response.Code != http.StatusOK {
		t.Fatal(response.Body)
	}
	if restored := list("/interactions?view=active&q=renamed"); len(restored.Conversations) != 1 || restored.Conversations[0].Latest != latest {
		t.Fatalf("restore: %+v", restored)
	}
	for range 2 {
		for _, archived := range []bool{true, false} {
			body := testcheck.Must(json.Marshal(map[string]any{"root": root, "title": "Renamed", "archived": archived}))(t)
			if response := serveTestRequest(h, http.MethodPost, "/interactions/label", string(body)); response.Code != http.StatusOK {
				t.Fatal(response.Body)
			}
			label, found, err := conversationLabelCodec().Resolve(t.Context(), h.repository, conversationLabelAliasRoot+root)
			if err != nil || !found || label.Archived != archived {
				t.Fatalf("repeated archive/restore: %+v %v", label, err)
			}
		}
	}
	for _, id := range []string{latest, "resp_other"} {
		response := serveTestRequest(h, http.MethodGet, "/interactions/messages?response="+id, "")
		var messages conversationMessagesResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &messages) != nil || len(messages.Messages) == 0 || !messages.Model.Valid() || !messages.Recipe.Valid() {
			t.Fatalf("read stored transcript: %d %s", response.Code, response.Body)
		}
		if id == latest && (len(messages.Messages) != 10 || messages.Root != root) {
			t.Fatalf("materialized chain: %+v", messages)
		}
	}
}

func TestConversationHistoryRefresh(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	writer := overgodbtest.Create(t, root)
	generator := responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"External answer"}})
	producer := newTestHandlerForRepository(t, writer, generator)
	reader := overgodbtest.Create(t, root)
	consumer := newTestHandlerForRepository(t, reader, generator)
	response := serveTestRequest(producer, http.MethodPost, "/v1/responses", `{"input":"External conversation","max_output_tokens":1}`)
	var turn responsesResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &turn) != nil {
		t.Fatal(response.Body)
	}
	// The consumer was opened before this turn was committed by another handle.
	response = serveTestRequest(consumer, http.MethodGet, "/interactions/messages?response="+turn.ID, "")
	var transcript conversationMessagesResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &transcript) != nil || len(transcript.Messages) != 2 {
		t.Fatalf("external transcript refresh: %d %s", response.Code, response.Body)
	}
	for _, label := range []struct {
		handler *Handler
		title   string
	}{{producer, "External rename"}, {consumer, "Local rename"}} {
		response = serveTestRequest(label.handler, http.MethodPost, "/interactions/label", `{"root":"`+turn.ID+`","title":"`+label.title+`"}`)
		if response.Code != http.StatusOK {
			t.Fatalf("external label refresh: %d %s", response.Code, response.Body)
		}
	}
	response = serveTestRequest(producer, http.MethodGet, "/interactions?view=active&q=Local", "")
	var listing conversationListResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &listing) != nil || len(listing.Conversations) != 1 || listing.Conversations[0].Title != "Local rename" {
		t.Fatalf("external list refresh: %d %s", response.Code, response.Body)
	}
}
