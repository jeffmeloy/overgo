package server

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestFrontPageConversations pins durable conversations (professional GUI
// campaign, gui-conversations/durable-sessions): a stored response chain
// is listed as one conversation with a derived title, its messages
// materialize for resumption, a label renames and archives it as a new
// record, and a completed turn replays through the follow route. The
// conversation legs drive the page over these routes.
func TestFrontPageConversations(t *testing.T) {
	t.Parallel()
	handler := newTestHandlerWithRepository(t, responseRecipeGenerator(t, &fakeGenerator{}))
	defer handler.Close()
	// The page counts with the exact request it streams: stream, store and sampling fields included.
	counted := serveTestRequest(handler, http.MethodPost, "/v1/responses/input_tokens", `{"input":"hello there world","stream":true,"store":true,"temperature":0.2,"max_output_tokens":8}`)
	if counted.Code != http.StatusOK || !strings.Contains(counted.Body.String(), `"input_tokens"`) {
		t.Fatalf("count status = %d body=%s", counted.Code, counted.Body.String())
	}
	first := serveTestRequest(handler, http.MethodPost, "/v1/responses", `{"input":"hello there world","max_output_tokens":1}`)
	requireStatus(t, first, http.StatusOK)
	var initial responsesResponse
	testcheck.NoError(t, json.Unmarshal(first.Body.Bytes(), &initial))
	second := serveTestRequest(handler, http.MethodPost, "/v1/responses",
		`{"input":"next","max_output_tokens":1,"previous_response_id":"`+initial.ID+`"}`)
	requireStatus(t, second, http.StatusOK)
	var continued responsesResponse
	testcheck.NoError(t, json.Unmarshal(second.Body.Bytes(), &continued))

	listed := serveTestRequest(handler, http.MethodGet, "/interactions", "")
	requireStatus(t, listed, http.StatusOK)
	var list conversationListResponse
	testcheck.NoError(t, json.Unmarshal(listed.Body.Bytes(), &list))
	if len(list.Conversations) != 1 || list.Conversations[0].Root != initial.ID || list.Conversations[0].Latest != continued.ID ||
		list.Conversations[0].Turns != 2 || list.Conversations[0].Title != "hello there world" {
		t.Fatalf("conversations = %+v", list.Conversations)
	}

	messages := serveTestRequest(handler, http.MethodGet, "/interactions/messages?response="+continued.ID, "")
	requireStatus(t, messages, http.StatusOK)
	var chain conversationMessagesResponse
	testcheck.NoError(t, json.Unmarshal(messages.Body.Bytes(), &chain))
	if chain.Root != initial.ID || len(chain.Messages) != 4 || chain.Messages[0].Content != "hello there world" || chain.Messages[2].Content != "next" {
		t.Fatalf("chain = %+v", chain)
	}

	labelled := serveTestRequest(handler, http.MethodPost, "/interactions/label", `{"root":"`+initial.ID+`","title":"Greeting","archived":true}`)
	requireStatus(t, labelled, http.StatusOK)
	relisted := serveTestRequest(handler, http.MethodGet, "/interactions", "")
	testcheck.NoError(t, json.Unmarshal(relisted.Body.Bytes(), &list))
	if len(list.Conversations) != 1 || list.Conversations[0].Title != "Greeting" || !list.Conversations[0].Archived {
		t.Fatalf("labelled conversations = %+v", list.Conversations)
	}
	if missing := serveTestRequest(handler, http.MethodPost, "/interactions/label", `{"root":"resp_999","title":"x"}`); missing.Code != http.StatusNotFound {
		t.Errorf("label of an unknown conversation status = %d", missing.Code)
	}

	follow := serveTestRequest(handler, http.MethodGet, "/interactions/follow?response="+continued.ID, "")
	if follow.Code != http.StatusOK || !strings.Contains(follow.Body.String(), "event: response.output_text.delta") ||
		!strings.Contains(follow.Body.String(), "event: response.incomplete") {
		t.Fatalf("follow of a durable turn = %d %s", follow.Code, follow.Body.String())
	}
	if unknown := serveTestRequest(handler, http.MethodGet, "/interactions/follow?response=resp_999", ""); unknown.Code != http.StatusNotFound {
		t.Errorf("follow of an unknown turn status = %d", unknown.Code)
	}
}
