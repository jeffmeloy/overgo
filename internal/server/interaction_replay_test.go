package server

import (
	"encoding/json"
	"net/http"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

func TestReplayGUI(t *testing.T) {
	t.Parallel()
	handler := newTestHandlerWithRepository(t, responseRecipeGenerator(t, &fakeGenerator{}))
	handler.publishResponseInteraction(t.Context(), "resp_trace", artifact.ID{}, []modelapi.ChatMessage{
		{Role: modelapi.ChatRoleUser, Content: "question"},
		{Role: modelapi.ChatRoleAssistant, Content: "answer"},
	}, runrecord.OutcomeSucceeded, "", turnRecord{})
	response := serveTestRequest(handler, http.MethodGet, "/interactions/replay?response=resp_trace", "")
	if response.Code != http.StatusOK {
		t.Fatalf("replay status=%d body=%s", response.Code, response.Body.String())
	}
	var replay interactionReplayResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &replay))
	if replay.ID.Kind() != artifact.KindEvidence || replay.Trace.Request.Kind() != artifact.KindEvidence ||
		len(replay.Trace.Events) != 2 || replay.Trace.Events[1].Kind != runrecord.InteractionEventOutput {
		t.Fatalf("replay response = %+v", replay)
	}
}

// TestAStoreThatCannotBeReadIsNotReportedAsMissing holds the handlers that look an interaction up by its name to say
// which of the two it was: one the store does not hold is not found, and a store that cannot be read is the server's
// failure, where each had answered that the trace or the conversation does not exist.
func TestAStoreThatCannotBeReadIsNotReportedAsMissing(t *testing.T) {
	t.Parallel()
	handler := newTestHandlerWithRepository(t, responseRecipeGenerator(t, &fakeGenerator{}))
	ask := func(want int) {
		t.Helper()
		for _, asked := range [][3]string{
			{http.MethodGet, "/interactions/replay?response=resp_absent", ""},
			{http.MethodPost, "/interactions/label", `{"root":"resp_absent","title":"kept"}`},
		} {
			if response := serveTestRequest(handler, asked[0], asked[1], asked[2]); response.Code != want {
				t.Errorf("%s %s: status %d, want %d: %s", asked[0], asked[1], response.Code, want, response.Body.String())
			}
		}
	}
	ask(http.StatusNotFound)
	testcheck.NoError(t, handler.repository.Close())
	ask(http.StatusInternalServerError)
}
