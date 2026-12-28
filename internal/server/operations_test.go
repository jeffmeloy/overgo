package server

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestOperationRuntimeLifecycle(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, &fakeGenerator{})
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "server-operation-recipe")
	runID := testutil.ArtifactID(t, artifact.KindRun, "server-operation-run")
	release := make(chan struct{})
	id := testcheck.Must(handler.operations.Submit(t.Context(), operation.Request{
		Task: recipe.TaskGeneration, Recipe: recipeID,
	}, func(ctx context.Context, _ operation.Reporter) (operation.Completion, error) {
		select {
		case <-ctx.Done():
			return operation.Completion{Run: runID}, ctx.Err()
		case <-release:
			return operation.Completion{Run: runID}, nil
		}
	}))(t)

	checkSwap := func(want bool) {
		t.Helper()
		response := serveTestRequest(handler, http.MethodGet, "/runtime/sessions", "")
		requireStatus(t, response, http.StatusOK)
		var state struct {
			Ready *bool `json:"swap_ready"`
		}
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &state))
		if state.Ready == nil || *state.Ready != want {
			t.Fatalf("want swap ready %t: %s", want, response.Body)
		}
	}
	checkSwap(false)
	statusResponse := serveTestRequest(handler, http.MethodGet, "/operations?id="+id.String(), "")
	requireStatus(t, statusResponse, http.StatusOK)
	var status operation.Status
	testcheck.NoError(t, json.Unmarshal(statusResponse.Body.Bytes(), &status))
	if status.ID != id || status.Recipe != recipeID || status.State == operation.StateCompleted {
		t.Fatalf("status = %+v", status)
	}

	body := testcheck.Must(json.Marshal(operationCancelRequest{ID: id}))(t)
	cancelResponse := serveTestRequest(handler, http.MethodPost, "/operations/cancel", string(body))
	requireStatus(t, cancelResponse, http.StatusAccepted)
	status = testcheck.Must(handler.operations.Wait(t.Context(), id))(t)
	if status.State != operation.StateCancelled || status.Run == nil || *status.Run != runID {
		t.Fatalf("cancelled status = %+v", status)
	}
	close(release)
	checkSwap(true)
	turn := handler.inflight.begin("detached", handler.config.MaxStoredResponses, func() {})
	turn.stop()
	checkSwap(false)
	turn.finish(responsesResponse{Status: "cancelled"}, "")
	checkSwap(true)
	job := &downloadJob{ID: 1, State: downloadStateRunning}
	testcheck.NoError(t, handler.downloads.admit(job, func() {}))
	defer handler.downloads.transfers.Done()
	handler.downloads.cancel(job.ID)
	checkSwap(false)
	handler.downloads.unwound(job)
	checkSwap(true)
}
