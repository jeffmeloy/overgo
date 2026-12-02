package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestWorkflowRunIsIdempotentByRequestID posts one numbered submission many times,
// at once and again afterwards: every answer names one operation and the executor
// ran once; the same number on other input is refused, a number that is no token is
// refused, and a submission with no number still starts an operation of its own each
// time.
func TestWorkflowRunIsIdempotentByRequestID(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "numbered workflow recipe")
	generator := &generationWorkspaceGenerator{
		fakeGenerator: &fakeGenerator{}, repository: store,
		run: testutil.ArtifactID(t, artifact.KindRun, "numbered workflow run"),
		capability: WorkflowCapability{
			Task: recipe.TaskGeneration, Recipe: recipeID,
			Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.generate"}}},
			Controls: []workflowControl{{Name: "text", Type: workflowControlText, Required: true}},
		},
	}
	handler := testcheck.Must(New(Config{Repository: store, Workflows: generator}, generator))(t)
	t.Cleanup(func() { _ = handler.Close() })
	post := func(request, text string) (int, workflowResponse) {
		t.Helper()
		body := testcheck.Must(json.Marshal(workflowRequest{Task: recipe.TaskGeneration, Recipe: recipeID, Input: json.RawMessage(fmt.Sprintf(`{"text":%q}`, text)), Request: request}))(t)
		response := serveTestRequest(handler, http.MethodPost, "/generation/run", string(body))
		var submission workflowResponse
		if response.Code == http.StatusAccepted {
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &submission))
		}
		return response.Code, submission
	}
	executions := func() int {
		generator.mu.Lock()
		defer generator.mu.Unlock()
		return generator.executions
	}

	// Eight posts of one numbered submission at once, then one more after it finished.
	operations := make([]artifact.ID, 8)
	var group sync.WaitGroup
	for index := range operations {
		group.Go(func() {
			code, submission := post("run-one", "hello")
			if code != http.StatusAccepted {
				t.Errorf("post %d answered %d", index, code)
			}
			operations[index] = submission.Operation
		})
	}
	group.Wait()
	for _, id := range operations {
		if id != operations[0] || !id.Valid() {
			t.Fatalf("numbered posts named operations %v, want one", operations)
		}
	}
	if waited := serveTestRequest(handler, http.MethodGet, "/operations/wait?id="+operations[0].String(), ""); waited.Code != http.StatusOK {
		t.Fatalf("wait status=%d body=%s", waited.Code, waited.Body.String())
	}
	if code, again := post("run-one", "hello"); code != http.StatusAccepted || again.Operation != operations[0] {
		t.Fatalf("a repeat after the run finished = (%d, %v), want the same operation %v", code, again.Operation, operations[0])
	}
	if got := executions(); got != 1 {
		t.Fatalf("%d executions of one numbered submission, want one", got)
	}

	// The number belongs to what was asked: other input under it is refused, and starts nothing.
	response := serveTestRequest(handler, http.MethodPost, "/generation/run", mustJSON(t, workflowRequest{Task: recipe.TaskGeneration, Recipe: recipeID, Input: json.RawMessage(`{"text":"another"}`), Request: "run-one"}))
	if response.Code != http.StatusConflict || !strings.Contains(response.Body.String(), "request_id_reused") {
		t.Fatalf("reused number: status=%d body=%s, want a conflict naming the reuse", response.Code, response.Body.String())
	}
	for _, bad := range []string{"has space", strings.Repeat("x", maxRequestIDLength+1), "semi;colon"} {
		if code, _ := post(bad, "hello"); code != http.StatusBadRequest {
			t.Errorf("request id %q answered %d, want a bad request", bad, code)
		}
	}
	if got := executions(); got != 1 {
		t.Fatalf("%d executions after refusals, want still one", got)
	}

	// With no number a submission is its own, as before.
	_, first := post("", "plain")
	_, second := post("", "plain")
	if first.Operation == second.Operation {
		t.Fatalf("two unnumbered submissions named one operation %v", first.Operation)
	}
}

func mustJSON(t *testing.T, value any) string {
	t.Helper()
	return testutil.JSON(t, value)
}

// TestRunLedgerCoalescesInFlightAndReleasesOnFailureOrPanic verifies the shrunk
// in-flight runLedger (SQA-571): concurrent callers on the same key wait on one
// entry, a conflicting fingerprint is refused, finishing clears the in-flight
// slot (durable state lives in OvergoDB), and a panic abandons waiters cleanly.
func TestRunLedgerCoalescesInFlightAndReleasesOnFailureOrPanic(t *testing.T) {
	t.Parallel()
	var ledger runLedger
	fingerprint := [32]byte{1}
	entry, owner, err := ledger.begin("a", fingerprint)
	if err != nil || !owner {
		t.Fatalf("first claim = (owner %t, %v)", owner, err)
	}
	waiting, owner, err := ledger.begin("a", fingerprint)
	if err != nil || owner || waiting != entry {
		t.Fatalf("second claim = (owner %t, same entry %t, %v), want to wait on the first", owner, waiting == entry, err)
	}
	if _, _, err := ledger.begin("a", [32]byte{2}); !errors.Is(err, errRequestIDReused) {
		t.Fatalf("mismatched fingerprint during in-flight claim = %v, want errRequestIDReused", err)
	}
	ledger.finish("a", entry, artifact.ID{}, errors.New("refused"))
	if len(ledger.entries) != 0 {
		t.Fatalf("after finish ledger still holds %d entries; want 0", len(ledger.entries))
	}

	panicking, owner, err := ledger.begin("panics", fingerprint)
	if err != nil || !owner {
		t.Fatalf("claim = (owner %t, %v)", owner, err)
	}
	other, owner, _ := ledger.begin("panics", fingerprint)
	if owner || other != panicking {
		t.Fatal("a second caller did not wait on the first")
	}
	released := make(chan error, 1)
	go func() { _, err := panicking.wait(t.Context()); released <- err }()
	func() {
		defer func() {
			if recover() == nil {
				t.Error("the panic was swallowed")
			}
		}()
		_, _ = ledger.run("panics", panicking, func() (artifact.ID, error) { panic("submitting failed") })
	}()
	if err := <-released; !errors.Is(err, errSubmissionAbandoned) {
		t.Fatalf("a caller waiting on a submission that panicked got %v, want it abandoned", err)
	}
	if _, owner, _ := ledger.begin("panics", fingerprint); !owner {
		t.Fatal("the next try after a panic does not own a submission of its own")
	}
}

// TestDurableSubmissionSurvivesServerRestart verifies SQA-571: a numbered
// submission is bound atomically in OvergoDB before execution, so across a full
// server restart a retry returns the same operation without re-executing, a
// reused request number with different input is refused, and a submission bound
// before a crash recovers under that exact same operation ID.
func TestDurableSubmissionSurvivesServerRestart(t *testing.T) {
	t.Parallel()
	storeDir := t.TempDir()
	store := overgodbtest.Open(t, storeDir)
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "restart workflow recipe")
	runID := testutil.ArtifactID(t, artifact.KindRun, "restart workflow run")
	newServer := func(s *overgodb.Store) (*Handler, *generationWorkspaceGenerator) {
		t.Helper()
		gen := &generationWorkspaceGenerator{
			fakeGenerator: &fakeGenerator{}, repository: s, run: runID,
			capability: WorkflowCapability{
				Task: recipe.TaskGeneration, Recipe: recipeID,
				Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.generate"}}},
				Controls: []workflowControl{{Name: "text", Type: workflowControlText, Required: true}},
			},
		}
		h := testcheck.Must(New(Config{Repository: s, Workflows: gen}, gen))(t)
		return h, gen
	}
	post := func(h *Handler, request, text string) (int, workflowResponse, string) {
		t.Helper()
		body := mustJSON(t, workflowRequest{Task: recipe.TaskGeneration, Recipe: recipeID, Input: json.RawMessage(fmt.Sprintf(`{"text":%q}`, text)), Request: request})
		resp := serveTestRequest(h, http.MethodPost, "/generation/run", body)
		var sub workflowResponse
		if resp.Code == http.StatusAccepted {
			testcheck.NoError(t, json.Unmarshal(resp.Body.Bytes(), &sub))
		}
		return resp.Code, sub, resp.Body.String()
	}

	// 1. Server 1 submits and completes "run-restart", then shuts down.
	h1, gen1 := newServer(store)
	code, sub1, body := post(h1, "run-restart", "hello")
	if code != http.StatusAccepted || !sub1.Operation.Valid() {
		t.Fatalf("server 1 submit = (%d, %s)", code, body)
	}
	if waited := serveTestRequest(h1, http.MethodGet, "/operations/wait?id="+sub1.Operation.String(), ""); waited.Code != http.StatusOK {
		t.Fatalf("server 1 wait = %d %s", waited.Code, waited.Body.String())
	}
	testcheck.NoError(t, h1.Close())
	if gen1.executions != 1 {
		t.Fatalf("server 1 executions = %d; want 1", gen1.executions)
	}

	// 2. Server 2 starts fresh on the same store: retry returns the same operation with 0 executions,
	// and reusing the request number with different input is refused across the restart.
	h2, gen2 := newServer(store)
	t.Cleanup(func() { _ = h2.Close() })
	code, sub2, body := post(h2, "run-restart", "hello")
	if code != http.StatusAccepted || sub2.Operation != sub1.Operation {
		t.Fatalf("server 2 retry = (%d, %v, %s); want same operation %s", code, sub2.Operation, body, sub1.Operation)
	}
	if waited := serveTestRequest(h2, http.MethodGet, "/operations/wait?id="+sub2.Operation.String(), ""); waited.Code != http.StatusOK {
		t.Fatalf("server 2 wait after restart = %d %s", waited.Code, waited.Body.String())
	}
	if gen2.executions != 0 {
		t.Fatalf("server 2 started %d duplicate executions on retry after restart; want 0", gen2.executions)
	}
	if code, _, body := post(h2, "run-restart", "different"); code != http.StatusConflict || !strings.Contains(body, "request_id_reused") {
		t.Fatalf("server 2 reused id = (%d, %s); want 409 request_id_reused", code, body)
	}

	// 3. A submission bound durably before a crash (no completion marker) recovers under the exact same ID.
	crashReq := workflowRequest{Task: recipe.TaskGeneration, Recipe: recipeID, Input: json.RawMessage(`{"text":"recover-me"}`), Request: "run-crashed"}
	fp := testcheck.Must(submissionFingerprint(crashReq))(t)
	claimedID, alreadyBound, completed, _, err := claimDurableSubmission(t.Context(), store, string(workflowGeneration)+"/run-crashed", fp, recipe.TaskGeneration, recipeID)
	testcheck.NoError(t, err)
	if alreadyBound || completed || !claimedID.Valid() {
		t.Fatalf("pre-crash claim = (%s, already=%t, done=%t)", claimedID, alreadyBound, completed)
	}
	code, recovered, body := post(h2, "run-crashed", "recover-me")
	if code != http.StatusAccepted || recovered.Operation != claimedID {
		t.Fatalf("post-crash recovery = (%d, %v, %s); want exact claimed ID %s", code, recovered.Operation, body, claimedID)
	}
	if waited := serveTestRequest(h2, http.MethodGet, "/operations/wait?id="+recovered.Operation.String(), ""); waited.Code != http.StatusOK {
		t.Fatalf("recovered wait = %d %s", waited.Code, waited.Body.String())
	}
	if gen2.executions != 1 {
		t.Fatalf("post-crash recovery executions = %d; want 1", gen2.executions)
	}
}
