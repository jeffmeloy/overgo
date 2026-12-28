package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type generationWorkspaceGenerator struct {
	*fakeGenerator
	capability WorkflowCapability
	run        artifact.ID
	repository artifact.Repository
	mu         sync.Mutex
	request    generationWorkspaceInput
	executions int
}

type generationWorkspaceInput struct {
	Text string `json:"text"`
	Seed *int64 `json:"seed,omitempty"`
}

func (generator *generationWorkspaceGenerator) WorkflowCapabilities(_ context.Context, kind WorkflowKind) ([]WorkflowCapability, error) {
	if kind != workflowGeneration {
		return nil, nil
	}
	return []WorkflowCapability{generator.capability}, nil
}

func (generator *generationWorkspaceGenerator) ExecuteWorkflow(
	ctx context.Context,
	_ WorkflowKind,
	_ WorkflowCapability,
	raw json.RawMessage,
	reporter operation.Reporter,
) (operation.Completion, error) {
	var input generationWorkspaceInput
	if err := json.Unmarshal(raw, &input); err != nil {
		return operation.Completion{Run: generator.run}, err
	}
	generator.mu.Lock()
	generator.request = input
	generator.executions++
	generator.mu.Unlock()
	if _, err := generator.repository.Commit(ctx, artifact.Batch{
		Key: "fixture/workflow/" + generator.run.String(), Artifacts: []artifact.Descriptor{{ID: generator.run}},
	}); err != nil {
		return operation.Completion{Run: generator.run}, err
	}
	reporter.Publishing()
	return operation.Completion{Run: generator.run}, nil
}

func TestGenerationWorkspaceUsesRecipeCapabilities(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "generation-workspace-recipe")
	runID := testutil.ArtifactID(t, artifact.KindRun, "generation-workspace-run")
	generator := &generationWorkspaceGenerator{
		fakeGenerator: &fakeGenerator{},
		run:           runID,
		repository:    store,
		capability: WorkflowCapability{
			Task: recipe.TaskSpeech, Recipe: recipeID,
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.generate"}}},
			Controls: []workflowControl{
				{Name: "text", Type: workflowControlText, Required: true},
				{Name: "seed", Type: workflowControlInteger},
			},
		},
	}
	handler := testcheck.Must(New(Config{Repository: store, Workflows: generator}, generator))(t)
	t.Cleanup(func() { _ = handler.Close() })
	capabilities := serveTestRequest(handler, http.MethodGet, "/generation/capabilities", "")
	if capabilities.Code != http.StatusOK || !strings.Contains(capabilities.Body.String(), `"type":"integer"`) {
		t.Fatalf("capabilities status=%d body=%s", capabilities.Code, capabilities.Body.String())
	}
	requestBody := `{"task":"speech","recipe":"` + recipeID.String() + `","input":{"text":"hello","seed":17}}`
	accepted := serveTestRequest(handler, http.MethodPost, "/generation/run", requestBody)
	requireStatus(t, accepted, http.StatusAccepted)
	var submission workflowResponse
	testcheck.NoError(t, json.Unmarshal(accepted.Body.Bytes(), &submission))
	waited := serveTestRequest(handler, http.MethodGet, "/operations/wait?id="+submission.Operation.String(), "")
	requireStatus(t, waited, http.StatusOK)
	var status operation.Status
	testcheck.NoError(t, json.Unmarshal(waited.Body.Bytes(), &status))
	if status.State != operation.StateCompleted || status.Run == nil || *status.Run != runID {
		t.Fatalf("operation = %+v", status)
	}
	generator.mu.Lock()
	input := generator.request
	generator.mu.Unlock()
	if input.Text != "hello" || input.Seed == nil || *input.Seed != 17 {
		t.Fatalf("executor input = %+v", input)
	}
	unavailable := serveTestRequest(handler, http.MethodGet, "/training/capabilities", "")
	if unavailable.Code != http.StatusNotImplemented || !strings.Contains(unavailable.Body.String(), "training workspace is unavailable") {
		t.Fatalf("unavailable workspace status=%d body=%s", unavailable.Code, unavailable.Body.String())
	}
}

func TestWorkflowSubmissionDoesNotReplayCompletedOperation(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "workflow recovery recipe")
	generator := &generationWorkspaceGenerator{
		fakeGenerator: &fakeGenerator{}, repository: store,
		run: testutil.ArtifactID(t, artifact.KindRun, "workflow recovery run"),
		capability: WorkflowCapability{
			Task: recipe.TaskGeneration, Recipe: recipeID,
			Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.generate"}}},
			Controls: []workflowControl{{Name: "text", Type: workflowControlText, Required: true}},
		},
	}
	handler := testcheck.Must(New(Config{Repository: store, Workflows: generator}, generator))(t)
	t.Cleanup(func() { _ = handler.Close() })
	run := func() workflowResponse {
		body := testcheck.Must(json.Marshal(workflowRequest{
			Task: recipe.TaskGeneration, Recipe: recipeID,
			Input: json.RawMessage(`{"text":"run"}`),
		}))(t)
		response := serveTestRequest(handler, http.MethodPost, "/generation/run", string(body))
		requireStatus(t, response, http.StatusAccepted)
		var submission workflowResponse
		testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &submission))
		waited := serveTestRequest(handler, http.MethodGet, "/operations/wait?id="+submission.Operation.String(), "")
		requireStatus(t, waited, http.StatusOK)
		return submission
	}
	first := run()
	second := run()
	generator.mu.Lock()
	executions := generator.executions
	generator.mu.Unlock()
	if second.Operation == first.Operation || executions != 2 {
		t.Fatalf("second operation=%s first=%s executions=%d", second.Operation, first.Operation, executions)
	}
}

type mcpWorkspace struct {
	*generationWorkspaceGenerator
	listed  []WorkflowCapability
	started chan artifact.ID
	output  artifact.ID
}

func (w *mcpWorkspace) WorkflowCapabilities(_ context.Context, kind WorkflowKind) ([]WorkflowCapability, error) {
	if kind != workflowGeneration {
		return nil, nil
	}
	return w.listed, nil
}

func (w *mcpWorkspace) ExecuteWorkflow(ctx context.Context, kind WorkflowKind, c WorkflowCapability, raw json.RawMessage, reporter operation.Reporter) (operation.Completion, error) {
	if w.started != nil {
		w.started <- reporter.OperationID()
		<-ctx.Done()
		return operation.Completion{}, ctx.Err()
	}
	done, err := w.generationWorkspaceGenerator.ExecuteWorkflow(ctx, kind, c, raw, reporter)
	done.Outputs = []artifact.ID{w.output}
	return done, err
}

func TestCapabilityMCPUsesGenerationAdmission(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	w := &mcpWorkspace{generationWorkspaceGenerator: &generationWorkspaceGenerator{
		fakeGenerator: &fakeGenerator{}, repository: store, run: testutil.ArtifactID(t, artifact.KindRun, "mcp"),
	}, output: testutil.ArtifactID(t, artifact.KindOutput, "spoken")}
	for _, task := range []recipe.Task{recipe.TaskSpeech, recipe.TaskTranscription, recipe.TaskActivityDetection, recipe.TaskImageGen,
		recipe.TaskVideoGen, recipe.TaskVQA, recipe.TaskImageEmbedding, recipe.TaskForecast, recipe.TaskTabular, recipe.TaskGeneration} {
		w.listed = append(w.listed, WorkflowCapability{Task: task, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, string(task)),
			Stages: []recipe.Stage{{Node: recipe.Node{ID: "fixture"}}},
			Controls: []workflowControl{{Name: "text", Type: workflowControlText, Required: true}, {Name: "seed", Type: workflowControlInteger, Default: 17},
				{Name: "clip", Type: workflowControlArtifact, Media: "audio"}},
		})
	}
	h := testcheck.Must(New(Config{Repository: store, Workflows: w, APIKey: testAPIKey}, w.fakeGenerator))(t)
	t.Cleanup(func() { _ = h.Close() })
	post := func(ctx context.Context, token, message string) *httptest.ResponseRecorder {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/mcp", strings.NewReader(message))
		req.Header.Set("Authorization", token)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}
	send := func(message string, code int) string {
		t.Helper()
		rec := post(t.Context(), testBearerToken, message)
		requireStatus(t, rec, code)
		return rec.Body.String()
	}
	const list = `{"jsonrpc":"2.0","id":1,"method":"tools/list"}`
	requireStatus(t, serveTestRequest(&Handler{}, http.MethodPost, "/mcp", list), http.StatusForbidden)
	for _, token := range []string{"", "Bearer wrong"} {
		requireStatus(t, post(t.Context(), token, list), http.StatusUnauthorized)
	}
	send(`{"jsonrpc":"2.0","method":"notifications/initialized"}`, http.StatusAccepted)
	send("{", http.StatusBadRequest)
	send(strings.Repeat(" ", maxRequestBytes)+list, http.StatusBadRequest)
	send(`{"jsonrpc":"2.0","id":1,"method":"ping","method":"tools/list"}`, http.StatusBadRequest)
	for message, want := range map[string]string{
		`{"jsonrpc":"2.0","id":"init","method":"initialize","params":{"protocolVersion":"2025-06-18"}}`: `"protocolVersion":"2025-06-18"`,
		`{"id":1,"method":"tools/list"}`: `"code":-32600`,
		`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"speech","arguments":[]}}`: `"code":-32602`,
		`{"jsonrpc":"2.0","id":1,"method":"other"}`:                                                `"code":-32601`,
	} {
		if got := send(message, http.StatusOK); !strings.Contains(got, want) {
			t.Errorf("%s answered %s", message, got)
		}
	}
	listTools := func() []string {
		t.Helper()
		var names []string
		for _, tool := range listedMCPTools(t, h) {
			if tool.InputSchema.Properties["seed"].Type != "integer" || !slices.Equal(tool.InputSchema.Required, []string{"text"}) {
				t.Fatalf("tool schema = %+v", tool)
			}
			names = append(names, tool.Name)
		}
		return names
	}
	names := listTools()
	if len(names) != 9 {
		t.Fatalf("tools = %v", names)
	}
	for i, c := range w.listed[:9] {
		if !strings.HasPrefix(names[i], string(c.Task)+"_") {
			t.Errorf("%s tool is %s", c.Task, names[i])
		}
	}
	call := func(input string) string {
		return `{"jsonrpc":"2.0","id":"call","method":"tools/call","params":{"name":"` + names[0] + `","arguments":` + input + `}}`
	}
	const input = `{"text":"hello"}`
	requireStatus(t, post(t.Context(), "", call(input)), http.StatusUnauthorized)
	for _, bad := range []string{`{}`, `{"text":"x","extra":true}`, `{"text":"x","seed":"wrong"}`, `{"text":"x","clip":"` + w.output.String() + `"}`} {
		if got := send(call(bad), http.StatusOK); !strings.Contains(got, `"isError":true`) {
			t.Errorf("accepted %s: %s", bad, got)
		}
	}
	speech := w.listed[0]
	w.listed[0].Refusal = "disabled"
	if got := listTools(); len(got) != 8 || slices.Contains(got, names[0]) {
		t.Fatalf("disabled speech listed: %v", got)
	}
	if got := send(call(input), http.StatusOK); !strings.Contains(got, `"code":-32602`) {
		t.Fatalf("stale tool executed: %s", got)
	}
	w.listed[0] = speech
	w.listed[0].Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "replacement")
	if got := send(call(input), http.StatusOK); !strings.Contains(got, `"code":-32602`) {
		t.Fatalf("replacement executed: %s", got)
	}
	w.listed[0] = speech
	var reply struct {
		Result struct {
			Content []struct{ Text string }
			IsError bool
		}
	}
	if got := send(call(input), http.StatusOK); !strings.Contains(got, `"isError":true`) || !strings.Contains(got, "store does not hold") {
		t.Fatalf("missing output: %s", got)
	}
	_, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/mcp/output", Artifacts: []artifact.Descriptor{{ID: w.output}}})
	testcheck.NoError(t, err)
	got := send(call(input), http.StatusOK)
	testcheck.NoError(t, json.Unmarshal([]byte(got), &reply))
	if reply.Result.IsError || len(reply.Result.Content) != 1 {
		t.Fatal(got)
	}
	var status operation.Status
	testcheck.NoError(t, json.Unmarshal([]byte(reply.Result.Content[0].Text), &status))
	if !status.ID.Valid() || status.Recipe != speech.Recipe || status.State != operation.StateCompleted || status.Run == nil || *status.Run != w.run || !slices.Equal(status.Outputs, []artifact.ID{w.output}) || w.executions != 2 || w.request.Seed == nil || *w.request.Seed != 17 {
		t.Fatalf("operation %+v after %d executions of %+v", status, w.executions, w.request)
	}
	w.started = make(chan artifact.ID, 1)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan *httptest.ResponseRecorder, 1)
	go func() { done <- post(ctx, testBearerToken, call(input)) }()
	select {
	case answer := <-done:
		t.Fatalf("ended before execution: %s", answer.Body)
	case id := <-w.started:
		cancel()
		if answer := <-done; !strings.Contains(answer.Body.String(), `"isError":true`) {
			t.Fatal(answer.Body)
		}
		if status := testcheck.Must(h.operations.Wait(t.Context(), id))(t); status.State != operation.StateCancelled {
			t.Fatalf("disconnect left %+v", status)
		}
	}
}

type listedMCPTool struct {
	Name, Description string
	InputSchema       struct {
		Properties map[string]struct{ Type string }
		Required   []string
	}
}

func listedMCPTools(t *testing.T, h *Handler) []listedMCPTool {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/list"}`))
	req.Header.Set("Authorization", testBearerToken)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	requireStatus(t, rec, http.StatusOK)
	var reply struct {
		Result struct{ Tools []listedMCPTool }
	}
	testcheck.NoError(t, json.Unmarshal(rec.Body.Bytes(), &reply))
	if reply.Result.Tools == nil {
		t.Fatalf("expected a tools list: %s", rec.Body)
	}
	return reply.Result.Tools
}
