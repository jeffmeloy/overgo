package server

import (
	"bytes"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

func testAudioTranscriptionsLifecycle(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	candidate := publishTranscriptionFixture(t, store, "../speechrecognition/testdata/encoder.json")
	policy := TranscriptionPolicy{Recipe: candidate.Definition.ID, MemoryBytes: 1 << 20, Inspection: candidate.Policy}
	if workspace, err := NewTranscriptionWorkspace(t.Context(), store, policy, transcriptionHTTPCommit); err == nil || workspace != nil {
		t.Fatalf("unverified candidate served: workspace=%v err=%v", workspace, err)
	}
	fixture := newTranscriptionHTTPFixture(t, nil)
	if tools := listedMCPTools(t, fixture.handler); len(tools) != 1 || !strings.HasPrefix(tools[0].Name, "transcription_") {
		t.Fatalf("active transcriber tools: %+v", tools)
	}
	writer := overgodbtest.Create(t, fixture.storePath)
	definition := fixture.workspace.program.Definition()
	failed := testcheck.Must(runrecord.NewGateRecord(definition.ID, fixture.workspace.environment, transcriptionHTTPCommit,
		runrecord.OutcomeFailed, "fixture-retirement", 1, []runrecord.GateStep{{Name: "fixture-retirement",
			Phase: runrecord.PhaseValidate, Outcome: runrecord.StepFailed, DurationNS: 1}}))(t)
	batch := testcheck.Must(failed.Batch("transcription/fixture-retirement"))(t)
	if _, err := artifact.CommitBatch(t.Context(), writer, batch); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, modelrecipe.RetireActiveCapability(t.Context(), writer, definition,
		modelrecipe.Verification{Gate: failed.Result.ID, Run: failed.Run.ID}, "synthetic fixture retirement, not model-quality evidence"))
	if tools := listedMCPTools(t, fixture.handler); len(tools) != 0 {
		t.Fatalf("retired transcriber tools: %+v", tools)
	}
	if err := fixture.workspace.checkActivation(t.Context()); err == nil {
		t.Fatal("stream admission ignored retirement committed by another store handle")
	}
	response := httptest.NewRecorder()
	fixture.handler.ServeHTTP(response, fixture.request(t, fixture.wave, nil))
	statuses := fixture.handler.operations.List()
	if response.Code != http.StatusInternalServerError || len(statuses) != 1 || statuses[0].State != operation.StateFailed || statuses[0].Run == nil || len(statuses[0].Outputs) != 0 {
		t.Fatalf("retired recipe executed: HTTP=%d operations=%+v", response.Code, statuses)
	}
	testcheck.NoError(t, fixture.workspace.Close())
	var zero TranscriptionWorkspace
	testcheck.NoError(t, zero.Close())
	if capabilities, err := zero.WorkflowCapabilities(t.Context(), workflowGeneration); err != nil || len(capabilities) != 0 {
		t.Fatalf("zero capabilities=%+v err=%v", capabilities, err)
	}
	if _, err := zero.ExecuteWorkflow(t.Context(), workflowGeneration, WorkflowCapability{Task: recipe.TaskTranscription, Recipe: definition.ID}, nil, nil); err == nil {
		t.Fatal("zero workspace accepted execution")
	}
}

func testAudioTranscriptionsMultipart(t *testing.T) {
	t.Parallel()
	fixture := newTranscriptionHTTPFixture(t, nil)
	for _, name := range []string{"file", "model", "response_format", "stream"} {
		t.Run("duplicate-"+name, func(t *testing.T) {
			var body bytes.Buffer
			writer := multipart.NewWriter(&body)
			values := map[string]string{"model": fixture.workspace.policy.Recipe.String(), "response_format": "json", "stream": "false"}
			for _, field := range []string{"file", "model", "response_format", "stream", name} {
				if field == "file" {
					part := testcheck.Must(writer.CreateFormFile(field, "clip.wav"))(t)
					if _, err := part.Write(fixture.wave); err != nil {
						t.Fatal(err)
					}
				} else if err := writer.WriteField(field, values[field]); err != nil {
					t.Fatal(err)
				}
			}
			testcheck.NoError(t, writer.Close())
			request := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
			request.Header.Set("Content-Type", writer.FormDataContentType())
			request.Header.Set("Authorization", "Bearer "+testAPIKey)
			response := httptest.NewRecorder()
			fixture.handler.ServeHTTP(response, request)
			requireStatus(t, response, http.StatusBadRequest)
		})
	}
	request := fixture.request(t, fixture.wave, nil)
	request.Header.Set("Content-Type", "multipart/form-data; boundary=incorrect")
	response := httptest.NewRecorder()
	fixture.handler.ServeHTTP(response, request)
	if response.Code != http.StatusBadRequest || len(fixture.handler.operations.List()) != 0 {
		t.Fatalf("malformed multipart executed: %d %s", response.Code, response.Body)
	}
}
