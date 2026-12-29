package server

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestMusicToolFollowsActivation(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	controls, reason := mediacapability.Controls(modelrecipe.ModuleACEStepPlan, "")
	if reason != "" {
		t.Fatal(reason)
	}
	c := WorkflowCapability{
		Name: "Studio", Task: recipe.TaskAudioGeneration, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "studio"),
		Model: testutil.ArtifactID(t, artifact.KindModel, "studio"), Verification: modelrecipe.StateVerified,
		Controls: media.Resolved(controls), Stages: []recipe.Stage{{Node: recipe.Node{ID: "plan", Module: modelrecipe.ModuleACEStepPlan}}},
		Outputs: []recipe.Output{{Name: "audio", Data: recipe.DataGeneratedAudio}},
	}
	c.execution.Activation.Definition = recipe.Definition{ID: c.Recipe, Model: c.Model, Task: c.Task}
	c.execution.Activation.Event.To = recipe.StatusActive
	w := &mcpWorkspace{generationWorkspaceGenerator: &generationWorkspaceGenerator{fakeGenerator: &fakeGenerator{}, repository: store, run: testutil.ArtifactID(t, artifact.KindRun, "song")},
		listed: []WorkflowCapability{c}, output: testutil.ArtifactID(t, artifact.KindOutput, "song")}
	h := testcheck.Must(New(Config{Repository: store, Workflows: w, APIKey: testAPIKey}, w.fakeGenerator))(t)
	t.Cleanup(func() { testcheck.NoError(t, h.Close()) })
	tools := listedMCPTools(t, h)
	if len(tools) != 1 || tools[0].InputSchema.Properties["lyrics"].Type != "string" || tools[0].InputSchema.Properties["duration"].Type != "integer" {
		t.Fatal("music controls unavailable", tools)
	}
	name := tools[0].Name
	hidden := func() {
		t.Helper()
		if len(listedMCPTools(t, h)) != 0 {
			t.Fatal("unavailable music tool advertised")
		}
		if _, err := h.lookupCapabilityTool(ctx, name); err == nil {
			t.Fatal("stale music tool admitted")
		}
		w.listed[0] = c
	}
	w.listed[0].Verification = modelrecipe.StateNotVerified
	hidden()
	w.listed[0].Refusal = "disabled"
	hidden()
	w.listed[0].execution.Activation.Event.To = recipe.StatusValidated
	hidden()
	w.listed[0].execution.Activation.Definition.Model = testutil.ArtifactID(t, artifact.KindModel, "replacement")
	hidden()
	w.listed[0].execution.Activation.Definition.Task = recipe.TaskSpeech
	hidden()
	w.listed[0].Model = artifact.ID{}
	hidden()
	w.listed[0].planOnly = true
	hidden()
	call := testcheck.Must(h.lookupCapabilityTool(ctx, name))(t)
	if _, err := call(json.RawMessage(`{"caption":"Rain","instrumental":true,"duration":30,"lyrics":"words"}`)); err == nil || w.executions != 0 {
		t.Fatal("conflicting fields admitted", err)
	}
	request := json.RawMessage(`{"caption":"Rain","duration":30,"instrumental":true,"seed":17}`)
	if _, err := call(request); err == nil || !strings.Contains(err.Error(), "store does not hold") {
		t.Fatal("missing output", err)
	}
	_, err := store.Commit(ctx, artifact.Batch{Key: "fixture/music/output", Artifacts: []artifact.Descriptor{{ID: w.output}}})
	testcheck.NoError(t, err)
	value := testcheck.Must(call(request))(t)
	status, ok := value.(operation.Status)
	if !ok || !status.ID.Valid() || status.Task != c.Task || status.Recipe != c.Recipe || status.State != operation.StateCompleted || status.Run == nil || *status.Run != w.run || !slices.Equal(status.Outputs, []artifact.ID{w.output}) || w.request.Seed == nil || *w.request.Seed != 17 {
		t.Fatal("music job", value)
	}
	w.started = make(chan artifact.ID, 1)
	child, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := testcheck.Must(h.lookupCapabilityTool(child, name))(t)
	done := make(chan error, 1)
	go func() { _, err := stop(request); done <- err }()
	select {
	case err := <-done:
		t.Fatal("ended before synthesis", err)
	case id := <-w.started:
		cancel()
		if <-done == nil || testcheck.Must(h.operations.Wait(ctx, id))(t).State != operation.StateCancelled {
			t.Fatal("music job survived cancellation")
		}
	}
}
