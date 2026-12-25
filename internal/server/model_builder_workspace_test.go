package server

import (
	"encoding/json"
	"math"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/scratchmodel"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestModelBuilderWorkspaceUsesSharedCampaign(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	ctx := t.Context()
	if _, err := scratchmodel.PublishDerivationProfileCatalog(ctx, store); err != nil {
		t.Fatal(err)
	}
	workspace := testcheck.Must(NewModelBuilderWorkspace(ctx, store))(t)
	capabilities, err := workspace.WorkflowCapabilities(ctx, workflowModelBuild)
	if err != nil || len(capabilities) != 1 {
		t.Fatalf("capabilities=%+v err=%v", capabilities, err)
	}
	input := testcheck.Must(json.Marshal(modelBuildInput{Corpus: "abcd\nbcda\ncdab\ndabc", Seed: 1, Steps: 1}))(t)
	completion := testcheck.Must(workspace.ExecuteWorkflow(ctx, workflowModelBuild,
		capabilities[0], input, testReporter{id: testutil.ArtifactID(t, artifact.KindEvidence, "model-builder-operation")}))(t)
	if completion.Run.Kind() != artifact.KindRun || len(completion.Outputs) != 5 {
		t.Fatalf("completion=%+v", completion)
	}
	// A cancelled build ends cancelled, long before its steps are done, and its status names a run that a reader can open.
	handler := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, &fakeGenerator{}))(t)
	t.Cleanup(func() { testcheck.NoError(t, handler.Close()) })
	endless := testcheck.Must(json.Marshal(modelBuildInput{Corpus: "abcd\nbcda\ncdab\ndabc", Seed: 1, Steps: math.MaxInt32}))(t)
	id := testcheck.Must(handler.submitWorkflow(ctx, workflowModelBuild, capabilities[0], endless, nil))(t)
	if !handler.operations.Cancel(id) {
		t.Fatal("the build could not be cancelled")
	}
	status := testcheck.Must(handler.operations.Wait(ctx, id))(t)
	if status.State != operation.StateCancelled || status.Run == nil {
		t.Fatalf("the cancelled build = %+v, want it cancelled with its run", status)
	}
	if run, err := runrecord.RequireRun(ctx, store, *status.Run); err != nil || run.Outcome != runrecord.OutcomeCancelled || run.Recipe != capabilities[0].Recipe {
		t.Fatalf("the store holds the run the cancelled build names as %+v, %v", run, err)
	}
}
