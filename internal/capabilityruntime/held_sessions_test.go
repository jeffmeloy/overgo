package capabilityruntime

import (
	"context"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

// TestASessionServesTheNextRequestLoaded holds a request-scoped session to one load across its model's requests: a
// session whose request ends is kept, the next requests lease it without loading, it closes once when the director
// gives its idle sessions back, and a request after that loads it again.
func TestASessionServesTheNextRequestLoaded(t *testing.T) {
	t.Parallel()
	director := testcheck.Must(NewComponentSessionDirector[countedModel]("test", "host", 1))(t)
	component := modelrecipe.ComponentSession{
		Identity: testutil.ArtifactID(t, artifact.KindProfile, "picture-resources"),
		Node:     "stage", Module: "test.stage",
		Model: testutil.ArtifactID(t, artifact.KindModel, "picture"), Session: recipe.SessionRequest,
	}
	var closed atomic.Int32
	loads := 0
	load := func(context.Context) (countedModel, error) {
		loads++
		return countedModel{&closed}, nil
	}
	request := func() {
		lease := testcheck.Must(director.LeaseComponent(t.Context(), component, load))(t)
		testcheck.NoError(t, lease.Release())
	}
	for range 3 {
		request()
	}
	if loads != 1 || closed.Load() != 0 {
		t.Fatalf("three requests made %d loads and %d closes, want one load and no close", loads, closed.Load())
	}
	if released := testcheck.Must(director.releaseIdle(t.Context()))(t); released != 1 || closed.Load() != 1 {
		t.Fatalf("giving the idle sessions back closed %d of them (%d closes), want the one", released, closed.Load())
	}
	request()
	if loads != 2 {
		t.Fatalf("a request after the session was given back made %d loads in all, want it loaded again", loads)
	}
	testcheck.NoError(t, director.Close())
}

// TestASessionAboutToLoadReleasesTheIdleOnes verifies that a model about to load takes the card back from the sessions
// requests left loaded, of any director of the process. It runs alone, since the release is the process's.
func TestASessionAboutToLoadReleasesTheIdleOnes(t *testing.T) {
	components := testcheck.Must(NewComponentSessionDirector[countedModel]("idle", "host", 1))(t)
	var idleClosed atomic.Int32
	component := modelrecipe.ComponentSession{
		Identity: testutil.ArtifactID(t, artifact.KindProfile, "idle-resources"),
		Node:     "stage", Module: "test.stage",
		Model: testutil.ArtifactID(t, artifact.KindModel, "idle"), Session: recipe.SessionRequest,
	}
	lease := testcheck.Must(components.LeaseComponent(t.Context(), component, func(context.Context) (countedModel, error) {
		return countedModel{&idleClosed}, nil
	}))(t)
	testcheck.NoError(t, lease.Release())
	if idleClosed.Load() != 0 {
		t.Fatal("the request's session closed as its request ended, want it kept")
	}

	store, _, program := capabilityFixture(t, "release-before-load")
	var modelClosed atomic.Int32
	director := testcheck.Must(NewModelSessionDirector[scalarRequest, countedModel, int](
		"scalar", "host", 1,
		func(scalarRequest) error { return nil },
		func(context.Context, artifact.Repository, string, recipe.Program, scalarRequest) (countedModel, error) {
			return countedModel{&modelClosed}, nil
		},
		func(context.Context, countedModel, scalarRequest) error { return nil },
		func(runtime *workflowruntime.Runtime, bound artifact.ID, _ countedModel) error {
			return workflowruntime.RegisterJSONStage[scalarRequest, int](
				runtime, scalarModule, bound, artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "test.concurrent-scalar-output.v1"},
				func(request scalarRequest) (int, error) { return request.Value, nil },
			)
		},
	))(t)
	execution := modelrecipetest.CandidateExecution(t, store, program)
	testcheck.Must(director.Executor()(t.Context(), store, "model", execution, `{"value":2}`))(t)
	if idleClosed.Load() != 1 {
		t.Fatalf("a model loaded beside an idle session, which closed %d times, want once before the load", idleClosed.Load())
	}
	testcheck.NoError(t, director.Close())
	testcheck.NoError(t, components.Close())
}
