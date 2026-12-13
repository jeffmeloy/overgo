// Package activated makes a store of a test's own in which a model, and the projector served with it, or a generation
// model are activated from their own files as a store that registered and validated them holds them: the store a test
// serves a model over or renders into in place of the live store's activation (store-pins/activated-store). It lies apart from servingtest because the
// intake it prepares candidates through links the inference package, whose own tests use servingtest.
package activated

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/mediacapability"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// Activation is what Store activated: the intake's inference candidate for the model, and its projection candidate
// where a projector was named.
type Activation struct {
	Inference  modelintake.Candidate
	Projection *modelintake.ProjectionCandidate
}

// Store makes a data root of the test's own reading the live one's files (overgodbtest.ScratchDataRoot) and activates in
// its store the model at modelPath, and the projector at projectorPath where one is named, from their own files: the
// architecture profiles, the model config the checkpoint directory configSource declares where one is named
// (servingtest.RecordModelConfig), the intake's inference candidate under the residency the library's registration
// gives (recipe.ResidencyHybridNative), and its projection candidate, each registered and taken through the fixture's
// validation, evidence and activation lifecycle (modelrecipetest.ActivateCandidate). The model is recorded where it
// lies.
func Store(t testing.TB, modelPath, projectorPath, configSource string) (dataroot.Roots, *overgodb.Store, Activation) {
	t.Helper()
	ctx := t.Context()
	live := testcheck.Must(dataroot.Resolve())(t)
	roots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(live.Store))
	testcheck.Must(modelrecipetest.PublishArchitectureProfileCatalog(ctx, store))(t)
	inference := testcheck.Must(modelintake.PrepareInferenceCandidate(ctx, store, modelPath, modelintake.SessionOverride{}, recipe.ResidencyHybridNative))(t)
	if configSource != "" {
		servingtest.RecordModelConfig(t, store, inference.Inventory, configSource)
	}
	testcheck.NoError(t, modelintake.RegisterCandidate(ctx, store, inference))
	testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "activated/inference", inference.Definition))
	activation := Activation{Inference: inference}
	if projectorPath != "" {
		projection := testcheck.Must(modelintake.PrepareProjectionCandidate(ctx, store, modelPath, projectorPath))(t)
		testcheck.NoError(t, modelintake.RegisterProjectionCandidate(ctx, store, projection))
		testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "activated/projection", projection.Definition))
		activation.Projection = &projection
	}
	return roots, store, activation
}

// Generation makes a data root of the test's own reading the live one's files (overgodbtest.ScratchDataRoot) and
// activates in its store the generation model at path for task, from its own files: the facts and the candidate the
// library's registration publishes for it (mediacapability.Prepare), its activation verified on request, kept as the
// verification run's input as a verification keeps the request it ran (capabilityruntime.RequestContent). A render draws
// from that request where it had drawn from the live store's activation (store-pins/render-request).
func Generation(t testing.TB, path string, task recipe.Task, request map[string]any) (dataroot.Roots, *overgodb.Store, recipe.Definition) {
	t.Helper()
	ctx := t.Context()
	live := testcheck.Must(dataroot.Resolve())(t)
	roots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(live.Store))
	_, definition, err := mediacapability.Prepare(ctx, store, path, task, mediacapability.Catalog()[task])
	testcheck.NoError(t, err)
	_, _, err = modelrecipe.PublishCandidate(ctx, store, "activated/generation/candidate", definition)
	testcheck.NoError(t, err)
	kept := testcheck.Must(capabilityruntime.RequestContent(string(task), request))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "activated/generation/request", Contents: []artifact.Content{kept}}))(t)
	testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "activated/generation", definition, kept.Descriptor.ID))
	return roots, store, definition
}
