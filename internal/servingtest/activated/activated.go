// Package activated makes a store of a test's own in which models are activated from their own files as a store that
// registered and validated them holds them: the store a test serves a model over or renders into in place of the live
// store's activations (store-pins/activated-store). It lies apart from servingtest because the intake it prepares
// candidates through links the inference package, whose own tests use servingtest.
package activated

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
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

// Root makes a data root of the test's own reading the live one's files (overgodbtest.ScratchDataRoot): the store
// Inference and Capability activate models in, which a registration gives the architecture profile it names.
func Root(t testing.TB) (dataroot.Roots, *overgodb.Store) {
	t.Helper()
	roots, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(testcheck.Must(dataroot.Resolve())(t).Store))
	return roots, store
}

// Inference activates in store the model at modelPath, and the projector at projectorPath where one is named, from their
// own files: the model config the checkpoint directory configSource declares where one is named
// (servingtest.RecordModelConfig), the intake's inference candidate under the residency the library's registration gives
// (recipe.ResidencyHybridNative), and its projection candidate, each registered and taken through the fixture's
// validation, evidence and activation lifecycle (modelrecipetest.ActivateCandidate). The model is recorded where it lies.
func Inference(t testing.TB, store *overgodb.Store, modelPath, projectorPath, configSource string) Activation {
	t.Helper()
	ctx := t.Context()
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	inference := testcheck.Must(modelintake.PrepareInferenceCandidate(ctx, store, modelPath, modelintake.SessionOverride{}, recipe.ResidencyHybridNative, memo.Claim))(t)
	testcheck.NoError(t, discovery.RememberInventory(ctx, store, inference.Inventory))
	if configSource != "" {
		servingtest.RecordModelConfig(t, store, inference.Inventory, configSource)
	}
	testcheck.NoError(t, modelintake.RegisterCandidate(ctx, store, inference))
	testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "activated/"+inference.Definition.ID.String(), inference.Definition))
	activation := Activation{Inference: inference}
	if projectorPath != "" {
		modelMemo := discovery.LoadMemo(ctx, store)
		projection := testcheck.Must(modelintake.PrepareProjectionCandidate(ctx, store, modelPath, projectorPath, func(path string) (artifact.ID, uint64, bool) {
			if id, size, ok := memo.Claim(path); ok {
				return id, size, true
			}
			return modelMemo.Claim(path)
		}))(t)
		testcheck.NoError(t, discovery.RememberInventory(ctx, store, projection.Projector))
		testcheck.NoError(t, modelintake.RegisterProjectionCandidate(ctx, store, projection))
		testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "activated/"+projection.Definition.ID.String(), projection.Definition))
		activation.Projection = &projection
	}
	return activation
}

// Capability activates in store the model at path for task, from its own files: the facts and the candidate the
// library's registration publishes for it (mediacapability.Prepare), its activation verified on evidence where any is
// given, as a render's on the request it draws from (capabilityruntime.RequestContent, store-pins/render-request).
func Capability(t testing.TB, store *overgodb.Store, path string, task recipe.Task, evidence ...artifact.ID) recipe.Definition {
	t.Helper()
	ctx := t.Context()
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	source := testcheck.Must(mediacapability.Catalog()[task].Resolve(ctx, path, memo.Identify))(t)
	_, definition, err := mediacapability.PrepareSource(ctx, store, task, source)
	testcheck.NoError(t, err)
	testcheck.NoError(t, discovery.RememberInventory(ctx, store, source.Inventory))
	for _, related := range source.Related {
		testcheck.NoError(t, discovery.RememberInventory(ctx, store, related))
	}
	_, _, err = modelrecipe.PublishCandidate(ctx, store, "activated/"+definition.ID.String()+"/candidate", definition)
	testcheck.NoError(t, err)
	testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "activated/"+definition.ID.String(), definition, evidence...))
	return definition
}
