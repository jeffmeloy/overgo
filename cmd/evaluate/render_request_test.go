package main

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestRenderReadsItsRequestApartFromItsStore holds the request a render draws from (verifiedTemplate) to
// the one its model's activation was verified on, kept as the verification run's input, in a store of the test's own:
// the render tests activate their student so, on a request that states only a caption, where they had drawn from the
// live store's activation (store-pins/render-request); an activation whose verification kept no request gives none.
func TestRenderReadsItsRequestApartFromItsStore(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	for _, kept := range []bool{true, false} {
		store, model, _ := publishedCapability(t, nil, false)
		definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorVideoPrepare, model.ID, artifact.ID{}))(t)
		_, _, err := modelrecipe.PublishCandidate(ctx, store, "render-request/candidate", definition)
		testcheck.NoError(t, err)
		var evidence []artifact.ID
		if kept {
			request := testcheck.Must(capabilityruntime.RequestContent(string(recipe.TaskVideoGen), map[string]any{"prompt": "a fox", "frames": 5}))(t)
			testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "render-request/request", Contents: []artifact.Content{request}}))(t)
			evidence = append(evidence, request.Descriptor.ID)
		}
		testcheck.NoError(t, modelrecipetest.ActivateCandidate(ctx, store, "render-request", definition, evidence...))
		selected := testcheck.Must(modelrecipe.ResolveActiveExecution(ctx, store, model.ID, recipe.TaskVideoGen, modelrecipe.SessionWarm))(t)
		template, err := verifiedTemplate(ctx, store, selected.Activation)
		switch {
		case kept && (err != nil || template["prompt"] != "a fox" || template["frames"] != float64(5)):
			t.Fatalf("the render draws from %v (%v); want the request the activation was verified on", template, err)
		case !kept && err == nil:
			t.Fatalf("an activation whose verification kept no request gave a render %v", template)
		}
	}
}
