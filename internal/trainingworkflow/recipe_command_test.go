package trainingworkflow

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestARecipeKeepsTheCommandItsRunWas holds a training run to recording, in the recipe it verifies, the command it was,
// which the recipe's training proof re-runs: each path under the data root spelled as its managed location, so the
// record holds wherever the store is opened (SQA-622). A proof run from the record leaves it as the training run wrote
// it, and so does a run no proof can re-run; a later training run of the recipe records its own. A proof of a recipe
// trained before runs recorded their commands, which keeps none, records the command it ran from without the bounds it
// set itself. The command had been written beside the checkpoint, in the model's folder, which changed what every
// other cell reading that folder consumed (SQA-757).
func TestARecipeKeepsTheCommandItsRunWas(t *testing.T) {
	t.Parallel()
	ctx := atCodeRevision(t.Context(), strings.Repeat("c0", 20), nil)
	roots, store := overgodbtest.DataRoot(t)
	weights := filepath.Join(roots.Models, "bridge", "model.safetensors")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(weights), 0o700))
	testcheck.NoError(t, safetensors.Save(weights, map[string][]float32{"bridge": {1}}, map[string][]int{"bridge": {1}}, nil))
	model := testcheck.Must(identifyAndRecordWeights(ctx, store, weights))(t)
	// verified is the recipe bootstrapped over data, which one session verifies under a context naming run.
	verified := func(data string, run RunCommand) artifact.ID {
		t.Helper()
		recipeID := testcheck.Must(BootstrapRecipe(ctx, store, weights, []byte(data), TokenContract))(t)
		observer := testcheck.Must(NewObserver(store, true))(t)
		testcheck.NoError(t, observer.Admit(ctx, model, recipeID))
		observation := testcheck.Must(observer.Finish(ctx, model, recipeID, nil, 1))(t)
		testcheck.NoError(t, observer.Verify(WithCommand(ctx, func() RunCommand { return run }), recipeID, observation))
		return recipeID
	}
	keeps := func(recipeID artifact.ID, want RecordedCommand, why string) {
		t.Helper()
		got, found, err := RecipeCommand(ctx, store, recipeID)
		if err != nil || !found || got.Route != want.Route || !slices.Equal(got.Args, want.Args) {
			t.Errorf("%s: the recipe keeps %+v (%t, %v); want %+v", why, got, found, err, want)
		}
	}

	out := filepath.Join(roots.Checkpoints, "bridge")
	trained := RecordedCommand{Route: "caption-projector", Args: []string{"-from", weights, "-batch", "8", "-out", out, "-steps", "450"}}
	recipeID := verified("captions", RunCommand{Command: trained, Provable: true})
	keeps(recipeID, trained, "a training run")
	target, _, err := artifact.ResolveAlias(ctx, store, recipeCommandAlias+recipeID.String())
	testcheck.NoError(t, err)
	stored := testcheck.Must(artifact.RequireJSON[RecordedCommand](ctx, store, recipeCommandContract, target))(t)
	if want := []string{"-from", "managed:models/bridge/model.safetensors", "-batch", "8", "-out", "managed:checkpoints/bridge", "-steps", "450"}; !slices.Equal(stored.Args, want) {
		t.Errorf("the store keeps the command as %q; want each path under the data root as its managed location, %q", stored.Args, want)
	}

	proof := RecordedCommand{Route: trained.Route, Args: slices.Concat(trained.Args[:4], []string{"-proof", "-steps", "3", "-out", t.TempDir()})}
	verified("captions", RunCommand{Command: proof, Provable: true, Proof: true})
	keeps(recipeID, trained, "a proof run from the record")
	verified("captions", RunCommand{Command: RecordedCommand{Route: "graft"}})
	keeps(recipeID, trained, "a run no proof can re-run")
	retrained := RecordedCommand{Route: trained.Route, Args: []string{"-from", weights, "-batch", "16", "-out", out}}
	verified("captions", RunCommand{Command: retrained, Provable: true})
	keeps(recipeID, retrained, "a later training run")

	unrecorded := verified("frames", RunCommand{Provable: true, Proof: true, Command: RecordedCommand{Route: "mot", Args: []string{
		"-proof", "-binding", "rxbrain", "-steps", "3", "-out=" + t.TempDir(), "-model", weights,
	}}})
	keeps(unrecorded, RecordedCommand{Route: "mot", Args: []string{"-binding", "rxbrain", "-model", weights}}, "a proof of a recipe that kept none")
}
