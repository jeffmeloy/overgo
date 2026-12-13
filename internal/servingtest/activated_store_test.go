// Package servingtest_test holds the checks of servingtest's helpers that a store of a test's own needs the intake for
// (servingtest/activated), which servingtest cannot import.
package servingtest_test

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAnActivatedStoreServesFromTheModelsOwnFiles holds activated.Root and Inference to activating a model of the data
// root it reads from in a store of the test's own (store-pins/activated-store): the intake's inference candidate is the
// model's active recipe, the model resolves through that activation rather than a derivation, its file is recorded where
// it lies, and nothing is made under the data root it reads from. Tests had served models over the live store's
// activations.
func TestAnActivatedStoreServesFromTheModelsOwnFiles(t *testing.T) {
	live, store := overgodbtest.DataRoot(t)
	testcheck.NoError(t, store.Close())
	base := filepath.Dir(live.Store)
	t.Setenv(dataroot.Env, base)
	modelPath := filepath.Join(live.Models, "tiny.gguf")
	testcheck.NoError(t, os.WriteFile(modelPath, testcheck.Must(os.ReadFile(testutil.HermeticLlamaGGUF(t, 32)))(t), 0o600))
	before := testcheck.Tree(t, base)
	_, activatedStore := activated.Root(t)
	activation := activated.Inference(t, activatedStore, modelPath, "", "")
	model := activation.Inference.Inventory.Manifest.ID
	record, found, err := modelrecipe.ActiveRecord(t.Context(), activatedStore, model, recipe.TaskInference)
	if err != nil || !found || record.Definition.ID != activation.Inference.Definition.ID {
		t.Fatalf("the active inference recipe of %s is %+v (found %t, %v); want the intake's candidate %s", model, record.Definition.ID, found, err, activation.Inference.Definition.ID)
	}
	loaded := testcheck.Must(modelrecipe.ResolveActiveGGUF(t.Context(), activatedStore, modelPath, nil))(t)
	_, derived := loaded.Derived()
	testcheck.NoError(t, loaded.Close())
	if derived {
		t.Fatal("the model resolved by a derivation, not through its activation")
	}
	located := testcheck.Must(activatedStore.Locations(t.Context(), activation.Inference.Inventory.Locations[0].Artifact))(t)
	if !slices.ContainsFunc(located, func(location artifact.Location) bool { return location.Value == modelPath }) {
		t.Fatalf("the model is recorded at %+v; want it where it lies, %s", located, modelPath)
	}
	if after := testcheck.Tree(t, base); !slices.Equal(after, before) {
		t.Fatalf("activating made %v under the data root it reads from, which held %v", after, before)
	}
}
