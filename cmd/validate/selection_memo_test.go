package main

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestTheSelectionKeepsTheIdentitiesItHashed holds validate's selection to keeping, in the store's digest memo, the
// identity of each registered weights file it hashed, so the next selection claims the file from its stat: the memo was
// loaded and never kept, and every validate read the registered Safetensors weights again, a dry selection 89.6 GB in
// two minutes and a measurement's preflight 610 GB (catalog-memo, 2026-12-09).
func TestTheSelectionKeepsTheIdentitiesItHashed(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	ctx := t.Context()
	root := filepath.Join(roots.Models, "Un-0")
	config, weights := filepath.Join(root, "config.json"), filepath.Join(root, "model.safetensors")
	testcheck.NoError(t, os.MkdirAll(root, 0o755))
	testcheck.NoError(t, os.WriteFile(config, []byte(`{"model_type":"un0"}`), 0o600))
	testcheck.NoError(t, safetensors.Save(weights, map[string][]float32{"w": {1}}, map[string][]int{"w": {1}}, nil))
	inventory := testcheck.Must(modelartifact.FromFiles(t.Context(), root, []modelartifact.FileSpec{
		{Path: config, Name: "config", Role: artifact.ComponentConfig},
		{Path: weights, Name: "weights", Role: artifact.ComponentWeights},
	}, nil))(t)
	batch := testcheck.Must(inventory.Batch("fixture/model/un0"))(t)
	testcheck.NoError(t, modelrecipe.PublishFacts(ctx, store, batch))
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskGeneration, inventory.Manifest.ID))(t)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "fixture/activation/un0", definition))
	testcheck.Must(registeredCells(ctx, store))(t)
	if _, _, claimed := discovery.LoadMemo(ctx, store).Claim(weights); !claimed {
		t.Fatal("the selection hashed the registered weights and kept nothing: the next selection reads them again")
	}
}
