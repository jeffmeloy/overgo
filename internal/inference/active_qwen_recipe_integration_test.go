//go:build modeltest

package inference

import (
	"testing"

	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

func TestActiveRecipeQwen35Open(t *testing.T) {
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, modeltest.GGUF(t, "qwen35"),
		recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHybridNative))(t)
	identity := testcheck.Must(loaded.Identity())(t)
	definition := testcheck.Must(modelrecipe.InferenceWithModelDefinition(
		identity.Model, identity.Profile, identity.Definition, recipe.PlacementHybrid,
		modelrecipe.DecodeSessionCapacity, recipe.ResidencyHybridNative,
	))(t)
	runner, err := OpenWithProgram(t.Context(), &loaded, OpenOptions{})
	if err != nil {
		_ = loaded.Close()
		t.Fatal(err)
	}
	if runner.program.Identity.Recipe != definition.ID || runner.spec.Architecture != "qwen35" {
		_ = runner.Close()
		t.Fatalf("resolved Qwen3.5 program = %+v", runner.program.Identity)
	}
	dense, recurrent := false, false
	for index := range runner.program.Model.LayerCount() {
		layer, layerErr := runner.program.Model.Layer(uint32(index))
		if layerErr != nil {
			t.Fatal(layerErr)
		}
		dense = dense || !layer.Recurrent
		recurrent = recurrent || layer.Recurrent
	}
	if !dense || !recurrent {
		_ = runner.Close()
		t.Fatal("Qwen3.5 layer program lacks dense/recurrent coverage")
	}
	if state := runner.ModelState(); state.Verification == modelrecipe.StateNotVerified || state.Verification == modelrecipe.StateBroken {
		_ = runner.Close()
		t.Fatalf("Qwen3.5 state = %+v", state)
	}
	testcheck.NoError(t, runner.Close())
}
