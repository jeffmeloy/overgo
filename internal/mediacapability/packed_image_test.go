package mediacapability

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/latentimage"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestFlux2KleinComponentRolesAndProfile(t *testing.T) {
	roots, store := overgodbtest.DataRoot(t)
	ctx, root := t.Context(), filepath.Join(roots.Models, "packed")
	text := filepath.Join(root, "Qwen3-4B-Q8_0.gguf")
	transformer := filepath.Join(root, "flux-2-klein-4b-Q8_0.gguf")
	vae := filepath.Join(root, "split_files", "vae", "flux2-vae.safetensors")
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(vae), 0o700))
	testcheck.NoError(t, safetensors.Save(vae, map[string][]float32{
		"bn.running_mean": make([]float32, 128), "bn.running_var": make([]float32, 128), "shared": {1},
	}, map[string][]int{"bn.running_mean": {128}, "bn.running_var": {128}, "shared": {1}}, nil))
	write := func(path, name string, width uint64, storage gguf.DType, metadata ...gguf.Metadata) {
		t.Helper()
		testcheck.NoError(t, gguf.WriteFileExclusive(path, metadata, []gguf.TensorData{
			{Name: name, Type: storage, Shape: []uint64{width, 1}, Data: bytes.NewReader(make([]byte, 4*width))},
			{Name: "shared", Type: gguf.DTypeF32, Shape: []uint64{1}, Data: bytes.NewReader(make([]byte, 4))},
		}, gguf.WriteOptions{}))
	}
	const projection = "double_blocks.0.img_attn.qkv.weight"
	write(transformer, projection, 3072, gguf.DTypeQ8_0)
	write(text, "token_embd.weight", 2560, gguf.DTypeQ8_0, gguf.StringMetadata("general.architecture", "qwen3"))
	resolve := Catalog()[recipe.TaskImageGen].Resolve
	source := testcheck.Must(resolve(ctx, root, nil))(t)
	inventory := source.Inventory
	if inventory.TensorInventory.Format != modelartifact.TensorFormatMixed || len(source.Manifests) != 3 {
		t.Fatalf("mixed inventory = %+v", inventory)
	}
	fact, found := inventory.TensorInventory.Tensor("text_encoder/weights/token_embd.weight")
	if !found || fact.Storage != "q8_0" || fact.Bytes != 2560/32*34 || !slices.Equal(fact.Shape, []uint64{2560, 1}) {
		t.Fatalf("Q8_0 embedding lost its GGUF row layout: %+v", fact)
	}
	model, definition, err := PrepareSource(ctx, store, recipe.TaskImageGen, source)
	testcheck.NoError(t, err)
	content := testcheck.Must(definition.ArtifactContent())(t)
	parsed := testcheck.Must(recipe.ParseDefinition(content.Data))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(parsed))(t)
	profileID, _ := parsed.PrimaryDependency(recipe.DependencyProfile)
	profile := testcheck.Must(latentimage.ReadProfile(ctx, store, profileID))(t)
	// The profile pin covers the complete typed recipe, including the pad ID,
	// capture layers, precision, scheduler coefficients and VAE normalization.
	const pin = "651c5c60ab1eca5d67e78215d9259a7f8d0ec52e313c993008df91109d63cb90"
	if base, _ := parsed.PrimaryDependency(recipe.DependencyModel); base != model || program.Definition().ID != definition.ID ||
		profile.ID.DigestHex() != pin || profile.Classes.TextEncoder != "qwen3" || profile.Classes.Scheduler != "Flux2Scheduler" ||
		profile.Sampling.DefaultSteps != 4 || profile.Prompt.Prefix != "<|im_start|>user\n" {
		t.Fatalf("compiled recipe %v, profile %+v", parsed, profile)
	}
	stages := program.Stages()
	for i, role := range []string{"text_encoder", "transformer", "vae"} {
		slot := uint32(i + 1)
		group := source.Manifests[i]
		name := role + "/weights"
		component, ok := parsed.Dependency(recipe.DependencyModel, slot)
		if !ok || component != group.ID || len(group.Components) != 1 || group.Components[0].Name != name ||
			group.Components[0].Ordinal != 0 || inventory.Manifest.Components[i].Artifact != group.Components[0].Artifact || stages[i].Node.ModelSlot != slot {
			t.Fatalf("slot %d: %v, group %+v", slot, parsed, group)
		}
		if fact, ok := inventory.TensorInventory.Tensor(name + "/shared"); !ok || fact.Storage != "f32" || fact.Bytes != 4 || !slices.Equal(fact.Shape, []uint64{1}) {
			t.Fatalf("%s colliding tensor = %+v", role, fact)
		}
	}
	selection := modelrecipe.GenerationSourceProfile{Prepare: modelrecipe.ModuleLatentImagePrepare}
	members := slices.Clone(inventory.Manifest.Components)
	slices.Reverse(members)
	inventory.Manifest.Components = members
	bindings, _, err := latentImageComponentBindings(selection, inventory)
	testcheck.NoError(t, err)
	again := testcheck.Must(modelrecipe.GenerationDefinitionWithComponents(selection.Prepare, model, profileID, bindings))(t)
	if again.ID != definition.ID {
		t.Fatal("shuffling components changed the recipe")
	}
	duplicate := members[0]
	duplicate.Name = "vae/second"
	duplicate.Ordinal = 3
	for _, bad := range [][]artifact.Component{members[1:], append(slices.Clone(members), duplicate)} {
		inventory.Manifest.Components = bad
		if _, _, err := latentImageComponentBindings(selection, inventory); err == nil {
			t.Fatalf("accepted missing or duplicate component role: %v", bad)
		}
	}
	reject := func(reason string) {
		t.Helper()
		if _, err := resolve(ctx, root, nil); err == nil {
			t.Fatalf("accepted %s", reason)
		}
	}
	testcheck.NoError(t, os.Remove(transformer))
	reject("absent transformer")
	write(transformer, projection, 3072, gguf.DTypeF32)
	reject("wrong transformer precision")
	testcheck.NoError(t, os.Remove(transformer))
	write(transformer, projection, 2560, gguf.DTypeQ8_0)
	reject("wrong transformer width")
	testcheck.NoError(t, os.WriteFile(transformer, testcheck.Must(os.ReadFile(text))(t), 0o600))
	reject("encoder in transformer slot")
	testcheck.NoError(t, os.WriteFile(transformer, []byte("GGUF"), 0o600))
	reject("truncated GGUF")
	testcheck.NoError(t, os.Remove(transformer))
	write(transformer, projection, 3072, gguf.DTypeQ8_0)
	testcheck.NoError(t, os.Remove(text))
	write(text, "token_embd.weight", 2560, gguf.DTypeQ8_0, gguf.StringMetadata("general.architecture", "other"))
	reject("wrong encoder architecture")
	testcheck.NoError(t, os.Remove(text))
	write(text, "token_embd.weight", 2560, gguf.DTypeQ8_0, gguf.StringMetadata("general.architecture", "qwen3"))
	testcheck.NoError(t, safetensors.Save(vae, map[string][]float32{
		"bn.running_mean": {1}, "bn.running_var": {1},
	}, map[string][]int{"bn.running_mean": {1}, "bn.running_var": {1}}, nil))
	reject("incompatible packed latent width")
	testcheck.NoError(t, os.WriteFile(vae, []byte("bad"), 0o600))
	reject("truncated safetensors")
}
