package mediacapability

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestLatentImageInventoryAcceptsDiffusersShards(t *testing.T) {
	root := t.TempDir()
	testutil.WriteImageInventoryFixture(t, root)

	inventory := testcheck.Must(modelartifact.FromHFPath(root))(t)
	if got := len(inventory.TensorInventory.Tensors); got != 4 {
		t.Fatalf("tensor facts = %d, want 4", got)
	}
}

func writeInventorySafetensor(t testing.TB, path, tensor string) {
	t.Helper()
	header := testcheck.Must(json.Marshal(map[string]any{
		tensor: map[string]any{"dtype": "U8", "shape": []uint64{1}, "data_offsets": []uint64{0, 1}},
	}))(t)
	data := make([]byte, 8, 9+len(header))
	binary.LittleEndian.PutUint64(data, uint64(len(header)))
	data = append(data, header...)
	data = append(data, 1)
	testcheck.NoError(t, os.WriteFile(path, data, 0o600))
}

func TestTypedImageRecipeSelectsRuntimeWithoutPlacement(t *testing.T) {
	modelID := testutil.ArtifactID(t, artifact.KindModel, "typed-image-runtime")
	profileID := testutil.ArtifactID(t, artifact.KindProfile, "typed-image-profile")
	tests := []struct {
		prepare recipe.ModuleID
		profile artifact.ID
	}{
		{modelrecipe.ModuleLatentImagePrepare, profileID},
		{modelrecipe.ModuleOscillatorImagePrepare, artifact.ID{}},
		{modelrecipe.ModuleRoutedImagePrepare, profileID},
		{modelrecipe.ModuleDiffusionImagePrepare, artifact.ID{}},
	}
	for _, test := range tests {
		definition := testcheck.Must(modelrecipe.GenerationDefinition(test.prepare, modelID, test.profile))(t)
		program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
		if got := program.Stages()[0].Module.ID; got != test.prepare {
			t.Fatalf("operator module=%q, want %q", got, test.prepare)
		}
	}
}

func TestImagePolicyComesFromRecipeProfile(t *testing.T) {
	root := t.TempDir()
	testutil.WriteImageProfileFixture(t, root)
	testutil.WriteImageInventoryFixture(t, root)
	modelID := testutil.ArtifactID(t, artifact.KindModel, "profile-bound-image")
	source := testcheck.Must(imageCapability().Resolve(t.Context(), root, nil))(t)
	definition, facts, err := source.Define(modelID)
	testcheck.NoError(t, err)
	profileID, ok := definition.PrimaryDependency(recipe.DependencyProfile)
	if !ok || len(facts) != 1 || facts[0].Descriptor.ID != profileID {
		t.Fatalf("profile binding = (%s, %v), facts=%+v", profileID, ok, facts)
	}
}

func TestImageCapabilityBindsSenseNovaByArchitecture(t *testing.T) {
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(
		filepath.Join(root, "config.json"),
		[]byte(`{"architectures":["NEOChatModel"],"model_type":"neo_chat"}`),
		0o600,
	))
	writeInventorySafetensor(t, filepath.Join(root, "model.safetensors"), "weight")
	modelID := testutil.ArtifactID(t, artifact.KindModel, "sensenova-image")
	source := testcheck.Must(imageCapability().Resolve(t.Context(), root, nil))(t)
	definition, facts, err := source.Define(modelID)
	testcheck.NoError(t, err)
	profileID, bound := definition.PrimaryDependency(recipe.DependencyFlowProfile)
	if len(facts) != 1 || !bound || facts[0].Descriptor.ID != profileID || definition.Model != modelID {
		t.Fatalf("SenseNova binding model=%s facts=%d", definition.Model, len(facts))
	}
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	if got := program.Stages()[0].Module.ID; got != modelrecipe.ModuleRoutedImagePrepare {
		t.Fatalf("SenseNova operator=%q", got)
	}
}

func TestImagePublicationStreamsEncodedArtifact(t *testing.T) {
	modelID := testutil.ArtifactID(t, artifact.KindModel, "encoded-image-runtime")
	profileID := testutil.ArtifactID(t, artifact.KindProfile, "encoded-image-profile")
	definition := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentImagePrepare, modelID, profileID))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	if program.Stages()[0].Module.ID != modelrecipe.ModuleLatentImagePrepare ||
		len(definition.Outputs) != 1 || definition.Outputs[0].Data != recipe.DataImage {
		t.Fatalf("latent image program=%+v", definition)
	}
	if capability := imageCapability(); capability.Execute == nil {
		t.Fatal("typed image runtime has no executor")
	}
}

// TestCatalogSelectsDiffusionWithoutOtherModels exercises only the diffusion
// module. The landing test reads its actual function coverage.
func TestCatalogSelectsDiffusionWithoutOtherModels(t *testing.T) {
	t.Parallel()
	catalog := Catalog()
	for _, task := range []recipe.Task{recipe.TaskVideoGen, recipe.TaskSpeech, recipe.TaskImageGen, recipe.TaskReconstruction} {
		c := catalog[task]
		if c.Resolve == nil || c.Execute == nil {
			t.Fatalf("missing task %s", task)
		}
	}
	if catalog[recipe.TaskImageGen].ValidationInput == nil || catalog[recipe.TaskImageGen].Preview == nil || catalog[recipe.TaskForecast].Levels == nil {
		t.Fatal("lost metadata")
	}
	model := testutil.ArtifactID(t, artifact.KindModel, "only-diffusion")
	def := testcheck.Must(modelrecipe.GenerationDefinition(modelrecipe.ModuleDiffusionImagePrepare, model, artifact.ID{}))(t)
	program := testcheck.Must(modelrecipe.CompileCapability(def))(t)
	if _, err := catalog[recipe.TaskImageGen].Execute(t.Context(), nil, "", modelrecipe.CapabilityEvidenceSelection{Program: program}, "{"); err == nil {
		t.Fatal("accepted malformed diffusion input")
	}
}

func TestConcurrentCallsShareOneExecutor(t *testing.T) {
	t.Parallel()
	var builds, calls atomic.Int64
	execute := lazyExecutor(func() capabilityruntime.Executor {
		builds.Add(1)
		return func(_ context.Context, _ artifact.Repository, _ string, _ modelrecipe.CapabilityEvidenceSelection, raw string) (any, error) {
			calls.Add(1)
			return raw, nil
		}
	})
	if builds.Load() != 0 {
		t.Fatal("executor built before a request")
	}
	const count = 16
	var requests sync.WaitGroup
	for range count {
		requests.Go(func() {
			got, err := execute(t.Context(), nil, "", modelrecipe.CapabilityEvidenceSelection{}, "request")
			if err != nil || got != "request" {
				t.Errorf("execution = %v, %v", got, err)
			}
		})
	}
	requests.Wait()
	if builds.Load() != 1 || calls.Load() != count {
		t.Fatalf("built %d executors for %d calls, want one for %d", builds.Load(), calls.Load(), count)
	}
}
