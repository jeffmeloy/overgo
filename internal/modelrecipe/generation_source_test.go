package modelrecipe

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/hfrepo"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestResolveGenerationSource(t *testing.T) {
	tests := []struct {
		identity hfrepo.Identity
		task     recipe.Task
		prepare  recipe.ModuleID
	}{
		{hfrepo.Identity{ModelType: "neo_chat", Architectures: []string{"NEOChatModel"}}, recipe.TaskImageGen, ModuleRoutedImagePrepare},
		{hfrepo.Identity{Pipeline: "Krea2Pipeline"}, recipe.TaskImageGen, ModuleLatentImagePrepare},
		{hfrepo.Identity{Pipeline: "MOSSImagePipeline"}, recipe.TaskImageGen, ModuleLatentImagePrepare},
		{hfrepo.Identity{ModelType: "uvit"}, recipe.TaskImageGen, ModuleDiffusionImagePrepare},
		{hfrepo.Identity{ModelType: "un0"}, recipe.TaskImageGen, ModuleOscillatorImagePrepare},
		{hfrepo.Identity{ModelType: "un0"}, recipe.TaskVideoGen, ModuleOscillatorVideoPrepare},
	}
	for _, test := range tests {
		profile := testcheck.Must(ResolveGenerationSource(test.task, test.identity))(t)
		if profile.Prepare != test.prepare {
			t.Fatalf("prepare=%q want %q", profile.Prepare, test.prepare)
		}
		modelID := testutil.ArtifactID(t, artifact.KindModel, string(test.prepare))
		profileID := testutil.ArtifactID(t, artifact.KindProfile, string(test.prepare))
		if profile.Profile == "" {
			profileID = artifact.ID{}
		}
		definition := testcheck.Must(GenerationDefinition(profile.Prepare, modelID, profileID))(t)
		if definition.Task != test.task || !slices.ContainsFunc(definition.Nodes, func(node recipe.Node) bool {
			return node.Module == test.prepare
		}) {
			t.Fatalf("definition task=%q nodes=%v", definition.Task, definition.Nodes)
		}
	}
}

func TestResolveGenerationSourceRejectsUnknownIdentity(t *testing.T) {
	if _, err := ResolveGenerationSource(recipe.TaskImageGen, hfrepo.Identity{ModelType: "unknown"}); err == nil {
		t.Fatal("expected unknown source rejection")
	}
}

func TestResolveGenerationSourceInfersTask(t *testing.T) {
	for _, pipeline := range []string{"MOSSImagePipeline", "Krea2Pipeline"} {
		profile, err := ResolveGenerationSource("", hfrepo.Identity{Pipeline: pipeline})
		if err != nil || profile.Task != recipe.TaskImageGen {
			t.Fatal(pipeline, profile, err)
		}
	}
	if _, err := ResolveGenerationSource("", hfrepo.Identity{ModelType: "un0"}); err == nil || errors.Is(err, ErrGenerationSourceAbsent) {
		t.Fatal("ambiguous image/video source was not refused", err)
	}
	if _, err := ResolveGenerationSource("", hfrepo.Identity{ModelType: "unknown"}); !errors.Is(err, ErrGenerationSourceAbsent) {
		t.Fatal("unknown source lacks typed absence", err)
	}
}

func TestACEStepRecipeAndInventory(t *testing.T) {
	t.Parallel()
	profile := testcheck.Must(ResolveGenerationSource("", hfrepo.Identity{ModelType: "acestep", Architectures: []string{"AceStepConditionGenerationModel"}}))(t)
	if profile.Prepare != ModuleACEStepPlan || profile.Task != recipe.TaskAudioGeneration {
		t.Fatal("wrong source", profile)
	}
	var pin hfrepo.SourceReceipt
	testcheck.NoError(t, strictjson.DecodeBytes(aceStepSource, &pin))
	if pin.Source != "ACE-Music/Ace-Step1.5" || pin.Revision != "19671f406d603126926c1b7e2adc169acbcade22" || len(pin.Files) != 24 {
		t.Fatal("unexpected ACE-Step release")
	}
	// Exercise the same inventory builder on a tiny local snapshot.
	// Identical config and vocabulary bytes must survive canonical role
	// ordering and shared content IDs without conflating the two paths.
	root := t.TempDir()
	for i, f := range pin.Files {
		if !artifact.ValidHexDigest(f.SHA256) || f.Bytes <= 0 {
			t.Fatal("invalid source pin", f)
		}
		name := filepath.Join(root, f.Path)
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(name), 0700))
		if filepath.Ext(name) == ".safetensors" {
			testcheck.NoError(t, safetensors.Save(name, map[string][]float32{"weight": {float32(i)}}, map[string][]int{"weight": {1}}, nil))
		} else if filepath.Ext(name) == ".pt" {
			testcheck.NoError(t, os.WriteFile(name, testutil.TorchTensor(t, "", "\x00\x00\x80\x3f"), 0600))
		} else {
			testcheck.WriteTextFile(t, root, f.Path, filepath.Base(name))
		}
		data := testcheck.Must(os.ReadFile(name))(t)
		pin.Files[i].SHA256 = artifact.SHA256Hex(data)
		pin.Files[i].Bytes = int64(len(data))
	}
	inv := testcheck.Must(readACEStepFiles(t.Context(), root, nil, pin))(t)
	fact, ok := inv.TensorInventory.Tensor("acestep-v15-turbo/silence_latent.pt/tensor")
	if !ok || fact.Storage != "f32" || fact.Bytes != 4 || !slices.Equal(fact.Shape, []uint64{1}) {
		t.Fatalf("missing standalone silence input: %+v", fact)
	}
	if _, err := ACEStepInventory(t.Context(), root, nil); err == nil {
		t.Fatal("fixture passed for the real release")
	}
	for i, part := range inv.Manifest.Components {
		inv.Manifest.Components[i].Artifact = testutil.ArtifactID(t, artifact.KindFile, "incompatible")
		if checkACEStepFiles(pin, inv) == nil {
			t.Fatalf("accepted changed %s", part.Name)
		}
		inv.Manifest.Components[i] = part
	}
	silence := filepath.Join(root, "acestep-v15-turbo", "silence_latent.pt")
	testcheck.NoError(t, os.Remove(silence))
	if _, err := readACEStepFiles(t.Context(), root, nil, pin); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("missing silence companion: %v", err)
	}
	model := inv.Manifest.ID
	var stages []ComponentBinding
	for _, node := range []recipe.NodeID{"plan", "encode", "denoise", "decode"} {
		stages = append(stages, ComponentBinding{Node: node, Model: testutil.ArtifactID(t, artifact.KindModel, string(node))})
	}
	def := testcheck.Must(GenerationDefinitionWithComponents(profile.Prepare, model, artifact.ID{}, stages))(t)
	testcheck.Must(CompileCapability(def))(t)
	if len(def.Nodes) != len(stages) || len(def.Dependencies) != 1+len(stages) || def.Outputs[0].Data != recipe.DataGeneratedAudio {
		t.Fatalf("incomplete topology %+v", def)
	}
	for _, n := range def.Nodes {
		if n.ModelSlot == 0 || stages[n.ModelSlot-1].Node != n.ID || n.Session != recipe.SessionCapacity {
			t.Fatalf("wrong component slot %+v", n)
		}
	}
	if _, err := GenerationDefinitionWithComponents(profile.Prepare, model, artifact.ID{}, stages[:3]); err == nil {
		t.Fatal("accepted missing decoder")
	}
}
