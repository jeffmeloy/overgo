package main

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/workflowruntime"
)

type mediaCompositionBundle struct {
	Version             uint16        `json:"version"`
	Source              string        `json:"source_base"`
	Protocol            artifact.ID   `json:"protocol"`
	Acquisition         artifact.ID   `json:"native_acquisition"`
	Harness             artifact.ID   `json:"harness"`
	NativeTest          artifact.ID   `json:"native_test"`
	OwnerTest           artifact.ID   `json:"owner_test"`
	ScopeEvidence       artifact.ID   `json:"scope_evidence"`
	Failed              []artifact.ID `json:"failed_attempts"`
	RetainedRun         artifact.ID   `json:"retained_run"`
	RetainedAcquisition artifact.ID   `json:"retained_acquisition"`
	Cells               []struct {
		Model       artifact.ID `json:"model"`
		Recipe      artifact.ID `json:"recipe"`
		Task        recipe.Task `json:"task"`
		Disposition string      `json:"disposition"`
	} `json:"cells"`
	Components []struct {
		Node      recipe.NodeID `json:"node"`
		Directory string        `json:"directory"`
		Model     artifact.ID   `json:"model"`
		Members   int           `json:"members"`
	} `json:"components"`
	Scope string `json:"scope"`
}

// TestImageVideoCompositionAcceptance holds the frozen composition bundle (docs/image_video_composition.json) to its
// identity and to the image/video inventory, a cell for each of the inventory's in its order, one of them the native
// component chain, and that chain (fixtures/validate/image_video_composition.json) to the code that builds and runs it:
// with each of the bundle's stages bound to the component its directory holds, the latent-image generation definition
// is the definition the chain's activation ran under, and its compiled program runs those stages in their order, each
// against its component.
func TestImageVideoCompositionAcceptance(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	var bundle mediaCompositionBundle
	path := filepath.Join(root, "docs/image_video_composition.json")
	testcheck.NoError(t, jsonfile.DecodeStrict(path, &bundle))
	raw := testcheck.Must(os.ReadFile(path))(t)
	testcheck.NoError(t, checkMediaProtocolIdentity(raw, imageVideoCompositionSHA256))
	if bundle.Version != artifact.InitialDocumentVersion || bundle.Source == "" || bundle.Scope == "" || len(bundle.Failed) == 0 {
		t.Fatal("incomplete composition bundle")
	}
	var inventory imageVideoInventory
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, "docs/image_video_inventory.json"), &inventory))
	if len(bundle.Cells) != len(inventory.Cells) {
		t.Fatal("composition scope omits inventory cells")
	}
	chains := 0
	for index, cell := range inventory.Cells {
		entry := bundle.Cells[index]
		if entry.Model != cell.Model || entry.Recipe != cell.Recipe || entry.Task != cell.Task {
			t.Fatal("scope differs from inventory")
		}
		switch entry.Disposition {
		case "native-component-chain":
			chains++
		case "single-model-native":
		default:
			t.Fatalf("cell %d is %q, which is no composition disposition", index, entry.Disposition)
		}
	}
	var fixture struct {
		validateFixture
		Model      artifact.ID `json:"model"`
		Profile    artifact.ID `json:"profile"`
		Components []struct {
			Node      recipe.NodeID `json:"node"`
			Directory string        `json:"directory"`
			Model     artifact.ID   `json:"model"`
		} `json:"components"`
		Definition recipe.Definition `json:"definition"`
	}
	readValidateFixture(t, "fixtures/validate/image_video_composition.json", "overgo/image-video-composition/v1", &fixture)
	if chains != 1 || len(bundle.Components) == 0 || len(fixture.Components) != len(bundle.Components) {
		t.Fatal("required native component chain missing")
	}
	var bindings []modelrecipe.ComponentBinding
	for index, component := range fixture.Components {
		if declared := bundle.Components[index]; component.Node != declared.Node || component.Directory != declared.Directory {
			t.Fatalf("the chain binds %s to %s where the bundle binds %s to %s", component.Node, component.Directory, declared.Node, declared.Directory)
		}
		bindings = append(bindings, modelrecipe.ComponentBinding{Node: component.Node, Model: component.Model})
	}
	written := fixture.Definition
	recorded := testcheck.Must(recipe.NewDefinitionWithDependencies(written.Task, written.Dependencies, written.Nodes, written.Edges, written.Inputs, written.Outputs))(t)
	rebuilt, err := modelrecipe.GenerationDefinitionWithComponents(modelrecipe.ModuleLatentImagePrepare, fixture.Model, fixture.Profile, bindings)
	if err != nil || rebuilt.ID != recorded.ID {
		t.Fatal("typed ports, stage binding or profile differ from native chain", err)
	}
	program := testcheck.Must(modelrecipe.CompileCapability(rebuilt))(t)
	workflow := testcheck.Must(workflowruntime.NewForProgram(overgodbtest.Open(t, t.TempDir()), program))(t)
	stages := program.Stages()
	if len(stages) != len(bindings) {
		t.Fatal("unexpected conversion stage")
	}
	for index, stage := range stages {
		if stage.Node.ID != bindings[index].Node || workflow.ModuleModel(stage.Module.ID, fixture.Model) != bindings[index].Model {
			t.Fatal("compiled execution order or component selection changed")
		}
	}
}
