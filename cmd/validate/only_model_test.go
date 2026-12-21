package main

import (
	"io"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestOneModelsCellsAreMeasuredAlone holds validate -run -model to the named model's cells: its serving cell and its
// benchmark stay, in the buckets the plan put them in, another model's cells and every lane go, and a name no cell
// answers to is refused rather than measuring nothing. With -validation it holds to the named model's cells of that
// validation, the one cell a timing decline is read from, and checks validation-only selection too.
func TestOneModelsCellsAreMeasuredAlone(t *testing.T) {
	t.Parallel()
	cell := func(name, validation string) ModelValidation {
		return ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, name), ModelName: name + ".gguf", Location: "C:/models/" + name + ".gguf",
			Kind: recipe.TaskInference, Modality: "text", Validation: validation,
			Recipe: testutil.ArtifactID(t, artifact.KindRecipe, name),
		}
	}
	plan := SelectValidation(Inputs{Registered: []ModelValidation{
		cell("Qwen3.5-9B", servingValidation), cell("Qwen3.5-9B", "mmlu-pro"),
		cell("Bonsai-27B", servingValidation), cell("Bonsai-27B", "mmlu-pro"), cell("Bonsai-27B", "bbh"),
	}})
	fixtureRoot := selectionRoot(t)
	plan.Suites = testcheck.Must(cycleSuites(t.Context(), fixtureRoot))(t)
	declined := testutil.ArtifactID(t, artifact.KindModel, "Qwen3.5-9B")
	named := func(cell ModelValidation) bool { return cell.Model == declined }
	only := testcheck.Must(plan.OnlyModel("Qwen3.5-9B", named))(t)
	if len(only.Suites) != 0 {
		t.Errorf("one model's measurement runs %d lanes, want none", len(only.Suites))
	}
	measured := map[string]int{}
	for _, bucket := range [][]Selected{only.Run, only.Background, only.OperatorOwned} {
		for _, sel := range bucket {
			measured[sel.ModelName]++
		}
	}
	if len(measured) != 1 || measured["Qwen3.5-9B.gguf"] != 2 {
		t.Errorf("one model's measurement holds %v, want Qwen3.5-9B.gguf's two cells alone", measured)
	}
	if len(only.Run)+len(only.Background) != 2 || len(plan.Run)+len(plan.Background) != 5 {
		t.Errorf("the plan's cells moved: %d of %d kept", len(only.Run)+len(only.Background), len(plan.Run)+len(plan.Background))
	}
	if _, err := plan.OnlyModel("Carbon-500M", func(ModelValidation) bool { return false }); err == nil || !strings.Contains(err.Error(), "Carbon-500M") {
		t.Errorf("a name no cell answers to gave %v, want a refusal naming it", err)
	}

	// The command takes -model beside -run, or alone for the plan, and reaches the selection: a store that holds no
	// cell of the model refuses it by name.
	roots := dataroot.ForBase(t.TempDir())
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	served := testcheck.Must(modelNamed(t.Context(), store, "Bonsai-27B.gguf", servingValidation))(t)
	testcheck.NoError(t, store.Close())
	one := testcheck.Must(plan.OnlyModel("Bonsai-27B serving", served))(t)
	if kept := append(append(one.Run, one.Background...), one.OperatorOwned...); len(kept) != 1 || kept[0].ModelName != "Bonsai-27B.gguf" || kept[0].Validation != servingValidation {
		t.Errorf("one validation of one model kept %v, want its serving cell alone", kept)
	}
	if err := runArgsIn(t.Context(), roots, []string{"-root", fixtureRoot, "-model", "Carbon-500M"}, io.Discard); err == nil || !strings.Contains(err.Error(), "no cell of the plan is that model's") {
		t.Errorf("validate -model on a store without the model gave %v, want the selection's refusal", err)
	}
	if err := runArgsIn(t.Context(), roots, []string{"-root", fixtureRoot, "-validation", servingValidation}, io.Discard); err == nil || !strings.Contains(err.Error(), "no cell of the plan has those validations") {
		t.Errorf("-validation on an empty store gave %v, want no-cell refusal", err)
	}
}

// TestTargetedRunsLeavePendingModelsAlone catches work done before cell selection.
// The pending model's invalid GGUF makes admission observable without starting a producer.
func TestTargetedRunsLeavePendingModelsAlone(t *testing.T) {
	// Serial: onboarding reads OVERGO_DATA_ROOT and a run sets GOFLAGS for its builds.
	base := t.TempDir()
	t.Setenv(dataroot.Env, base)
	t.Setenv("GOFLAGS", "-trimpath")
	t.Setenv("NV_VIDEO_EFFECTS_PATH", "")
	roots := dataroot.ForBase(base)
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	testcheck.WriteTextFile(t, roots.Models, "pending.gguf", "incomplete")
	model := creditModel(t, store, filepath.Join(roots.Models, "pending.gguf"))
	id := testutil.ArtifactID(t, artifact.KindRecipe, "pending")
	testutil.PublishArtifact(t, store, id)
	testcheck.NoError(t, modelrecipe.MarkTrained(t.Context(), store, recipe.Definition{ID: id, Model: model, Task: recipe.TaskInference}))
	testcheck.NoError(t, store.Close())

	root := selectionRoot(t)
	for _, args := range [][]string{
		{"-run", "-model", "other"},
		{"-trained", "-model", "other"},
		{"-run", "-cells", "-validation", servingValidation},
		{"-run", "-model", "other", "-validation", servingValidation},
	} {
		var output strings.Builder
		err := runArgsIn(t.Context(), roots, append([]string{"-root", root}, args...), &output)
		if err == nil || !strings.Contains(err.Error(), "no cell of the plan") || strings.Contains(output.String(), "pending.gguf") {
			t.Errorf("%v printed %q and returned %v, want only a no-cell refusal", args, output.String(), err)
		}
	}
	for _, args := range [][]string{{"-run", "-cells"}, {"-trained"}} {
		var output strings.Builder
		err := runArgsIn(t.Context(), roots, append([]string{"-root", root}, args...), &output)
		if err != nil || !strings.Contains(output.String(), "pending.gguf") || strings.Contains(output.String(), "onboard:") {
			t.Errorf("%v printed %q and returned %v, want the pending model named without onboarding", args, output.String(), err)
		}
	}
}

// selectionRoot supplies the oracle and suites the command binds before selection.
func selectionRoot(t *testing.T) string {
	t.Helper()
	root, _ := fixtureRepository(t)
	testcheck.WriteTextFile(t, root, protocolOracle, "fixture\n")
	testcheck.WriteTextFile(t, root, e4bProtocol, "fixture\n")
	for _, suite := range projectionSuites {
		testcheck.WriteTextFile(t, root, suite, "{}\n")
	}
	return root
}
