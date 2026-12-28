package server

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/export"
	"overgo/internal/gguf"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/quant"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

// ggufTensorValues decodes one tensor of a GGUF file.
func ggufTensorValues(t *testing.T, path, name string) []float32 {
	t.Helper()
	file := testcheck.Must(gguf.Open(path))(t)
	defer file.Close()
	index := slices.IndexFunc(file.Tensors, func(info gguf.TensorInfo) bool { return info.Name == name })
	if index < 0 {
		t.Fatalf("%s holds no tensor %q", path, name)
	}
	info := file.Tensors[index]
	raw := make([]byte, info.Size)
	testcheck.NoError(t, file.ReadTensorData(info, raw))
	elements := testcheck.Must(info.ElementCount())(t)
	values := testcheck.Must(quant.Dequantize(info.Type, raw, elements))(t)
	return values
}

// writeTunedGGUF writes a fine-tuned copy of base, named tuned.gguf in a
// directory of its own under modelsDir, with every weight shift higher.
func writeTunedGGUF(t *testing.T, modelsDir, base string, shift float32) string {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(modelsDir, 0o755))
	dir := testcheck.Must(os.MkdirTemp(modelsDir, "tuned-*"))(t)
	tuned := filepath.Join(dir, "tuned.gguf")
	source := testcheck.Must(gguf.Open(base))(t)
	destination := testcheck.Must(os.Create(tuned))(t)
	testcheck.NoError(t, source.RewriteTo(destination, gguf.DTypeF32, func(_ gguf.TensorInfo, values []float32) error {
		for index := range values {
			values[index] += shift
		}
		return nil
	}))
	testcheck.NoError(t, errors.Join(source.Close(), destination.Close()))
	return tuned
}

// mergeFixture catalogues the hermetic model and a fine-tuned model sharing
// its tensor inventory with every weight one higher.
func mergeFixture(t *testing.T, store *overgodb.Store) (base, tuned string) {
	t.Helper()
	modelsDir := store.DataRoots().Models
	base = stageHermeticGGUF(t, modelsDir, 64)
	tuned = writeTunedGGUF(t, modelsDir, base, 1)
	for _, path := range []string{base, tuned} {
		testcheck.NoError(t, servingtest.PublishActiveGGUFWithPolicy(t.Context(), store, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHostReference))
	}
	return base, tuned
}

// TestModelBuilderMergeRun: Model Builder offers a merge onto each catalogued
// GGUF model with the others as the fine-tuned choice, beside the adapter
// fold with its refusal; a merge writes base + scale * (fine-tuned - base) as
// an F32 GGUF under the output and records a run with both models in and the
// merged file out at its location; an unknown fine-tuned model, an existing
// output and the adapter fold are refused.
func TestModelBuilderMergeRun(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	base, tuned := mergeFixture(t, store)
	root := roots.Checkpoints
	workspace := NewGGUFWorkspace(store, root, 64, GGUFWriters{Types: export.GGUFTypes(), Export: export.GGUF, Merge: export.MergeGGUF}, "")
	capabilities, err := workspace.WorkflowCapabilities(ctx, workflowModelBuild)
	if err != nil || len(capabilities) != 3 {
		t.Fatalf("model builder capabilities = %+v, %v", capabilities, err)
	}
	merge := capabilities[slices.IndexFunc(capabilities, func(capability WorkflowCapability) bool { return capability.Name == "hermetic.gguf" })]
	fold := capabilities[len(capabilities)-1]
	if merge.Task != recipe.TaskMerge || !slices.Equal(merge.Controls[0].Choices, []string{"tuned.gguf"}) || fold.Refusal == "" {
		t.Fatalf("merge = %+v fold = %+v", merge, fold)
	}
	execute := func(capability WorkflowCapability, input string) (runrecord.Run, error) {
		t.Helper()
		completion, err := workspace.ExecuteWorkflow(ctx, workflowModelBuild, capability, json.RawMessage(input), &recordingReporter{})
		if err != nil {
			return runrecord.Run{}, err
		}
		return runrecord.RequireRun(ctx, store, completion.Run)
	}
	tunedModel := testcheck.Must(workspace.fineTuned(ctx, "tuned.gguf"))(t).Model
	run, err := execute(merge, `{"fine_tuned":"tuned.gguf","scale":0.5,"output":"merged"}`)
	if err != nil || len(run.Inputs) != 2 || !slices.Contains(run.Inputs, merge.Model) || !slices.Contains(run.Inputs, tunedModel) || len(run.Outputs) != 1 {
		t.Fatalf("merge run = %+v, %v", run, err)
	}
	merged := filepath.Join(root, "merged", "hermetic.merged.gguf")
	baseValues, tunedValues, mergedValues := ggufTensorValues(t, base, "output.weight"), ggufTensorValues(t, tuned, "output.weight"), ggufTensorValues(t, merged, "output.weight")
	for index := range baseValues {
		want := baseValues[index] + 0.5*(tunedValues[index]-baseValues[index])
		if math.Abs(float64(mergedValues[index]-want)) > 1e-6 {
			t.Fatalf("merged output.weight[%d] = %v, want %v", index, mergedValues[index], want)
		}
	}
	locations, err := store.Locations(ctx, run.Outputs[0])
	if err != nil || !slices.ContainsFunc(locations, func(location artifact.Location) bool {
		return location.Kind == artifact.LocationDirectory && location.Value == filepath.Dir(merged)
	}) {
		t.Fatalf("merged locations = %+v, %v", locations, err)
	}
	if _, err := execute(merge, `{"fine_tuned":"absent.gguf","scale":1,"output":"other"}`); err == nil || !strings.Contains(err.Error(), `0 catalogued models are named "absent.gguf"`) {
		t.Fatalf("an unknown fine-tuned model: %v", err)
	}
	if _, err := execute(merge, `{"fine_tuned":"tuned.gguf","scale":1,"output":"merged"}`); err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatalf("an existing output: %v", err)
	}
	if _, err := execute(fold, `{}`); err == nil || !strings.Contains(err.Error(), "no implementation yet") {
		t.Fatalf("the adapter fold: %v", err)
	}
}

// TestModelBuilderTellsModelsOfOneFileNameApart holds the fine-tuned choice to
// the names a person tells models apart by: two catalogued files of one name
// are two choices, each with the folders that tell them apart, and a merge by
// either choice takes that file, not the other.
func TestModelBuilderTellsModelsOfOneFileNameApart(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	base := stageHermeticGGUF(t, roots.Models, 64)
	first, second := writeTunedGGUF(t, roots.Models, base, 1), writeTunedGGUF(t, roots.Models, base, 2)
	for _, path := range []string{base, first, second} {
		testcheck.NoError(t, servingtest.PublishActiveGGUFWithPolicy(ctx, store, path, recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHostReference))
	}
	workspace := NewGGUFWorkspace(store, roots.Checkpoints, 64, GGUFWriters{Types: export.GGUFTypes(), Export: export.GGUF, Merge: export.MergeGGUF}, "")
	capabilities, err := workspace.WorkflowCapabilities(ctx, workflowModelBuild)
	testcheck.NoError(t, err)
	merge := capabilities[slices.IndexFunc(capabilities, func(capability WorkflowCapability) bool { return capability.Name == "hermetic.gguf" })]
	choices := merge.Controls[0].Choices
	if len(choices) != 2 || choices[0] == choices[1] || !strings.HasSuffix(choices[0], "/tuned.gguf") || !strings.HasSuffix(choices[1], "/tuned.gguf") {
		t.Fatalf("two files of one name are offered as %v", choices)
	}
	if _, err := workspace.fineTuned(ctx, "tuned.gguf"); err == nil {
		t.Fatal("the bare file name chose one of two files")
	}
	var inputs []artifact.ID
	for _, choice := range choices {
		completion, err := workspace.ExecuteWorkflow(ctx, workflowModelBuild, merge,
			json.RawMessage(`{"fine_tuned":"`+choice+`","scale":0.5,"output":"merged-`+strings.ReplaceAll(choice, "/", "-")+`"}`), &recordingReporter{})
		if err != nil {
			t.Fatalf("merge by %s: %v", choice, err)
		}
		run, err := runrecord.RequireRun(ctx, store, completion.Run)
		selected := testcheck.Must(workspace.fineTuned(ctx, choice))(t).Model
		if err != nil || len(run.Inputs) != 2 || !slices.Contains(run.Inputs, merge.Model) || !slices.Contains(run.Inputs, selected) {
			t.Fatalf("run = %+v, %v", run, err)
		}
		inputs = append(inputs, selected)
	}
	if inputs[0] == inputs[1] {
		t.Fatalf("both choices merged the same model %s", inputs[0])
	}
	// A merge that writes one of its inputs again made nothing new: it says so and leaves no output.
	_, err = workspace.ExecuteWorkflow(ctx, workflowModelBuild, merge, json.RawMessage(`{"fine_tuned":"`+choices[0]+`","scale":1,"output":"same"}`), &recordingReporter{})
	if err == nil || !strings.Contains(err.Error(), "one of the models it was made from") {
		t.Fatalf("a merge at scale 1 = %v", err)
	}
}
