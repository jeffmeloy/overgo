package modelrecipe

import (
	"bytes"
	"context"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/representation"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestComponentSessionPlanRepresentationBridge(t *testing.T) {
	sourceModel := testutil.ArtifactID(t, artifact.KindModel, "source-model")
	targetModel := testutil.ArtifactID(t, artifact.KindModel, "target-model")
	sourceContract := testutil.ArtifactID(t, artifact.KindProfile, "source-contract")
	targetContract := testutil.ArtifactID(t, artifact.KindProfile, "target-contract")
	bridge := testutil.ArtifactID(t, artifact.KindAdapter, "representation-bridge")
	compiler := RepresentationBridgeCompiler{
		SourcePlacement: recipe.PlacementHost, TargetPlacement: recipe.PlacementDevice,
		SourceResidency: recipe.ResidencyHostCache, TargetResidency: recipe.ResidencyDeviceNative,
		SourceSession: recipe.SessionCapacity, TargetSession: recipe.SessionRequest,
	}
	definition := testcheck.Must(compiler.Definition(sourceModel, targetModel, sourceContract, targetContract, bridge))(t)
	bindings := []struct {
		role recipe.DependencyRole
		slot uint32
		want artifact.ID
	}{
		{recipe.DependencyModel, sourceModelSlot, sourceModel},
		{recipe.DependencyModel, targetModelSlot, targetModel},
		{recipe.DependencyProfile, sourceModelSlot, sourceContract},
		{recipe.DependencyProfile, targetModelSlot, targetContract},
		{recipe.DependencyAdapter, sourceModelSlot, bridge},
	}
	for _, binding := range bindings {
		got, ok := definition.Dependency(binding.role, binding.slot)
		if !ok || got != binding.want {
			t.Fatalf("dependency %s/%d = %s, %t; want %s", binding.role, binding.slot, got, ok, binding.want)
		}
	}
	program := testcheck.Must(recipe.CompileProgram(definition, catalog()))(t)
	extents := map[artifact.ID]uint64{sourceModel: 13, targetModel: 17}
	resources := testcheck.Must(CompileComponentSessionPlanWithExtents(
		t.Context(), program,
		func(_ context.Context, id artifact.ID) (uint64, error) { return extents[id], nil },
	))(t)
	if len(resources.Components) != len(extents) || resources.ArtifactBytes != 30 {
		t.Fatalf("component resources = %+v", resources)
	}
	source, target := resources.Components[0], resources.Components[1]
	if source.Node != "capture" || source.Model != sourceModel ||
		source.Session != recipe.SessionCapacity || source.Residency != recipe.ResidencyHostCache {
		t.Fatalf("source component = %+v", source)
	}
	if target.Node != "inject" || target.Model != targetModel ||
		target.Session != recipe.SessionRequest || target.Residency != recipe.ResidencyDeviceNative {
		t.Fatalf("target component = %+v", target)
	}
	if !resources.RequestScoped() {
		t.Fatal("target request lifetime was not preserved")
	}
	content := testcheck.Must(definition.ArtifactContent())(t)
	roundTrip := testcheck.Must(recipe.ParseDefinition(content.Data))(t)
	if roundTrip.ID != definition.ID {
		t.Fatalf("recipe identity changed: got %s want %s", roundTrip.ID, definition.ID)
	}
}

// TestCandidateAdmissionRejectsIncompatibleSeamsAndEditSites checks both stored matrix order and graph order.
func TestCandidateAdmissionRejectsIncompatibleSeamsAndEditSites(t *testing.T) {
	t.Parallel()
	id := func(k artifact.Kind, name string) artifact.ID { return testutil.ArtifactID(t, k, name) }
	donorID := id(artifact.KindModelDefinition, "donor")
	donor := testcheck.Must(InferenceWithModelDefinition(id(artifact.KindModel, "text"), id(artifact.KindProfile, "text"), donorID, recipe.PlacementDevice, DecodeSessionCapacity, recipe.ResidencyDeviceNative))(t)
	generator := testcheck.Must(GenerationDefinition(ModuleLatentImagePrepare, id(artifact.KindModel, "image"), id(artifact.KindProfile, "image")))(t)
	nativeID := testcheck.Must(TaskModelDefinitionID(generator))(t)
	source := testcheck.Must(ConditioningContract(donor, donorID, 2, 8))(t)
	target := testcheck.Must(ConditioningContract(generator, nativeID, 3, 8))(t)
	data := make([]byte, 24)
	weight := testcheck.Must(safetensors.NewTensor("in.weight", "BF16", []uint64{4, 3}, bytes.NewReader(data), 0, 24))(t)
	site := testcheck.Must((ConditioningSite{Name: weight.Name, Inputs: 3, Outputs: 4}).Checkpoint(weight))(t)
	testcheck.NoError(t, site.Admit(donor, generator, source, target))
	wrongTap := source
	wrongTap.Producer.Tap = representation.TapEmbeddingOutput
	wrongTap.ID = artifact.ID{}
	wrongTap = testcheck.Must(representation.NewContract(wrongTap))(t)
	for _, c := range []representation.Contract{wrongTap, target, testcheck.Must(ConditioningContract(donor, nativeID, 2, 8))(t), testcheck.Must(ConditioningContract(donor, donorID, 2, 9))(t)} {
		if site.Admit(donor, generator, c, target) == nil {
			t.Fatalf("admitted changed source %s", c.ID)
		}
	}
	wide := testcheck.Must(ConditioningContract(generator, nativeID, 4, 8))(t)
	if site.Admit(donor, generator, source, wide) == nil || site.Admit(generator, donor, source, target) == nil {
		t.Fatal("admitted mismatched width or serving roles")
	}
	for _, w := range []safetensors.Tensor{
		testcheck.Must(safetensors.NewTensor("other.weight", "BF16", weight.Shape, bytes.NewReader(data), 0, 24))(t),
		testcheck.Must(safetensors.NewTensor(weight.Name, "BF16", []uint64{3, 4}, bytes.NewReader(data), 0, 24))(t),
		testcheck.Must(safetensors.NewTensor(weight.Name, "F16", weight.Shape, bytes.NewReader(data), 0, 24))(t),
		testcheck.Must(safetensors.NewTensor(weight.Name, "BF16", weight.Shape, bytes.NewReader(data[:18]), 0, 24))(t),
	} {
		if _, err := site.Checkpoint(w); err == nil {
			t.Fatalf("admitted incompatible checkpoint %s %s %v", w.Name, w.DType, w.Shape)
		}
	}
	data[0]++
	if _, err := site.Checkpoint(weight); err == nil {
		t.Fatal("admitted a changed matrix")
	}
}
