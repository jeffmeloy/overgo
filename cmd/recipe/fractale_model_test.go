//go:build modeltest

package main

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/capabilityruntime"
	"overgo/internal/dataroot"
	"overgo/internal/mediacapability"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/thoughtbank"
)

func TestFractaleRecipeActivation(t *testing.T) {
	liveRoots := testcheck.Must(dataroot.Resolve())(t)
	_, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
	modelPath := modeltest.Directory(t, "Fractale-350M-base")
	memo := testcheck.Must(servingtest.ModelMemo())(t)
	ctx := context.Background()
	capability := mediacapability.Catalog()[recipe.TaskGeneration]
	modelID, definition, err := mediacapability.PrepareIdentified(ctx, store, modelPath, recipe.TaskGeneration, capability, memo.Identify)
	testcheck.NoError(t, err)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/fractale/candidate", definition); err != nil {
		t.Fatal(err)
	}
	program := testcheck.Must(modelrecipe.CompileCapability(definition))(t)
	execution := testcheck.Must(modelrecipe.CompileCandidateExecution(ctx, store, program))(t)
	output := testcheck.Must(capability.Execute(
		ctx, store, modelPath, execution,
		`{"text":"def fibonacci(n):","max_tokens":8}`,
	))(t)
	generation, ok := capabilityruntime.Unwrap(output).(thoughtbank.Generation)
	if !ok {
		t.Fatalf("generation type = %T", output)
	}
	const reference = "\n    \"\"\"\n    Returns the number of iterations"
	if generation.Text != reference || len(generation.Tokens) != 8 {
		t.Fatalf("generation = %q/%v", generation.Text, generation.Tokens)
	}
	verification := testcheck.Must(modelintake.PublishVerification(
		ctx, store, definition, "0123456789abcdef0123456789abcdef01234567", time.Millisecond,
		testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t), "real Fractale generation matched adaptive_new reference",
	))(t)
	testcheck.NoError(t, modelrecipe.ActivateCapability(
		ctx, store, definition, verification, recipe.EvidenceParity, "real checkpoint completion matched",
	))
	activation, activeProgram, err := modelrecipe.ResolveActiveCapability(ctx, store, modelID, recipe.TaskGeneration)
	testcheck.NoError(t, err)
	if activation.Definition.ID != definition.ID || activeProgram.Definition().ID != definition.ID {
		t.Fatalf("active recipe = %s/%s, want %s", activation.Definition.ID, activeProgram.Definition().ID, definition.ID)
	}
}
