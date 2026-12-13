// Package modelrecipetest owns executable capability fixtures.
package modelrecipetest

import (
	"context"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/workflowruntime"
)

const verificationCodeCommit = "0123456789abcdef0123456789abcdef01234567"

type Capability struct {
	Model   artifact.ID
	Program recipe.Program
	Runtime *workflowruntime.Runtime
}

// CandidateExecution compiles the real pre-activation capability selection for
// runtime and media-executor fixtures; failures remain fatal to the calling test.
func CandidateExecution(t testing.TB, store artifact.Reader, program recipe.Program) modelrecipe.CapabilityEvidenceSelection {
	t.Helper()
	execution, err := modelrecipe.CompileCandidateExecution(t.Context(), store, program)
	testcheck.NoError(t, err)
	return execution
}

// PublishVerification publishes a succeeded verification of recipeID, a gate and the run that outputs it, whose run
// depends on evidence, as a training run's verification depends on its session's observation (trainingworkflow's
// Observer.Verify).
func PublishVerification(
	ctx context.Context,
	store artifact.Repository,
	key string,
	recipeID artifact.ID,
	evidence ...artifact.ID,
) (modelrecipe.Verification, error) {
	environment, err := runrecord.NewEnvironment(runrecord.Environment{
		Host: key, OS: "test", Arch: "test", Device: "host", Backend: "go", Driver: "test",
	})
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	environmentBatch, err := environment.Batch(key + "/environment")
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	if _, err := artifact.CommitBatch(ctx, store, environmentBatch); err != nil {
		return modelrecipe.Verification{}, err
	}
	durationNS := uint64(len(key))
	record, err := runrecord.NewGateRecord(
		recipeID, environment.ID, verificationCodeCommit,
		runrecord.OutcomeSucceeded, "", durationNS,
		[]runrecord.GateStep{{
			Name: "verify", Phase: runrecord.PhaseValidate,
			Outcome: runrecord.StepSucceeded, DurationNS: durationNS,
		}},
	)
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	run := record.Run
	if record.Run, err = runrecord.NewBoundRun(run.Recipe, run.Outcome, evidence, run.Outputs, run.Failure, run.CodeCommit, run.Environment, run.MeasuredNS, run.Phases); err != nil {
		return modelrecipe.Verification{}, err
	}
	batch, err := record.Batch(key + "/gate")
	if err != nil {
		return modelrecipe.Verification{}, err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return modelrecipe.Verification{}, err
	}
	return modelrecipe.Verification{Gate: record.Result.ID, Run: record.Run.ID}, nil
}

// PublishActivation provisions a fixture through the real candidate,
// validation, evidence and activation lifecycle, without model loading.
func PublishActivation(ctx context.Context, store artifact.Repository, key string, definition recipe.Definition) error {
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, key+"/candidate", definition); err != nil {
		return err
	}
	return ActivateCandidate(ctx, store, key, definition)
}

// ActivateCandidate takes a published candidate, such as one intake
// registered, through the real validation, evidence and activation
// lifecycle, without model loading; its verification run takes evidence as
// its inputs, as a generation's verification keeps the request it ran.
func ActivateCandidate(ctx context.Context, store artifact.Repository, key string, definition recipe.Definition, evidence ...artifact.ID) error {
	if _, _, err := modelrecipe.Transition(ctx, store, key+"/validated", definition, recipe.StatusValidated, nil, nil); err != nil {
		return err
	}
	verification, err := PublishVerification(ctx, store, key+"/verification", definition.ID, evidence...)
	if err != nil {
		return err
	}
	_, _, err = modelrecipe.ActivateVerified(ctx, store, key+"/active", definition, verification,
		recipe.EvidenceVerified, "serving fixture activation", nil, nil)
	return err
}

func NewCapability(t testing.TB, name string, task recipe.Task) Capability {
	t.Helper()
	store, err := overgodb.Open(t.TempDir())
	testcheck.NoError(t, err)
	t.Cleanup(func() { testcheck.NoError(t, store.Close()) })
	modelID := testutil.ArtifactID(t, artifact.KindModel, name)
	testutil.PublishArtifact(t, store, modelID)
	var compiled recipe.Definition
	if task == recipe.TaskImageGen {
		compiled, err = modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorImagePrepare, modelID, artifact.ID{})
	} else if task == recipe.TaskVideoGen {
		compiled, err = modelrecipe.GenerationDefinition(modelrecipe.ModuleOscillatorVideoPrepare, modelID, artifact.ID{})
	} else {
		compiled, err = modelrecipe.CapabilityDefinition(task, modelID)
	}
	return newDefinedCapability(t, store, modelID, compiled, err)
}

func newDefinedCapability(t testing.TB, store artifact.Repository, modelID artifact.ID, compiled recipe.Definition, err error) Capability {
	t.Helper()
	testcheck.NoError(t, err)
	program, err := modelrecipe.CompileCapability(compiled)
	testcheck.NoError(t, err)
	runtime, err := workflowruntime.NewForProgram(store, program)
	testcheck.NoError(t, err)
	return Capability{Model: modelID, Program: program, Runtime: runtime}
}

func (f Capability) ExecuteScalar(key string, value any) (workflowruntime.Result, error) {
	definition := f.Program.Definition()
	if len(definition.Inputs) != 1 {
		return workflowruntime.Result{}, fmt.Errorf("model recipe fixture: want one input, got %d", len(definition.Inputs))
	}
	input := definition.Inputs[0]
	operation, err := workflowruntime.ExecutionID(definition.ID, key)
	if err != nil {
		return workflowruntime.Result{}, err
	}
	return f.Runtime.ExecuteProgram(context.Background(), key, operation, nil, f.Program, map[recipe.PortName]workflowruntime.Value{
		input.Name: {Kind: input.Data, Items: []workflowruntime.Datum{{Value: value}}},
	})
}

func Output[Value any](t testing.TB, result workflowruntime.Result, name recipe.PortName) Value {
	t.Helper()
	datum, one := result.Outputs[name].Single()
	value, typed := datum.Value.(Value)
	if !one || !typed || !result.Commit.Valid() {
		t.Fatalf("model recipe output %q = (%T, %v, %v), commit=%v", name, datum.Value, one, typed, result.Commit)
	}
	return value
}
