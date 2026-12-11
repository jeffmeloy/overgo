package servingattempt

import (
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestOneHomePublishesTheServingEnvironment holds the serving attempts a recorder records with no run of their own to
// one environment, named and published in one place (libraries-everywhere/one-serving-publisher). An attempt recorded
// with no environment, as recipe measure records its attempts, is recorded under the process's environment, named as it
// is recorded and held by the store after; an attempt that returned its output whole is recorded under the same one. A
// recorder had named and published the environment itself, in three copies (recipe measure, a whole output and the
// server), and an attempt recorded with none was refused.
func TestOneHomePublishesTheServingEnvironment(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	weights := []byte("serving-environment-weights")
	weightsID := testutil.ArtifactBytesID(t, artifact.KindTensorSet, weights)
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: weightsID,
	}}))(t)
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "environment/model", Artifacts: []artifact.Descriptor{{ID: weightsID, Size: uint64(len(weights))}},
		Manifests: []artifact.Manifest{manifest}}))(t)
	definition := testcheck.Must(modelrecipe.CapabilityDefinition(recipe.TaskGeneration, manifest.ID))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "environment/candidate", definition); err != nil {
		t.Fatal(err)
	}
	measured, err := Record(ctx, store, runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Model: manifest.ID, Recipe: definition.ID, Task: definition.Task,
		Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: time.Now().UnixNano(), MeasuredNS: uint64(time.Millisecond),
	})
	if err != nil {
		t.Fatalf("an attempt recorded with no environment was refused: %v", err)
	}
	process := testcheck.Must(runrecord.CurrentEnvironment("process", "go"))(t)
	if measured.Environment != process.ID {
		t.Errorf("an attempt recorded with no environment is under %s; want the process's, %s", measured.Environment, process.ID)
	}
	if _, err := runrecord.RequireEnvironment(ctx, store, measured.Environment); err != nil {
		t.Errorf("the environment the attempt is recorded under is not in the store: %v", err)
	}
	whole := testcheck.Must(RecordWholeOutput(ctx, store, WholeOutput{
		Model: manifest.ID, Recipe: definition.ID, Task: definition.Task, Started: time.Now(), Wall: time.Millisecond,
	}))(t)
	if whole.Environment != measured.Environment {
		t.Errorf("a whole output's attempt is under %s, beside %s for the measured attempt", whole.Environment, measured.Environment)
	}
}
