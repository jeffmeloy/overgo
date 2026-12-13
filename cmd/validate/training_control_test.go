package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// TestATrainingProofIsFrozenFromItsLoadFiles holds a restoration control's freeze to the load its cell runs
// (loadListing): a training proof's files are named by its own command given -load-files and its trials start partly
// resident, as a training load drops none of them, where a serving cell's are named by recipe load-files and its trials
// start from a drop; any other command is refused (restoration-controls/tabfm-load). A training proof had been refused
// a control, as no command named its load's files.
func TestATrainingProofIsFrozenFromItsLoadFiles(t *testing.T) {
	t.Parallel()
	recorded := trainingworkflow.RecordedCommand{Route: "tabular", Args: []string{"-objective", "objective.tables", "-model", "/models/tabfm"}}
	proof := ModelValidation{Validation: trainingProof, Recorded: &recorded}
	name, args, _, err := cellCommand(proof, "")
	testcheck.NoError(t, err)
	listing, start, _, err := loadListing(proof, name, args)
	if want := append(slices.Clone(args), "-load-files"); err != nil || !slices.Equal(listing, want) || start != runrecord.LoadStartResident {
		t.Errorf("a training proof's load is listed by go %q from a %q start (%v); want go %q from a %q start", listing, start, err, want, runrecord.LoadStartResident)
	}
	measure := []string{"run", "./cmd/recipe", "measure", "-task", "speech", "-model", "/models/speech"}
	listing, start, _, err = loadListing(ModelValidation{Validation: servingValidation}, "go", measure)
	if want := []string{"run", "./cmd/recipe", "load-files", "-task", "speech", "-model", "/models/speech"}; err != nil || !slices.Equal(listing, want) || start != runrecord.LoadStartDropped {
		t.Errorf("a serving cell's load is listed by go %q from a %q start (%v); want go %q from a %q start", listing, start, err, want, runrecord.LoadStartDropped)
	}
	if listing, _, _, err := loadListing(ModelValidation{Validation: projectionProof}, "go", []string{"run", "./cmd/recipe", "verify", "-task", "projection"}); err == nil {
		t.Errorf("a projection proof's command was listed by go %q; want it refused, as it times no load a control decides", listing)
	}
}

// TestAFreezeRunsTheCommandATrainingProofRecords holds the cells a control freezes from (controlCells) to the commands
// validate -run measures them by: a registered model's activated training recipe, which keeps the command its
// verifying run was, is a training proof whose command is that one bounded to the proof's steps, and its load is
// listed by that command given -load-files. A freeze had read the cells ungrounded and refused TabFM's training proof
// as keeping no command (restoration-controls/tabfm-load).
func TestAFreezeRunsTheCommandATrainingProofRecords(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	tabfm := filepath.Join(roots.Models, "tabfm-1.0.0-pytorch")
	var specs []modelartifact.FileSpec
	for _, head := range []string{"classification", "regression"} {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(tabfm, head), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(tabfm, head, "config.json"), []byte("{}"), 0o600))
		testcheck.NoError(t, safetensors.Save(filepath.Join(tabfm, head, "model.safetensors"), map[string][]float32{head: {1}}, map[string][]int{head: {1}}, nil))
		specs = append(specs,
			modelartifact.FileSpec{Path: filepath.Join(tabfm, head, "config.json"), Name: head + "/config", Role: artifact.ComponentConfig},
			modelartifact.FileSpec{Path: filepath.Join(tabfm, head, "model.safetensors"), Name: head + "/weights", Role: artifact.ComponentWeights})
	}
	inventory := testcheck.Must(modelartifact.FromFiles(ctx, tabfm, specs, nil))(t)
	testcheck.NoError(t, modelrecipe.PublishFacts(ctx, store, testcheck.Must(inventory.Batch("fixture/model/tabfm"))(t)))
	profile := testutil.ArtifactID(t, artifact.KindProfile, "tables")
	objective := testcheck.Must(trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{
		Name: "tables", Kind: trainingprogram.ObjectiveTablePrediction,
		Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityTable}, Outputs: []recipecontract.Modality{recipecontract.ModalityTable}},
		Dataset:   testutil.ArtifactID(t, artifact.KindDataset, "tables"), Split: testutil.ArtifactID(t, artifact.KindDatasetShard, "tables"),
		Processors: []artifact.ID{profile}, Loss: profile, Evaluation: profile, Metric: trainingprogram.MetricTableAccuracy,
		Evidence: []artifact.ID{testutil.ArtifactID(t, artifact.KindEvidence, "tables")}, Authority: trainingprogram.ObjectiveApproved,
	}))(t)
	content := testcheck.Must(objective.Content())(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "fixture/objective", Contents: []artifact.Content{content}}))(t)
	definition := testcheck.Must(recipe.NewDefinitionWithDependencies(recipe.TaskTraining,
		[]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: inventory.Manifest.ID}, {Role: recipe.DependencyObjective, Artifact: content.Descriptor.ID}},
		[]recipe.Node{{ID: "optimize", Module: "training.optimize", Placement: recipe.PlacementHost}}, nil, nil,
		[]recipe.Output{{Name: "checkpoint", Data: recipe.DataCheckpoint, Source: recipe.Endpoint{Node: "optimize", Port: "checkpoint"}}}))(t)
	testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, "fixture/activation/tabfm", definition))
	recorded := trainingworkflow.RecordedCommand{Route: "tabular", Args: []string{
		"-objective", "objective.registered.table-table", "-model", tabfm, "-recipe", definition.ID.String(), "-out", filepath.Join(roots.Checkpoints, "tabfm-out"), "-steps", "40",
	}}
	testcheck.NoError(t, recorded.Record(ctx, store, definition.ID))
	cells := testcheck.Must(controlCells(ctx, store))(t)
	at := slices.IndexFunc(cells, func(cell ModelValidation) bool {
		return cell.Recipe == definition.ID && cell.Validation == trainingProof
	})
	if at < 0 {
		t.Fatalf("no training proof of recipe %s among the cells a control freezes from: %+v", definition.ID, cells)
	}
	name, args, _, err := cellCommand(cells[at], roots.Store)
	testcheck.NoError(t, err)
	listing, start, _, err := loadListing(cells[at], name, args)
	if want := slices.Concat(recorded.ProofArgs(routeSteps, "checkpoint"), []string{"-load-files"}); err != nil || !slices.Equal(listing, want) || start != runrecord.LoadStartResident {
		t.Errorf("the freeze lists TabFM's training load by go %q from a %q start (%v); want the recorded proof go %q from a %q start", listing, start, err, want, runrecord.LoadStartResident)
	}
}
