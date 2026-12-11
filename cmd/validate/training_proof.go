package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"

	"overgo/internal/jsonfile"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// A training proof is the verification its activation accepted, and a training activation is verified only by a real
// run under its recipe (Observer.Verify), which keeps in the recipe the command the run was
// (trainingworkflow.WithCommand): a route's, the dense workflow's or an objective's, whatever the model or modality. A
// proof re-runs that command alone, bounded to the proof's steps and given -proof: the verification reads the trained
// checkpoint's identity alone, so the run keeps no file of it. Proofs had routed by the objective's kind and the
// committed data a route's recipe read, each route's inputs written here by hand, and a route with none here, the
// caption projector's, proved no checkpoint it trained (vision-bridge-9b, 2026-12-09).
const (
	trainingProof = "training-proof"
	// routeSteps is the updates a proof run takes, whatever its route or mode.
	routeSteps = "3"
)

// operatorRecipes are the training recipes, each by name, whose proof the measurement run does not run, with why: a
// checkpoint whose run recorded no command and that no recorded command reproduces. Each is named alone, so a proof
// nothing records still refuses the run (TestEveryTrainingProofRunsFromItsRecipe): every unrecorded run had been filed
// as the operator's, which hid each new one (2026-12-09, the Linux baseline's lanes).
var operatorRecipes = map[string]string{
	"recipe:sha256:0306f49fb51a44c5cd2e158b014dd8ef16df4d7d5b98320e1a9eefe9bb61c782": visionBridgeSeedTwo,
	"recipe:sha256:66b3283fa19aeafd7e0183518d1c1b05c17c96f52f2751eb7131d53f3394643c": visionBridgeSeedTwo,
}

// visionBridgeSeedTwo is why vision-bridge-9b's seed-2 checkpoints are the operator's.
const visionBridgeSeedTwo = "vision-bridge-9b's seed-2 run, trained by the caption-projector route before runs recorded their commands, kept no record of its placeholder, held sources or seed, so no proof can reproduce it; a run of the route records the command its proof re-runs in the recipe it verifies (trainingworkflow.WithCommand)"

// operatorProofs says, by the kind of objective, why the measurement run does not run the proof of a training recipe
// that keeps no command: the cell is filed as the operator's with that reason, and its recipe and activation stay as
// they are. A recipe that keeps a command is proved by it, whatever its kind; one of a kind with no reason here still
// runs and refuses, which fails the run.
var operatorProofs = map[trainingprogram.ObjectiveKind]string{
	trainingprogram.ObjectiveGRPO: "a reward recipe is verified by a reward session the operator starts, as the instruction pilot's sessions and a workbench's reward run are, which is no cmd/train run and keeps no command: the measurement run has no bounded proof run to start for it",
}

// legacyCommandFile is the file a route's run wrote, beside the checkpoint it published, before runs recorded their
// command in the recipe they verified, as validate did beside a checkpoint whose proof passed. The live data root holds
// eight (2026-12-10). A proof run from one records it in the recipe, since the recipe keeps none, so each is read once;
// legacyCommand goes once every training recipe keeps its command.
const legacyCommandFile = "training-command.json"

// groundTraining gives each training cell, in place, the command its recipe keeps (trainingworkflow.RecipeCommand),
// else the one its run wrote beside its checkpoint before runs recorded into the store (legacyCommand). A recipe with
// neither is the operator's where it is named (operatorRecipes) or its objective's kind is (operatorProofs), and is
// refused where its proof is run (trainingRun) otherwise.
func groundTraining(ctx context.Context, store *overgodb.Store, cells []ModelValidation) error {
	for index, cell := range cells {
		if cell.Validation != trainingProof || !cell.Recipe.Valid() {
			continue
		}
		command, found, err := trainingworkflow.RecipeCommand(ctx, store, cell.Recipe)
		if err == nil && !found {
			command, found, err = legacyCommand(cell)
		}
		switch {
		case err != nil:
			return fmt.Errorf("the command that trained recipe %s of %s: %w", cell.Recipe, displayName(cell), err)
		case found:
			cells[index].Recorded = &command
			continue
		}
		reason, named := operatorRecipes[cell.Recipe.String()]
		if !named {
			if reason, err = operatorKind(ctx, store, cell); err != nil {
				return err
			}
		}
		if reason != "" {
			cells[index].OperatorOnly, cells[index].OperatorReason = true, reason
		}
	}
	return nil
}

// operatorKind is why the operator, and not the measurement run, proves cell's recipe by its objective's kind
// (operatorProofs); none for a kind with no reason, or a recipe that declares no objective.
func operatorKind(ctx context.Context, store *overgodb.Store, cell ModelValidation) (string, error) {
	definition, err := recipe.RequireDefinition(ctx, store, cell.Recipe)
	if err != nil {
		return "", err
	}
	id, declared := definition.PrimaryDependency(recipe.DependencyObjective)
	if !declared {
		return "", nil
	}
	objective, err := trainingprogram.LoadObjective(ctx, store, id)
	return operatorProofs[objective.Kind], err
}

// legacyCommand reads the command cell's run wrote beside its checkpoint (legacyCommandFile); found false where it
// wrote none.
func legacyCommand(cell ModelValidation) (trainingworkflow.RecordedCommand, bool, error) {
	var command trainingworkflow.RecordedCommand
	folder := cellFolder(cell)
	if folder == "" {
		return command, false, nil
	}
	err := jsonfile.DecodeStrict(filepath.Join(folder, legacyCommandFile), &command)
	if errors.Is(err, fs.ErrNotExist) {
		return trainingworkflow.RecordedCommand{}, false, nil
	}
	return command, err == nil, err
}

// cellFolder is the folder a cell's checkpoint was published to: the directory the catalog recorded for it, else its
// weights' own, and none where the cell names neither, which nothing is read from.
func cellFolder(cell ModelValidation) string {
	if cell.Directory == "" && cell.Location == "" {
		return ""
	}
	return cmp.Or(cell.Directory, filepath.Dir(cell.Location))
}

// trainingRun is the bounded run that re-verifies a training cell's recipe: the command the recipe keeps
// (groundTraining), bounded to the proof's steps and given -proof, publishing to the acquisition's folder, which -run
// stages beneath scratch it removes after the run. The proof is the verification the run records, and it keeps no
// checkpoint. It says why when the recipe keeps no command, naming the recipe and how it is given one.
func trainingRun(cell ModelValidation) ([]string, error) {
	if cell.Recorded == nil {
		return nil, fmt.Errorf("recipe %s of %s keeps no command that trained it, so no proof can re-run it: "+
			"a run of cmd/train that verifies the recipe records its command in it, and the next proof re-runs that", cell.Recipe, cmp.Or(cell.Directory, cell.Location))
	}
	// The preview names a caller-chosen output; acquisition replaces it with its own private directory before starting
	// the producer.
	return cell.Recorded.ProofArgs(routeSteps, "checkpoint"), nil
}
