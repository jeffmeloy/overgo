package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// A training proof is the verification its activation accepted, and a
// training activation is verified only by a real run under its recipe
// (Observer.Verify). Each cmd/train route bootstraps its recipe over
// committed data, and the dense workflow trains the recipe it is given over
// that recipe's own data, so the recipe whose objective reads the data is the
// one a run of the route reaches and re-verifies at the commit it executed.
// An objective registered over store data is proved under the selected
// recipe, whose objective must equal the alias's immutable target. A proof
// run, of train -objective for text and of its route for a table or a
// picture, re-verifies that recipe, publishing no held-out verdict to
// supersede the one the recipe's quality reads. Every run is given -proof:
// the verification reads the trained checkpoint's identity alone, so the run
// keeps no file of it. Each run keeps the bounds the training lane recorded
// for its route.
const (
	trainingProof = "training-proof"
	routeSteps    = "3"
	// The dense workflow takes one short update, lexically frozen so it
	// stays device-resident; an objective's proof run trains the same dense
	// model the same way.
	denseSteps    = "1"
	denseSequence = "128"
	// ditWeights is the file the dit route trains from a video stack
	// directory; any other weights it trains are a raw checkpoint that
	// conditions on such a stack.
	ditWeights      = "diffusion_pytorch_model.safetensors"
	ditGrounding    = "docs/verification/wan-dit-training-stimulus.txt"
	ditFixtures     = "fixtures/wan"
	hybridGrounding = "fixtures/qwen35_4b_serving_golden.json"
	// denseGrounding is the training lane's smoke corpus, byte for byte: the
	// data its dense-workflow recipes were bootstrapped over.
	denseGrounding = "docs/verification/dense-training-stimulus.txt"
	// motGrounding is the stimulus the mot route's recipe is grounded on;
	// the route trains on the golden RxBrain prefill among the reference
	// fixtures.
	motGrounding = "docs/verification/rxbrain-mot-training-stimulus.txt"
	// mossGrounding is the captioned pictures the moss route's proof trains an
	// adapter on, and mossSize their side, small enough that a step of the real
	// transformer takes a moment.
	mossGrounding = "fixtures/moss/training-pictures/pictures.tsv"
	mossSize      = "64"
)

// trainingRoute is one route a training proof runs: the committed data its
// recipe's objective reads, and cmd/train's arguments that select and bound it.
type trainingRoute struct {
	grounding string
	arguments []string
}

var trainingRoutes = []trainingRoute{
	// The dit route's golden fixtures are named, not left to its default, so the cell's credit reads them (SQA-687).
	{grounding: ditGrounding, arguments: []string{"-route", "dit", "-proof", "-fixtures", ditFixtures, "-schedule-index", "0", "-steps", routeSteps, "-max-wall", "60m"}},
	{grounding: motGrounding, arguments: []string{"-route", "mot", "-proof", "-binding", "rxbrain", "-steps", routeSteps, "-max-wall", "30m"}},
	{grounding: hybridGrounding, arguments: []string{"-route", "hybrid-stack", "-proof", "-lane", "layer-streamed", "-steps", routeSteps, "-max-wall", "120m"}},
	{grounding: mossGrounding, arguments: []string{"-route", "moss", "-proof", "-pictures", mossGrounding, "-size", mossSize, "-steps", routeSteps, "-max-wall", "30m"}},
	{grounding: denseGrounding, arguments: []string{
		"-proof", "-dataset", denseGrounding, "-steps", denseSteps, "-seq", denseSequence, "-max-wall", "10m", "-freeze-lexical",
	}},
}

// objectiveProof bounds the proof run train -objective takes as the dense
// workflow's run is bounded.
var objectiveProof = []string{"-proof", "-steps", denseSteps, "-seq", denseSequence, "-max-wall", "10m", "-freeze-lexical"}

// tabularRoute and codecRoute are the cmd/train routes that train a
// table-prediction objective and a picture objective, and objectiveRoutes
// names, by the kind of objective, the route that trains an objective
// registered over store data which train -objective, training text, does not:
// its proof run is the route's, under the objective's alias and the cell's
// recipe, bounded as the routes' runs are. codecBatch is the pictures a step
// of the codec route's proof takes, the batch the route's own tests train on.
const (
	tabularRoute = "tabular"
	codecRoute   = "codec"
	codecBatch   = "2"
)

var objectiveRoutes = map[trainingprogram.ObjectiveKind]string{
	trainingprogram.ObjectiveTablePrediction: tabularRoute,
	trainingprogram.ObjectiveImageLatent:     codecRoute,
}

// operatorRecipes are the training recipes, each by name, whose proof the measurement run does not run, with why: a
// checkpoint no route of the table or alias reproduces and whose run recorded no command. Each is named alone, so a
// proof nothing grounds still refuses the run (TestEveryScorecardCellHasABoundCommandOrIsRetired): every unrecorded run
// had been filed as the operator's, which hid each new one (2026-12-09, the Linux baseline's lanes).
var operatorRecipes = map[string]string{
	"recipe:sha256:0306f49fb51a44c5cd2e158b014dd8ef16df4d7d5b98320e1a9eefe9bb61c782": visionBridgeSeedTwo,
	"recipe:sha256:66b3283fa19aeafd7e0183518d1c1b05c17c96f52f2751eb7131d53f3394643c": visionBridgeSeedTwo,
}

// visionBridgeSeedTwo is why vision-bridge-9b's seed-2 checkpoints are the operator's.
const visionBridgeSeedTwo = "vision-bridge-9b's seed-2 run, trained by the caption-projector route before runs recorded their commands, kept no record of its placeholder, held sources or seed, so no proof can reproduce it; a run of the route records the command its proof reads (trainingworkflow.RecordedCommandFile)"

// operatorProofs says, by the kind of objective, why the measurement run does
// not run a training cell's proof: the cell is filed as the operator's with
// that reason, and its recipe and activation stay as they are. A kind with no
// route and no reason here still runs and refuses, which fails the run.
var operatorProofs = map[trainingprogram.ObjectiveKind]string{
	trainingprogram.ObjectiveGRPO: "a reward recipe is verified by a reward session the operator starts, as the instruction pilot's sessions and a workbench's reward run are: the measurement run has no bounded proof run to start for it",
}

// groundTraining gives each training cell, in place, the committed data its
// recipe's objective reads when a route grounds its recipe on it, else the
// alias, the first by name, that registers its token-prediction objective,
// and a raw DiT checkpoint the one video stack directory the dit route
// trains from. A cell whose objective's kind operatorProofs declares is
// filed as the operator's.
func groundTraining(ctx context.Context, root string, store *overgodb.Store, cells []ModelValidation) error {
	grounded := map[artifact.ID]string{}
	for _, route := range trainingRoutes {
		// A route that trains from pictures is grounded on its manifest and the pictures it names, as cmd/train
		// identifies its dataset (trainingworkflow.PictureManifest, SQA-507).
		read := os.ReadFile
		if slices.Contains(route.arguments, "-pictures") {
			read = func(path string) ([]byte, error) {
				_, identity, err := trainingworkflow.PictureManifest(path)
				return identity, err
			}
		}
		data, err := read(filepath.Join(root, filepath.FromSlash(route.grounding)))
		if err != nil {
			return err
		}
		id, err := artifact.IdentifyBytes(artifact.KindDataset, data)
		if err != nil {
			return err
		}
		grounded[id] = route.grounding
	}
	var stacks []string
	var registered map[artifact.ID]string
	for index, cell := range cells {
		if cell.Validation != trainingProof || !cell.Recipe.Valid() {
			continue
		}
		definition, err := recipe.RequireDefinition(ctx, store, cell.Recipe)
		if err != nil {
			return err
		}
		if id, declared := definition.PrimaryDependency(recipe.DependencyObjective); declared {
			objective, err := trainingprogram.LoadObjective(ctx, store, id)
			if err != nil {
				return err
			}
			cells[index].Grounding = grounded[objective.Dataset]
			if reason, declared := operatorProofs[objective.Kind]; declared {
				cells[index].OperatorOnly, cells[index].OperatorReason = true, reason
			}
			// train -objective trains text; an objective of another kind
			// trains through the route that kind names, where one does.
			route, routed := objectiveRoutes[objective.Kind]
			if cells[index].Grounding == "" && (routed || objective.Kind == trainingprogram.ObjectiveTokenPrediction) {
				if registered == nil {
					if registered, err = aliasNames(ctx, store); err != nil {
						return err
					}
				}
				cells[index].Objective, cells[index].Route = registered[id], route
			}
			if reason, declared := operatorRecipes[cells[index].Recipe.String()]; declared && !cells[index].OperatorOnly {
				cells[index].OperatorOnly, cells[index].OperatorReason = true, reason
			}
		}
		if cells[index].Grounding == ditGrounding && filepath.Base(cell.Location) == ditWeights {
			stacks = append(stacks, filepath.Dir(cell.Location))
		}
	}
	slices.Sort(stacks)
	if stacks = slices.Compact(stacks); len(stacks) != 1 {
		return nil
	}
	for index, cell := range cells {
		if cell.Grounding == ditGrounding && filepath.Base(cell.Location) != ditWeights {
			cells[index].Conditioning = stacks[0]
		}
	}
	return nil
}

// cellFolder is the folder a cell's checkpoint was published to: the directory the catalog recorded for it, else its
// weights' own, and none where the cell names neither, which no record is read from or written to.
func cellFolder(cell ModelValidation) string {
	if cell.Directory == "" && cell.Location == "" {
		return ""
	}
	return cmp.Or(cell.Directory, filepath.Dir(cell.Location))
}

// withoutFlags is args without the flags named: those that take a value (valued), given as -name value or
// -name=value, and the bools (bare), given as -name or -name=value. A bool takes no argument after it: read as one that
// takes a value, -proof had swallowed the argument after it (SQA-715).
func withoutFlags(args, valued, bare []string) []string {
	var kept []string
	for index := 0; index < len(args); index++ {
		flagged, isFlag := strings.CutPrefix(args[index], "-")
		name, _, joined := strings.Cut(strings.TrimPrefix(flagged, "-"), "=")
		switch {
		case !isFlag || !slices.Contains(valued, name) && !slices.Contains(bare, name):
			kept = append(kept, args[index])
		case slices.Contains(valued, name) && !joined && index+1 < len(args):
			index++
		}
	}
	return kept
}

// recordProof records beside the checkpoint of cell the command a proof that passed ran (args, cmd/train's run as
// trainingRun built it), where its run recorded none: its route, where it names one, and its arguments without its
// output folder, step count and -proof, which the next proof's run from the record bounds again. A proof the route
// table or an objective's alias chose is thereby run from its record next, as a route's run records its own, and the
// table goes once every trained checkpoint carries one (one-training-machinery/recorded-command).
func recordProof(cell ModelValidation, args []string) error {
	folder := cellFolder(cell)
	if _, found, err := trainingworkflow.ReadRecordedCommand(folder); err != nil || found {
		return err
	}
	var command trainingworkflow.RecordedCommand
	rest := withoutFlags(args[min(2, len(args)):], []string{"out", "steps"}, []string{"proof"})
	if at := slices.Index(rest, "-route"); at >= 0 && at+1 < len(rest) {
		command.Route, rest = rest[at+1], slices.Delete(slices.Clone(rest), at, at+2)
	}
	command.Args = rest
	return trainingworkflow.RecordCommand(folder, command)
}

// aliasNames names each target an alias binds by the first alias, in name
// order, that binds it.
func aliasNames(ctx context.Context, store *overgodb.Store) (map[artifact.ID]string, error) {
	names := map[artifact.ID]string{}
	err := store.VisitAliases(ctx, "", func(alias overgodb.AliasView) error {
		if _, named := names[alias.Target]; !named {
			names[alias.Target] = alias.Name
		}
		return nil
	})
	return names, err
}

// trainingRun is the bounded run into store that re-verifies a training cell,
// and the scratch directory its checkpoint is
// staged beneath, which -run removes after the run: the proof is the
// verification the run records, and it keeps no checkpoint. A route trains a
// directory's weights, a GGUF or a raw DiT checkpoint as its own flags name
// them, the dense workflow the recipe the cell names, and an objective's
// proof run the model directory under the objective's alias: through train
// -objective for text, and through its route for a table, or for a picture
// the bridged pair's directory. It says why when no route grounds the cell's
// recipe and no alias registers its objective, naming the recipe and how it is
// freed, or the route lacks an input.
func trainingRun(cell ModelValidation, store string) (args []string, err error) {
	// A checkpoint whose run recorded its command is proved by that command, whatever its model or modality: the run's
	// own arguments, bounded to the proof's steps, publishing to the acquisition's folder.
	recorded, found, err := trainingworkflow.ReadRecordedCommand(cellFolder(cell))
	if err != nil || found {
		args = []string{"run", "./cmd/train"}
		if recorded.Route != "" {
			args = append(args, "-route", recorded.Route)
		}
		args = append(args, withoutFlags(recorded.Args, []string{"out", "steps"}, []string{"proof"})...)
		return append(args, "-proof", "-steps", routeSteps, "-out", "checkpoint"), err
	}
	at := slices.IndexFunc(trainingRoutes, func(route trainingRoute) bool { return route.grounding == cell.Grounding })
	route := trainingRoute{arguments: append([]string{"-objective", cell.Objective}, objectiveProof...)}
	if at >= 0 {
		route = trainingRoutes[at]
	} else if cell.Route != "" {
		route.arguments = []string{"-route", cell.Route, "-objective", cell.Objective, "-proof", "-steps", routeSteps}
	}
	inputs := []string{"-model", filepath.Dir(cell.Location)}
	switch {
	case at < 0 && cell.Objective == "":
		// A route whose committed data is identified anew grounds the recipe it bootstraps over it, not the one activated
		// before: MOSS's recipe of 2026-11-25 read its pictures' manifest alone, and the proof at efa59bd59 was refused
		// under the label diffusion_pytorch_model.safetensors, which Wan's proof also bears (SQA-519).
		return nil, fmt.Errorf("no cmd/train route grounds recipe %s of %s: its objective reads data no route's committed data is identified as now, and no alias registers it for train -objective; "+
			"if its route's data is identified anew, a run of that route over it activates the recipe the next proof selects", cell.Recipe, cmp.Or(cell.Directory, cell.Location))
	case cell.Location == "":
		return nil, errors.New("a training run needs the model's weights")
	case at < 0 && cell.Route == tabularRoute:
		// The catalog finds a table model by one head's weights, in the head's
		// own directory; the route takes the model's, and trains the head the
		// objective's metric names.
		inputs = []string{"-model", filepath.Dir(filepath.Dir(cell.Location)), "-recipe", cell.Recipe.String()}
	case at < 0 && cell.Route == codecRoute:
		// The catalog finds a bridged pair by its bridge, in the pair's own
		// directory, which the route takes. A proof keeps no tokens, so the
		// run names no cache for it to write and then remove.
		inputs = []string{"-pair", filepath.Dir(cell.Location), "-recipe", cell.Recipe.String(), "-batch", codecBatch}
	case at < 0:
		inputs = append(inputs, "-recipe", cell.Recipe.String())
	case cell.Grounding == motGrounding:
		roots, err := dataroot.Resolve()
		if err != nil {
			return nil, err
		}
		inputs = append(inputs, "-fixtures", referenceFixtures(roots))
	case cell.Grounding == hybridGrounding:
		inputs = []string{"-model", cell.Location}
	case cell.Grounding == mossGrounding:
		// A pipeline's weights are in its components, so the catalog's file
		// says less than the directory recorded for it.
		inputs = []string{"-model", cell.Directory}
	case cell.Grounding == denseGrounding:
		inputs = append(inputs, "-recipe", cell.Recipe.String())
	case cell.Grounding == ditGrounding && filepath.Base(cell.Location) == ditWeights:
		inputs = []string{"-model-dir", filepath.Dir(cell.Location)}
	case cell.Grounding == ditGrounding && cell.Conditioning == "":
		return nil, errors.New("a raw DiT checkpoint trains against a video stack directory no other training activation names")
	case cell.Grounding == ditGrounding:
		inputs = []string{"-model-dir", cell.Conditioning, "-checkpoint", cell.Location}
	}
	args = append([]string{"run", "./cmd/train"}, route.arguments...)
	// The preview names a caller-chosen output; acquisition replaces it with
	// its own private directory before starting the producer.
	args = append(append(args, "-out", "checkpoint"), inputs...)
	return args, nil
}
