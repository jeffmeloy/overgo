package main

import (
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// fixtureCommit is the commit a fixture verification ran at.
const fixtureCommit = "0123456789abcdef0123456789abcdef01234567"

// TestEveryTrainingProofRunsFromItsRecipe holds every training proof to the command its recipe keeps, the run that
// verified it, whatever the model or modality. For each kind of training the data root holds (2026-12-10): a token
// objective through the caption projector (vision-bridge-9b), the MoT and hybrid-stack routes, an objective and the
// dense workflow; a flow objective through the dit route on a video stack and on a raw checkpoint against one, and
// through the moss route; a picture objective through the codec route; and a table objective through the tabular
// route. Each proof is that command as the run gave it, each path under the data root where the store's data root
// holds it, without the run's own output folder, step count and -proof, a bool that takes no argument after it
// (SQA-715), bounded to the proof's steps, given -proof and published to the acquisition's folder. A recipe trained
// before runs recorded into the store is proved from the command its run wrote beside its checkpoint; one that keeps
// none is refused, naming the recipe and how it is given one, or is the operator's where its kind is: a reward recipe,
// which the operator's sessions verify. Proofs had routed by the objective's kind and the committed data a route's
// recipe read, each route's inputs written in validate by hand; the caption projector had none there, so
// vision-bridge-9b's proofs refused the Linux baseline's preflight, and a measurement on any machine was let stand for
// them (MeasuredAnywhere, 2026-12-09).
func TestEveryTrainingProofRunsFromItsRecipe(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	root := t.TempDir()
	// The committed suites and oracle a projection proof's binding reads.
	for _, suite := range projectionSuites {
		testcheck.WriteTextFile(t, root, suite, "{}\n")
	}
	testcheck.WriteTextFile(t, root, protocolOracle, "fixture\n")
	testcheck.WriteTextFile(t, root, e4bProtocol, "fixture\n")
	publish := func(content artifact.Content, err error) artifact.ID {
		t.Helper()
		testcheck.NoError(t, err)
		_, err = artifact.Publish(ctx, store, artifact.Batch{Key: content.Descriptor.ID.String(), Contents: []artifact.Content{content}})
		testcheck.NoError(t, err)
		return content.Descriptor.ID
	}
	// trained is the training cell of a recipe whose objective is of kind over modality, for the model whose weights are
	// at location, registered from directory where it names one.
	trained := func(name string, kind trainingprogram.ObjectiveKind, metric trainingprogram.EvaluationMetric, modality recipecontract.Modality, location, directory string) ModelValidation {
		t.Helper()
		profile := testutil.ArtifactID(t, artifact.KindProfile, name)
		objective := testcheck.Must(trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{
			Name: name, Kind: kind,
			Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{modality}, Outputs: []recipecontract.Modality{modality}},
			Dataset:   testutil.ArtifactID(t, artifact.KindDataset, name), Split: testutil.ArtifactID(t, artifact.KindDatasetShard, name),
			Processors: []artifact.ID{profile}, Loss: profile, Evaluation: profile, Metric: metric,
			Evidence: []artifact.ID{testutil.ArtifactID(t, artifact.KindEvidence, name)}, Authority: trainingprogram.ObjectiveApproved,
		}))(t)
		model := testutil.ArtifactID(t, artifact.KindModel, name)
		definition := testcheck.Must(recipe.NewDefinitionWithDependencies(recipe.TaskTraining,
			[]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: model}, {Role: recipe.DependencyObjective, Artifact: publish(objective.Content())}},
			[]recipe.Node{{ID: "optimize", Module: "training.optimize", Placement: recipe.PlacementHost}}, nil, nil,
			[]recipe.Output{{Name: "checkpoint", Data: recipe.DataCheckpoint, Source: recipe.Endpoint{Node: "optimize", Port: "checkpoint"}}}))(t)
		return ModelValidation{
			Model: model, ModelName: name, Location: location, Directory: directory,
			Kind: recipe.TaskTraining, Validation: trainingProof, Recipe: publish(definition.ArtifactContent()),
		}
	}
	token := func(name, location, directory string) ModelValidation {
		return trained(name, trainingprogram.ObjectiveTokenPrediction, trainingprogram.MetricTokenAccuracy, recipecontract.ModalityText, location, directory)
	}
	flow := func(name, location, directory string) ModelValidation {
		return trained(name, trainingprogram.ObjectiveFlowMatching, trainingprogram.MetricImagePSNRUnit, recipecontract.ModalityImage, location, directory)
	}
	bridge, wan, moss := filepath.Join(roots.Checkpoints, "vision-bridge-9b", "seed-3"), filepath.Join(roots.Models, "Wan2.1-T2V-1.3B"), filepath.Join(roots.Models, "MOSS-Image-SFT")
	rxbrain, edit := filepath.Join(roots.Models, "Hy-Embodied-RxBrain-1.0"), filepath.Join(roots.Models, "LiveEdit", "bid-diffusion_009200.pt")
	qwen, qwen35 := filepath.Join(roots.Models, "Qwen2.5-0.5B"), filepath.Join(roots.Checkpoints, "overgo-hfconvert", "Qwen3.5-4B-f16.gguf")
	pair, tabfm := filepath.Join(roots.Models, "webssl-dino-to-rae-bridge"), filepath.Join(roots.Models, "tabfm-1.0.0-pytorch")
	captioned := token("vision-bridge-9b", filepath.Join(bridge, "model.safetensors"), "")
	objective, dense := token("Qwen2.5-0.5B", filepath.Join(qwen, "model.safetensors"), ""), token("Qwen2.5-0.5B-dense", filepath.Join(qwen, "model.safetensors"), "")
	pictured := trained("webssl-dino-to-rae-bridge", trainingprogram.ObjectiveImageLatent, trainingprogram.MetricImagePSNRUnit, recipecontract.ModalityImage,
		filepath.Join(pair, "encoder_bridge.safetensors"), "")
	tabled := trained("tabfm-1.0.0-pytorch", trainingprogram.ObjectiveTablePrediction, trainingprogram.MetricTableAccuracy, recipecontract.ModalityTable,
		filepath.Join(tabfm, "classification", "model.safetensors"), "")
	// Each run's command: its route, the bounds the run set itself, which its proof sets anew, then the arguments its
	// proof keeps; besideWeights marks a run before runs recorded into the store, which wrote it beside its checkpoint.
	proofs := []struct {
		cell          ModelValidation
		route         string
		kept, bounds  []string
		besideWeights bool
	}{
		{cell: captioned, route: "caption-projector", kept: []string{
			"-capture", filepath.Join(roots.Datasets, "vision-bridge-9b", "samples.json"), "-placeholder", "<|image_pad|>",
			"-from", filepath.Join(bridge, "start.safetensors"), "-start", "mean", "-batch", "8", "-held", "2", "-seed", "3",
		}, bounds: []string{"-steps", "450", "-out", bridge}},
		{cell: flow("Wan2.1-T2V-1.3B", filepath.Join(wan, "diffusion_pytorch_model.safetensors"), ""), route: "dit",
			kept: []string{"-fixtures", "fixtures/wan", "-schedule-index", "0", "-max-wall", "60m", "-model-dir", wan}},
		{cell: flow("LiveEdit", edit, ""), route: "dit",
			kept:   []string{"-fixtures", "fixtures/wan", "-schedule-index", "0", "-model-dir", wan, "-checkpoint", edit},
			bounds: []string{"-out=" + filepath.Dir(edit), "-steps=9200"}},
		{cell: token("Hy-Embodied-RxBrain-1.0", filepath.Join(rxbrain, "model-00001-of-00003.safetensors"), rxbrain), route: "mot",
			kept:   []string{"-binding", "rxbrain", "-max-wall", "30m", "-model", rxbrain, "-fixtures", filepath.Join(roots.References(), "fixtures")},
			bounds: []string{"-proof"}, besideWeights: true},
		{cell: token("Qwen3.5-4B", qwen35, ""), route: "hybrid-stack", kept: []string{"-lane", "layer-streamed", "-max-wall", "120m", "-model", qwen35}},
		{cell: flow("MOSS-Image-SFT", filepath.Join(moss, "transformer", "diffusion_pytorch_model.safetensors"), moss), route: "moss",
			kept: []string{"-pictures", "fixtures/moss/training-pictures/pictures.tsv", "-size", "64", "-max-wall", "30m", "-model", moss}},
		{cell: objective, kept: []string{
			"-objective", "objective.registered.text-text", "-seq", "128", "-max-wall", "10m", "-freeze-lexical", "-model", qwen, "-recipe", objective.Recipe.String(),
		}, bounds: []string{"-out", filepath.Join(roots.Checkpoints, "qwen2.5-0.5b-heldout"), "-steps", "40"}},
		{cell: dense, kept: []string{
			"-dataset", "docs/verification/dense-training-stimulus.txt", "-seq", "128", "-freeze-lexical", "-model", qwen, "-recipe", dense.Recipe.String(),
		}, bounds: []string{"-steps", "1", "-out", filepath.Join(roots.Checkpoints, "qwen2.5-0.5b-wikitext2")}},
		{cell: pictured, route: "codec", kept: []string{
			"-objective", "objective.registered.image-image", "-pair", pair, "-recipe", pictured.Recipe.String(), "-batch", "2",
		}, bounds: []string{"-out", filepath.Join(roots.Checkpoints, "webssl-dino-to-rae-bridge-codec")}},
		{cell: tabled, route: "tabular", kept: []string{
			"-objective", "objective.registered.table-table", "-model", tabfm, "-recipe", tabled.Recipe.String(),
		}, bounds: []string{"-out", filepath.Join(roots.Checkpoints, "credit_g_context_out")}},
	}
	cells := make([]ModelValidation, 0, len(proofs)+2)
	for _, proof := range proofs {
		command := trainingworkflow.RecordedCommand{Route: proof.route, Args: slices.Concat(proof.bounds, proof.kept)}
		if proof.besideWeights {
			testcheck.WriteTextFile(t, cellFolder(proof.cell), "training-command.json", string(testcheck.Must(json.Marshal(command))(t)))
		} else {
			testcheck.NoError(t, command.Record(ctx, store, proof.cell.Recipe))
		}
		cells = append(cells, proof.cell)
	}
	unrecorded := token("Unrecorded", filepath.Join(roots.Models, "Unrecorded", "model.safetensors"), "")
	rewarded := trained("Pilot", trainingprogram.ObjectiveGRPO, trainingprogram.MetricTokenAccuracy, recipecontract.ModalityText, filepath.Join(roots.Models, "pilot.gguf"), "")
	cells = append(cells, unrecorded, rewarded)

	if err := bindCells(ctx, root, store, cells); err != nil {
		t.Errorf("binding the training proofs: %v", err)
	}
	for index, proof := range proofs {
		name, args, environment, err := cellCommand(cells[index], roots.Store)
		want := []string{"run", "./cmd/train"}
		if proof.route != "" {
			want = append(want, "-route", proof.route)
		}
		want = append(append(want, proof.kept...), "-proof", "-steps", routeSteps, "-out", "checkpoint")
		if err != nil || name != "go" || !slices.Equal(args, want) || !slices.Contains(environment, dataroot.Env+"="+filepath.Dir(roots.Store)) {
			t.Errorf("%s's proof runs %s %q under %q (%v); want go %q into the selected store, the command its recipe keeps", proof.cell.ModelName, name, args, environment, err, want)
		}
	}
	plan := SelectValidation(Inputs{Registered: cells})
	if len(plan.OperatorOwned) != 1 || plan.OperatorOwned[0].Recipe != rewarded.Recipe || !strings.Contains(plan.OperatorOwned[0].Reason, "reward recipe") {
		t.Errorf("the run leaves the operator %+v; want the reward recipe alone, which keeps no command, with its reason", plan.OperatorOwned)
	}
	_, _, _, err := cellCommand(cells[len(proofs)], roots.Store)
	for _, said := range []string{unrecorded.Recipe.String(), "keeps no command", "records its command in it"} {
		if err == nil || !strings.Contains(err.Error(), said) {
			t.Errorf("a proof whose recipe keeps no command is refused with %v; want it to say %q", err, said)
		}
	}
}
