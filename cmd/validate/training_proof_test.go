package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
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

// TestEveryScorecardCellHasABoundCommandOrIsRetired holds every proof the
// scorecard waits on to a command that re-acquires it into the selected store,
// or to a declared reason the measurement run does not run it. A training
// recipe is proved by the command its run recorded in it, given -proof, so
// that the run keeps no file of the checkpoint it trains, whose identity is all
// its claim reads (TestEveryTrainingProofRunsFromItsRecipe holds each kind). A
// reward objective is proved by a reward session the operator starts, as the
// instruction pilot's sessions and a workbench's reward run are, and the
// measurement run has no bounded run to start for it: its cell is filed as the
// operator's with that reason, which the run prints, and is not run; its
// recipe and activation stay as they are. A recipe that keeps no command, of a
// kind no reason is declared for, still runs and binds nothing, so the run
// fails rather than pass over it. Each projection recipe passed a verification
// the reader names from its gate alone: an exact verification whose plan ran
// the committed suite re-runs it through recipe verify -reverify against the
// projector its activation binds, one the E4B serving producer published
// against the committed oracle re-runs recipe verify's protocol acceptance of
// the committed protocol input against that projector into the selected
// store, and an exact verification of another suite grounds nothing.
func TestEveryScorecardCellHasABoundCommandOrIsRetired(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	ctx, root, models := t.Context(), testcheck.RepoRoot(t), roots.Models
	selected := filepath.Join("C:/stores/selected", "overgodb-store")
	publish := func(content artifact.Content, err error) artifact.ID {
		t.Helper()
		if err == nil {
			_, err = artifact.Publish(ctx, store, artifact.Batch{Key: content.Descriptor.ID.String(), Contents: []artifact.Content{content}})
		}
		testcheck.NoError(t, err)
		return content.Descriptor.ID
	}
	trained := func(name, weights string, kind trainingprogram.ObjectiveKind, metric trainingprogram.EvaluationMetric, modality recipecontract.Modality) ModelValidation {
		profile := testutil.ArtifactID(t, artifact.KindProfile, name)
		objective := testcheck.Must(trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{
			Name: name, Kind: kind,
			Signature: recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{modality}, Outputs: []recipecontract.Modality{modality}},
			Dataset:   testutil.ArtifactID(t, artifact.KindDataset, name), Split: testutil.ArtifactID(t, artifact.KindDatasetShard, name),
			Processors: []artifact.ID{profile}, Loss: profile, Evaluation: profile, Metric: metric,
			Evidence: []artifact.ID{testutil.ArtifactID(t, artifact.KindEvidence, name)}, Authority: trainingprogram.ObjectiveApproved,
		}))(t)
		model, objectiveID := testutil.ArtifactID(t, artifact.KindModel, name), publish(objective.Content())
		definition := testcheck.Must(recipe.NewDefinitionWithDependencies(recipe.TaskTraining,
			[]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: model}, {Role: recipe.DependencyObjective, Artifact: objectiveID}},
			[]recipe.Node{{ID: "optimize", Module: "training.optimize", Placement: recipe.PlacementHost}}, nil, nil,
			[]recipe.Output{{Name: "checkpoint", Data: recipe.DataCheckpoint, Source: recipe.Endpoint{Node: "optimize", Port: "checkpoint"}}}))(t)
		return ModelValidation{
			Model: model, ModelName: name, Location: filepath.Join(models, name, weights),
			Kind: recipe.TaskTraining, Validation: trainingProof, Recipe: publish(definition.ArtifactContent()),
		}
	}
	training := func(name, weights string) ModelValidation {
		return trained(name, weights, trainingprogram.ObjectiveTokenPrediction, trainingprogram.MetricTokenAccuracy, recipecontract.ModalityText)
	}
	// The objective's run recorded its command in the recipe it verified; the unrecorded recipe's run recorded none.
	const registered = "objective.registered.text-text"
	objective, unrecorded := training("Qwen05", "model.safetensors"), training("Unrecorded", "model.safetensors")
	testcheck.NoError(t, trainingworkflow.RecordedCommand{Args: []string{
		"-objective", registered, "-seq", "128", "-freeze-lexical", "-model", filepath.Dir(objective.Location), "-recipe", objective.Recipe.String(),
		"-out", filepath.Join(roots.Checkpoints, "qwen05"), "-steps", "40",
	}}.Record(ctx, store, objective.Recipe))
	// The reward cell is shaped as the instruction pilot's is, a reward objective
	// on a GGUF whose session recorded no command: the measurement run binds no
	// proof run for its kind.
	reward := trained("Pilot", "pilot.gguf",
		trainingprogram.ObjectiveGRPO, trainingprogram.MetricTokenAccuracy, recipecontract.ModalityText)

	projectorPaths := map[string]string{}
	projection := func(name, evidence string) ModelValidation {
		key := "fixture/projection/" + name
		modelWeights, projectorWeights := []byte(name+" model weights"), []byte(name+" projector weights")
		modelComponent := testutil.ArtifactBytesID(t, artifact.KindTensorSet, modelWeights)
		projectorComponent := testutil.ArtifactBytesID(t, artifact.KindTensorSet, projectorWeights)
		directory := filepath.Join(models, name)
		modelPath, projectorPath := filepath.Join(directory, "model.gguf"), filepath.Join(directory, "mmproj.gguf")
		testcheck.NoError(t, os.MkdirAll(directory, 0o755))
		for path, payload := range map[string][]byte{modelPath: modelWeights, projectorPath: projectorWeights} {
			testcheck.NoError(t, os.WriteFile(path, payload, 0o600))
		}
		model := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: modelComponent}}))(t)
		projector := testcheck.Must(artifact.NewManifest(artifact.KindProjector, []artifact.Component{{Role: artifact.ComponentWeights, Name: "weights", Artifact: projectorComponent}}))(t)
		if _, err := artifact.CommitBatch(ctx, store, artifact.Batch{
			Key: key + "/facts",
			Artifacts: []artifact.Descriptor{
				{ID: modelComponent, Size: uint64(len(modelWeights))}, {ID: projectorComponent, Size: uint64(len(projectorWeights))},
			},
			Manifests: []artifact.Manifest{model, projector},
			Locations: []artifact.LocationEvent{
				{Location: artifact.Location{Artifact: modelComponent, Kind: artifact.LocationFile, Value: modelPath}, Action: artifact.LocationAdd},
				{Location: artifact.Location{Artifact: projectorComponent, Kind: artifact.LocationFile, Value: projectorPath}, Action: artifact.LocationAdd},
			},
		}); err != nil {
			t.Fatal(err)
		}
		definition := testcheck.Must(modelrecipe.ProjectionDefinition(model.ID, projector.ID, artifact.ID{}, recipe.DataImage))(t)
		testcheck.NoError(t, modelrecipetest.PublishActivation(ctx, store, key, definition))
		environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: key, OS: "test", Arch: "test", Device: "host", Backend: "go", Driver: "test"}))(t)
		environmentBatch, err := environment.Batch(key + "/environment")
		if err == nil {
			_, err = artifact.CommitBatch(ctx, store, environmentBatch)
		}
		testcheck.NoError(t, err)
		gate := testcheck.Must(runrecord.NewGateRecord(definition.ID, environment.ID, fixtureCommit, runrecord.OutcomeSucceeded, "", 1, []runrecord.GateStep{{
			Name: "candidate-execution", Phase: runrecord.PhaseTest, Outcome: runrecord.StepSucceeded, DurationNS: 1, Evidence: evidence,
		}}))(t)
		gateBatch, err := gate.Batch(key + "/gate")
		if err == nil {
			_, err = artifact.CommitBatch(ctx, store, gateBatch)
		}
		testcheck.NoError(t, err)
		projectorPaths[name] = projectorPath
		return ModelValidation{
			Model: model.ID, ModelName: name, Location: modelPath,
			Kind: recipe.TaskProjection, Validation: projectionProof, Recipe: definition.ID,
		}
	}
	exactRan := func(suite evaluation.ExactSuite) string {
		compiled := testcheck.Must(evaluation.CompileExact(suite))(t)
		environment := testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t)
		plan := testcheck.Must(evaluation.BindExact(compiled, evaluation.ExactAuthorities{
			ModelDefinition: testutil.ArtifactID(t, artifact.KindModelDefinition, "exact"), RuntimeRecipe: testutil.ArtifactID(t, artifact.KindRecipe, "exact"),
			CodeCommit: fixtureCommit, Environment: environment,
			Execution: evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident},
		}))(t)
		return exactPlan + publish(plan.Content()).String() + ";report=" + testutil.ArtifactID(t, artifact.KindEvaluation, "exact").String() + ";cases=" + strconv.Itoa(len(suite.Cases))
	}
	var suite evaluation.ExactSuite
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join(root, filepath.FromSlash(projectionSuites[0])), &suite))
	exact := projection("Qwen27", exactRan(suite))
	oracle := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(protocolOracle))))(t)
	protocol := projection("E4B", fmt.Sprintf("%s%x;model_definition=%s;cases=18", protocolNames, sha256.Sum256(oracle), testutil.ArtifactID(t, artifact.KindModelDefinition, "e4b")))
	suite.Cases = slices.Clone(suite.Cases)
	suite.Cases[0].Text += " but another answer"
	otherSuite := projection("OtherSuite", exactRan(suite))

	cells := []ModelValidation{unrecorded, objective, reward, exact, protocol, otherSuite}
	for _, task := range []recipe.Task{
		recipe.TaskImageGen, recipe.TaskVideoGen, recipe.TaskSpeech, recipe.TaskTranscription,
		recipe.TaskVQA, recipe.TaskSeq2Seq, recipe.TaskForecast, recipe.TaskTabular, recipe.TaskImageEmbedding, recipe.TaskReconstruction,
	} {
		for _, validation := range kindValidation(task) {
			cells = append(cells, ModelValidation{
				Model: testutil.ArtifactID(t, artifact.KindModel, string(task)), ModelName: string(task),
				Location: "C:/models/" + string(task) + "/model.safetensors", Directory: "C:/models/" + string(task),
				Kind: task, Validation: validation, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, string(task)),
			})
		}
	}
	testcheck.NoError(t, groundTraining(ctx, store, cells))
	testcheck.NoError(t, groundProjection(ctx, root, store, cells))
	plan := SelectValidation(Inputs{Registered: cells})
	// Every proof runs but the reward recipe's, which is left to the operator
	// with its reason, and the run says so.
	if len(plan.Run) != len(cells)-1 || len(plan.OperatorOwned) != 1 || plan.OperatorOwned[0].ModelName != reward.ModelName ||
		!strings.Contains(plan.OperatorOwned[0].Reason, "reward recipe") {
		t.Errorf("the run takes %d of %d proofs and leaves the operator %+v, want every proof run but %s's, and that one left to the operator as a reward recipe",
			len(plan.Run), len(cells), plan.OperatorOwned, reward.ModelName)
	}
	var printed bytes.Buffer
	testcheck.NoError(t, executeRun(ctx, &printed, root, selected, nil, Plan{OperatorOwned: plan.OperatorOwned}, scopeCells))
	for _, owned := range plan.OperatorOwned {
		if !strings.Contains(printed.String(), owned.ModelName) || !strings.Contains(printed.String(), owned.Reason) {
			t.Errorf("the run printed %q, want %s named as not run, with its reason %q", printed.String(), owned.ModelName, owned.Reason)
		}
	}

	// A recipe that keeps no command, of a kind with no declared reason, still runs and still refuses.
	refusals := map[string]string{
		unrecorded.ModelName: "keeps no command", otherSuite.ModelName: "no committed exact suite or protocol input grounds",
	}
	refusing := 0
	commands, environments := map[string][]string{}, map[string][]string{}
	wantEnv := dataroot.Env + "=" + filepath.Dir(selected)
	for _, sel := range plan.Run {
		name, args, env, err := cellCommand(sel.ModelValidation, selected)
		environments[sel.ModelName] = env
		if sel.ModelName == protocol.ModelName {
			want := []string{"run", "./cmd/recipe", "verify", "-task", string(recipe.TaskProjection), "-protocol",
				"-projector", projectorPaths[protocol.ModelName], "-input-file", e4bProtocol, "-reverify", protocol.Location}
			if err != nil || name != "go" || !slices.Equal(args, want) || !slices.Contains(env, wantEnv) {
				t.Fatalf("%s %s bound (%q, %v, %v) under %v, want the protocol acceptance %v re-verifying into the selected store", sel.ModelName, sel.Validation, name, args, err, env, want)
			}
			continue
		}
		if refusal, refused := refusals[sel.ModelName]; refused {
			if err == nil || !strings.Contains(err.Error(), refusal) {
				t.Fatalf("%s %s bound (%v, %v), want the refusal that it %s", sel.ModelName, sel.Validation, args, err, refusal)
			}
			refusing++
			continue
		}
		if err != nil || name != "go" || !slices.Contains(env, wantEnv) || slices.Contains(args, "-repo") || slices.Contains(args, "-store") {
			t.Errorf("%s %s bound (%q, %v, %v, %v), want a command into the selected store via %s without -repo/-store", sel.ModelName, sel.Validation, name, args, env, err, dataroot.Env)
			continue
		}
		commands[sel.ModelName] = args
	}
	if refusing != len(refusals) {
		t.Errorf("%d of the %d proofs nothing grounds were run and refused, want each of them: a cell without a command or a reason must fail the run", refusing, len(refusals))
	}
	flag := func(model, name string) string {
		args := commands[model]
		if at := slices.Index(args, name); at >= 0 && at+1 < len(args) {
			return args[at+1]
		}
		return ""
	}
	// The objective's proof run re-runs the command its recipe keeps, bounded to the proof's steps, lexically frozen as
	// its run was, publishing to a caller-chosen output and given -proof, so it writes no checkpoint that the run then
	// removes.
	for name, value := range map[string]string{
		"-objective": registered, "-recipe": objective.Recipe.String(), "-model": filepath.Dir(objective.Location), "-steps": routeSteps, "-out": "checkpoint",
	} {
		if got := flag(objective.ModelName, name); got != value {
			t.Errorf("%s runs %s %q, want %q: %v", objective.ModelName, name, got, value, commands[objective.ModelName])
		}
	}
	if proof := commands[objective.ModelName]; !slices.Contains(proof, "-proof") || !slices.Contains(proof, "-freeze-lexical") {
		t.Errorf("%s runs %v, want a lexically frozen -objective proof run", objective.ModelName, proof)
	}
	verify := commands[exact.ModelName]
	for name, value := range map[string]string{
		"run": "./cmd/recipe", "-task": string(recipe.TaskProjection), "-projector": projectorPaths[exact.ModelName], "-input-file": projectionSuites[0],
	} {
		if got := flag(exact.ModelName, name); got != value {
			t.Errorf("%s runs %s %q, want %q: %v", exact.ModelName, name, got, value, verify)
		}
	}
	if !slices.Contains(verify, "-reverify") || verify[len(verify)-1] != exact.Location {
		t.Errorf("%s runs %v, want its exact suite to re-verify the active recipe on its model", exact.ModelName, verify)
	}
	// A selected cell keeps its recipe even if another invocation replaces
	// the active alias before its proof is read.
	definition := testcheck.Must(recipe.RequireDefinition(ctx, store, objective.Recipe))(t)
	testutil.PublishArtifact(t, store, objective.Model)
	for _, placement := range []recipe.Placement{recipe.PlacementHost, recipe.PlacementDevice} {
		nodes := slices.Clone(definition.Nodes)
		nodes[0].Placement = placement
		active := testcheck.Must(recipe.NewDefinitionWithDependencies(definition.Task, definition.Dependencies,
			nodes, definition.Edges, definition.Inputs, definition.Outputs))(t)
		if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/proof/"+string(placement)+"/candidate", active); err != nil {
			t.Fatal(err)
		}
		verification := testcheck.Must(modelrecipetest.PublishVerification(ctx, store, "fixture/proof/"+string(placement), active.ID))(t)
		testcheck.NoError(t, modelrecipe.ActivateCapability(ctx, store, active, verification, recipe.EvidenceVerified, "proof selection fixture"))
		current := objective
		current.Recipe = active.ID
		selections := []ModelValidation{objective}
		if current.Recipe != objective.Recipe {
			selections = append(selections, current)
		}
		for _, cell := range selections {
			t.Run(string(placement)+"/"+cell.Recipe.String(), func(t *testing.T) {
				cost := testcheck.Must(proofCost(ctx, store, cell))(t)
				if cell.Recipe != active.ID {
					if cost != 0 {
						t.Fatalf("another recipe supplied selected proof: cost %d", cost)
					}
					return
				}
				run, err := runrecord.RequireRun(ctx, store, verification.Run)
				if err != nil || cost != int64(run.MeasuredNS) {
					t.Fatalf("selected proof cost = (%d, %v), want run %s's %d", cost, err, run.ID, run.MeasuredNS)
				}
			})
		}
	}
}
