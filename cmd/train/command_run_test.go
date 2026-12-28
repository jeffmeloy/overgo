package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/densecausal"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
	"overgo/internal/workflowrecipe"
)

// commandChildEnvironment, set in a child of this test binary, has the child
// run as the training command would, in the way its value names, and run no
// test.
const commandChildEnvironment = "OVERGO_TEST_TRAIN_COMMAND"

const (
	// childStandIn runs the command's own main with a device trainer that
	// steps on no gradient, so a run off the host needs no graphics card. It
	// prints childStartedLine once the command takes an interrupt as a request
	// to end (armed), so what it prints is more than its error, and a starter
	// that stops it at that line reaches a command that ends by its own hand.
	childStandIn     = "stand-in"
	childStartedLine = "the stand-in training command started"
	// childAnnouncesStoreWait is childStandIn that also prints storeWaitLine
	// once the command is waiting for the store's writer lock.
	childAnnouncesStoreWait = "stand-in that announces its wait for the store"
	storeWaitLine           = "the stand-in training command is waiting for the store's writer lock"
	// childDevice runs the command's own main as it is built.
	childDevice = "device"
	// childFails prints childFailureLine and ends with childFailureStatus,
	// writing no error file, as a command that dies outside its own error
	// path does.
	childFails         = "fails"
	childFailureLine   = "the stand-in training command gave up"
	childFailureStatus = 3
	// childOfAnotherBuild ends well and hands back no steps, as a training
	// command built before it handed its steps back does.
	childOfAnotherBuild = "another build"
	childStepsOnly      = "steps without trace"
	// childLeavesNoCheckpoint hands back steps, none of them, and ends well
	// with nothing published. rewardStepsVariable is the variable a starter
	// names the file for the steps by, spelled out here because a starter and
	// a command built apart agree on nothing but the name.
	childLeavesNoCheckpoint = "no checkpoint"
	rewardStepsVariable     = "OVERGO_TRAIN_REWARD_STEPS"
	// childUnrevisioned runs the command's own main as a build whose code revision cannot be named, as one from a
	// modified tree, giving unrevisionedReason.
	childUnrevisioned  = "unrevisioned"
	unrevisionedReason = "the stand-in command's tree has uncommitted changes"
)

// TestMain runs the tests, or, in a child a test started as the training
// command, the command: its own main over the arguments it was started with,
// so the flags a starter renders are the flags the command parses.
func TestMain(m *testing.M) {
	switch os.Getenv(commandChildEnvironment) {
	case "":
		os.Exit(m.Run())
	case childFails:
		fmt.Fprintln(os.Stderr, childFailureLine)
		os.Exit(childFailureStatus)
	case childOfAnotherBuild:
		os.Exit(0)
	case childStepsOnly, childLeavesNoCheckpoint:
		handoff := `{"Steps":[],"Trace":{}}`
		if os.Getenv(commandChildEnvironment) == childStepsOnly {
			handoff = "[]"
		}
		if err := os.WriteFile(os.Getenv(rewardStepsVariable), []byte(handoff), clioptions.PrivateFileMode); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	case childAnnouncesStoreWait:
		go announceStoreWait()
		fallthrough
	case childStandIn:
		armed = func() { fmt.Fprintln(os.Stderr, childStartedLine) }
		denseDevice = stepsOnNoGradient
	case childUnrevisioned:
		codeRevision = func(string) (string, error) { return "", errors.New(unrevisionedReason) }
	}
	main()
	// main returns only when the command succeeded.
	os.Exit(0)
}

// announceStoreWait prints storeWaitLine once the command is inside the wait
// for the store's writer lock. It reads that off the goroutines' stacks: the
// command prints nothing of its own before it has opened the store, and a
// command that did not wait for the lock never gets there.
func announceStoreWait() {
	stacks := make([]byte, 1<<20)
	for !bytes.Contains(stacks[:runtime.Stack(stacks, true)], []byte("processlock.AcquireContext")) {
		runtime.Gosched()
	}
	fmt.Fprintln(os.Stderr, storeWaitLine)
}

// standInLoss is the loss stepsOnNoGradient reports for each group it steps on.
const standInLoss = 0.25

// stepsOnNoGradient stands in for the device trainer: it steps the optimizer
// once for each group with a weight and passes a group with none.
func stepsOnNoGradient(model *densecausal.Model, groups [][]densecausal.WeightedSequence, learningRate, momentum float64, _ bool, resume *densecausal.TrainState, _ densecausal.TrainObserver, _ []trainingworkflow.RewardGroupCost) ([]float64, int, densecausal.TrainState, error) {
	update, err := model.NewDenseUpdate(learningRate, momentum, resume)
	if err != nil {
		return nil, 0, densecausal.TrainState{}, err
	}
	var losses []float64
	skipped := 0
	for _, group := range groups {
		if !slices.ContainsFunc(group, densecausal.WeightedSequence.Weighs) {
			skipped++
			continue
		}
		update.Step()
		losses = append(losses, standInLoss)
	}
	return losses, skipped, update.Snapshot(), nil
}

// rewardCommandFixture is what a workbench's reward run stands on: a store
// that holds an active reward recipe over a tiny model, the model's directory
// and a dataset of one group of answers already scored.
type rewardCommandFixture struct {
	root, storePath, model, dataset string
	store                           *overgodb.Store
	policy, recipe                  artifact.ID
}

func newRewardCommandFixture(t *testing.T) rewardCommandFixture {
	t.Helper()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	fixture := rewardCommandFixture{
		root:      roots.Checkpoints,
		storePath: roots.Store,
		model:     filepath.Join(roots.Models, "model"),
		dataset:   filepath.Join(roots.Datasets, "rollouts.jsonl"),
		store:     store,
	}
	weights, shapes := testutil.DenseCausalWeights(t, testutil.DenseCausalSpec{
		Vocab: 8, Hidden: 8, Heads: 2, HeadDim: 4, KVHeads: 1, Intermediate: 16, Layers: 1, Seed: 11,
	})
	testcheck.NoError(t, os.MkdirAll(fixture.model, 0o755))
	testcheck.NoError(t, safetensors.Save(filepath.Join(fixture.model, trainingprogram.CheckpointWeights), weights, shapes, nil))
	evaluator := testutil.ArtifactID(t, artifact.KindEvidence, "workbench reward evaluator")
	rows := fmt.Sprintf(`{"id":"candidate-a","group":"prompt-a","prompt":"ab","completion":"c","reward":1,"evaluator":"%[1]s"}`+"\n"+
		`{"id":"candidate-b","group":"prompt-a","prompt":"ab","completion":"d","reward":-1,"evaluator":"%[1]s"}`+"\n", evaluator)
	for path, document := range map[string]string{
		filepath.Join(fixture.model, "config.json"):    `{"model_type":"llama","num_attention_heads":2,"head_dim":4,"max_position_embeddings":16,"rope_theta":10000.0,"rms_norm_eps":1e-6,"tie_word_embeddings":true}`,
		filepath.Join(fixture.model, "tokenizer.json"): `{"model":{"type":"BPE","vocab":{"a":1,"b":2,"c":3,"d":4},"merges":[]}}`,
		fixture.dataset: rows,
	} {
		testcheck.NoError(t, os.WriteFile(path, []byte(document), 0o600))
	}
	weightsPath := testcheck.Must(trainingworkflow.IdentifyModelWeights(fixture.model))(t)
	var err error
	if fixture.policy, err = trainingworkflow.WeightsIdentity(weightsPath); err != nil {
		t.Fatal(err)
	}
	profile := func(name string) artifact.ID {
		return testutil.ArtifactID(t, artifact.KindProfile, "workbench reward "+name)
	}
	dataset := testutil.ArtifactID(t, artifact.KindDataset, rows)
	split := testutil.ArtifactID(t, artifact.KindDatasetShard, "all\x00"+rows)
	processor := testutil.ArtifactID(t, artifact.KindProfile, "overgo/training/grouped-rollout/v1")
	optimizerPolicy := trainingprogram.BuiltinOptimizerPolicy()
	policies := trainingprogram.PolicySpec{
		Precision: profile("precision"), Placement: profile("placement"), Memory: profile("memory"),
		Checkpoint: profile("checkpoint"), Evaluation: profile("evaluation"), Promotion: profile("promotion"),
		Optimizer: optimizerPolicy.ID,
	}
	loss, evidence := profile("loss"), testutil.ArtifactID(t, artifact.KindEvidence, "workbench reward evidence")
	objective := testcheck.Must(trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{
		Name: string(trainingprogram.ObjectiveGRPO), Kind: trainingprogram.ObjectiveGRPO,
		Signature: recipecontract.ModalitySignature{
			Inputs:  []recipecontract.Modality{recipecontract.ModalityText},
			Outputs: []recipecontract.Modality{recipecontract.ModalityText},
		},
		Dataset: dataset, Split: split, Processors: []artifact.ID{processor}, Loss: loss,
		Evaluation: policies.Evaluation, Metric: trainingprogram.MetricTokenAccuracy,
		Evidence: []artifact.ID{evidence}, Authority: trainingprogram.ObjectiveApproved,
	}))(t)
	policies.Objective = objective.ID
	objectiveContent := testcheck.Must(objective.Content())(t)
	optimizerContent := testcheck.Must(optimizerPolicy.Content())(t)
	var descriptors []artifact.Descriptor
	for _, id := range []artifact.ID{
		fixture.policy, dataset, split, processor, loss, evidence, evaluator, policies.Precision,
		policies.Placement, policies.Memory, policies.Checkpoint, policies.Evaluation, policies.Promotion,
	} {
		descriptors = append(descriptors, artifact.Descriptor{ID: id})
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "fixture/reward-command/authority", Artifacts: descriptors, Contents: []artifact.Content{objectiveContent, optimizerContent}}); err != nil {
		t.Fatal(err)
	}
	dependencies := append([]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: fixture.policy}}, modelrecipetest.PolicyDependencies(policies)...)
	dependencies = append(dependencies, recipe.Dependency{Role: recipe.DependencyEvaluator, Artifact: evaluator})
	edge := recipe.Connect
	definition := testcheck.Must(recipe.NewDefinitionWithDependencies(
		recipe.TaskTraining, dependencies,
		[]recipe.Node{
			{ID: "batch", Module: workflowrecipe.ModuleBatchRollout, Placement: recipe.PlacementHost},
			{ID: "policy", Module: workflowrecipe.ModuleScorePolicy, Placement: recipe.PlacementHost},
			{ID: "objective", Module: workflowrecipe.ModuleGRPOObjective, Placement: recipe.PlacementHost},
			{ID: "backward", Module: workflowrecipe.ModuleBackward, Placement: recipe.PlacementHost},
			{ID: "optimize", Module: workflowrecipe.ModuleOptimize, Placement: recipe.PlacementHost},
		},
		[]recipe.Edge{
			edge("batch", "batch", "policy", "batch"), edge("policy", "scores", "objective", "policy"),
			edge("objective", "loss", "backward", "loss"), edge("backward", "gradients", "optimize", "gradients"),
		}, nil,
		[]recipe.Output{{Name: "checkpoint", Data: recipe.DataCheckpoint, Source: recipe.Endpoint{Node: "optimize", Port: "checkpoint"}}},
	))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "fixture/reward-command/candidate", definition); err != nil {
		t.Fatal(err)
	}
	verification := testcheck.Must(modelrecipetest.PublishVerification(ctx, store, "fixture/reward-command/verification", definition.ID))(t)
	testcheck.NoError(t, modelrecipe.ActivateCapability(ctx, store, definition, verification, recipe.EvidenceVerified, "reward command fixture"))
	fixture.recipe = definition.ID
	return fixture
}

// request is the reward run a workbench hands the training command: of one
// step over the fixture's recipe, model and dataset, published under the name
// output, off the host and with its session recorded.
func (fixture rewardCommandFixture) request(output string) trainingworkflow.Request {
	return trainingworkflow.Request{
		Repository: fixture.store, Observations: fixture.store, Recipe: fixture.recipe,
		ModelDirectory: fixture.model, DatasetPath: fixture.dataset, OutputDirectory: filepath.Join(fixture.root, output), Steps: 1,
	}
}

// sessions is the training sessions the store holds under the fixture's
// recipe, read afresh, so that what another process recorded is seen.
func (fixture rewardCommandFixture) sessions(t *testing.T) []runrecord.ServingObservation {
	t.Helper()
	ctx := t.Context()
	testcheck.NoError(t, fixture.store.Refresh(ctx))
	dependents := testcheck.Must(fixture.store.Children(ctx, fixture.recipe))(t)
	var sessions []runrecord.ServingObservation
	for _, edge := range dependents {
		dependent, _, err := fixture.store.Artifact(ctx, edge.Child)
		testcheck.NoError(t, err)
		if dependent.Schema != runrecord.ServingObservationSchema {
			continue
		}
		observation := testcheck.Must(runrecord.RequireServingObservation(ctx, fixture.store, edge.Child))(t)
		if observation.Task == recipe.TaskTraining {
			sessions = append(sessions, observation)
		}
	}
	return sessions
}

// modelWeights loads the weights of the model a directory holds: the
// fixture's, or the one a run published.
func modelWeights(t *testing.T, directory string) map[string][]float32 {
	t.Helper()
	model := testcheck.Must(densecausal.Load(directory))(t)
	return model.Weights
}

// writeFunc is a writer that is one function.
type writeFunc func([]byte) (int, error)

func (write writeFunc) Write(data []byte) (int, error) { return write(data) }

// TestTrainingCommandRefusesRewardTrainingHeldToTheHost holds the training
// command's -host to what the host trains, which is no reward session. The
// child is this test binary run as the command over its own flags, its device
// trainer the stand-in, so a run that was not refused would train and end
// well.
//
// A run under a reward recipe with -host ends with the workflow's refusal,
// which names the weighted step, publishes nothing at -out, and leaves the
// session it was admitted as recorded as failed.
func TestTrainingCommandRefusesRewardTrainingHeldToTheHost(t *testing.T) {
	ctx := t.Context()
	fixture := newRewardCommandFixture(t)
	t.Setenv(commandChildEnvironment, childStandIn)
	// refused runs the command over the arguments and returns the status it
	// ended with and the error it wrote for its starter.
	refused := func(arguments ...string) (int, string) {
		t.Helper()
		written := filepath.Join(t.TempDir(), "error.txt")
		receipt := testcheck.Must(processcontrol.Run(ctx, processcontrol.Command{
			Path: os.Args[0], Args: arguments, Env: append(dataroot.EnvWith(os.Environ(), filepath.Dir(fixture.storePath)), clioptions.ErrorFileEnvironment+"="+written),
		}))(t)
		// A command that ended well wrote no error.
		refusal, _ := os.ReadFile(written)
		return receipt.ExitCode, string(refusal)
	}
	held := fixture.request("held")
	if status, refusal := refused("-recipe", held.Recipe.String(), "-model", held.ModelDirectory, "-dataset", held.DatasetPath,
		"-out", held.OutputDirectory, "-steps", "1", "-host"); status != 1 || !strings.Contains(refusal, "weighted step") || !strings.Contains(refusal, "held to the host") {
		t.Fatalf("a reward run with -host ended with status %d and %q; want it refused, since a reward session trains through the weighted step and the host has no reward trainer", status, refusal)
	}
	if _, err := os.Stat(held.OutputDirectory); !os.IsNotExist(err) {
		t.Fatalf("a reward run with -host left %s behind (%v); want nothing published by a run that was refused", held.OutputDirectory, err)
	}
	if sessions := fixture.sessions(t); len(sessions) != 1 || sessions[0].Outcome != runrecord.OutcomeFailed {
		t.Fatalf("after the refused run the store holds the training sessions %+v; want the one session the command admitted, recorded as failed", sessions)
	}
}

// TestTrainingCommandCancellationFlushesChildCoverage holds the training command a reward run starts to ending by its
// own hand when the run is cancelled at the child's first output, as the cancelled run of
// TestTrainingCommandRunsAWorkbenchRewardRun is, and when it is cancelled while the child waits for the store's writer
// lock. The child is this package's test binary built covered (processcontrol's coveredBuild under a covered run's
// folder) and run as the command's stand-in, its signals set up by the command's own main; the store's writer lock is
// held throughout, so it trains nothing. Each run comes back as the context's error, and its child, asked to end
// (processcontrol's Terminate, which waits for a covered child to exit), has written counters that name what it ran: the
// command's main, and the writer wait where it was stopped there. The stand-in had announced itself before main set its
// signals up, so a stop at its first output could kill it before they were, and the lane read
// TestTrainingCommandRunsAWorkbenchRewardRun as a test whose child's code is not known (SQA-814).
func TestTrainingCommandCancellationFlushesChildCoverage(t *testing.T) {
	ctx := t.Context()
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("train-cancel"))
	t.Setenv(quietmachine.HeldEnvironment, "")
	t.Setenv(processcontrol.CoverFolderEnvironment, t.TempDir())
	binary := filepath.Join(t.TempDir(), "train.test")
	if out, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: "go", Args: []string{"test", "-c", "-o", binary, "."}}); err != nil {
		t.Fatalf("building this package's test binary covered: %v: %s", err, out)
	}
	fixture := newRewardCommandFixture(t)
	held := testcheck.Must(processlock.AcquireContext(ctx, fixture.storePath+".lock", clioptions.PrivateFileMode))(t)
	defer held.Close()
	for _, leg := range []struct {
		name, child, stopAt string
		ran                 []string
	}{
		{"cancelled at its first output", childStandIn, "", []string{"cmd/train/main.go main"}},
		{"cancelled in the writer wait", childAnnouncesStoreWait, storeWaitLine, []string{"cmd/train/main.go main", "internal/processlock/lock_unix.go AcquireContext"}},
		{"cancelled at the machine gate", childStandIn, "train: waiting for a timed measurement", []string{"cmd/train/main.go main", "internal/quietmachine/quietmachine.go Run"}},
	} {
		if leg.stopAt == "train: waiting for a timed measurement" {
			release := testcheck.Must(processcontrol.HoldResource(quietmachine.ExclusiveGate(quietmachine.Current())))(t)
			defer func() { testcheck.NoError(t, release()) }()
		}
		folder := t.TempDir()
		t.Setenv(processcontrol.CoverFolderEnvironment, folder)
		t.Setenv(commandChildEnvironment, leg.child)
		cancelled, cancel := context.WithCancel(ctx)
		request := fixture.request("cancelled")
		request.Progress = writeFunc(func(data []byte) (int, error) {
			if bytes.Contains(data, []byte(leg.stopAt)) {
				cancel()
			}
			return len(data), nil
		})
		_, err := trainingworkflow.ExecuteInCommand(cancelled, binary, fixture.storePath, request)
		cancel()
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("a run %s = %v; want the context's error", leg.name, err)
		}
		ran := childFunctions(t, folder)
		for _, function := range leg.ran {
			if !slices.Contains(ran, function) {
				t.Errorf("the child of a run %s ran %d functions, as its counters say, not %s", leg.name, len(ran), function)
			}
		}
	}
}

// childFunctions are the functions of the module the one child a covered run started under folder executed, each by its
// file and name ("cmd/train/main.go main"), as the counters it wrote there as it ended say; a child killed before it
// could end writes none.
func childFunctions(t *testing.T, folder string) []string {
	t.Helper()
	started := strings.Fields(string(testcheck.Must(os.ReadFile(filepath.Join(folder, processcontrol.StartedFile)))(t)))
	if len(started) != 1 {
		t.Fatalf("the run named the children %v; want the one training command", started)
	}
	if counters, err := filepath.Glob(filepath.Join(folder, "covcounters.*."+started[0]+".*")); err != nil || len(counters) == 0 {
		t.Fatalf("the child %s wrote no counters (%v): it did not end by its own hand", started[0], err)
	}
	out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"tool", "covdata", "func", "-i=" + folder}})
	if err != nil {
		t.Fatalf("reading the child's counters: %v: %s", err, out)
	}
	var ran []string
	// "overgo/cmd/train/main.go:41:  main  50.0%": a function's file and line, its name, and the share of it that ran.
	for line := range strings.Lines(string(out)) {
		fields := strings.Fields(line)
		if len(fields) != 3 || fields[2] == "0.0%" {
			continue
		}
		if location, inModule := strings.CutPrefix(fields[0], "overgo/"); inModule {
			file, _, _ := strings.Cut(location, ":")
			ran = append(ran, file+" "+fields[1])
		}
	}
	return ran
}
