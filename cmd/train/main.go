// Command train executes native recipe-bound training; -route <name>, ahead
// of every other flag, runs a bounded family trainer (see trainRoutes).
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/strictjson"
	"overgo/internal/trainingprogram"
	"overgo/internal/trainingworkflow"
)

// defaultKeptCheckpoints is how many of the checkpoints -save-every writes the run
// keeps unless -keep-last names another number: the newest three.
const defaultKeptCheckpoints = 3

// denseDevice trains a dense-causal model on the device; the Windows build,
// which carries the CUDA worker, registers it.
var denseDevice trainingworkflow.DeviceTrainer

// measuredStore is the store whose trained models this run's end measures, empty for a run that keeps no model.
var measuredStore string

// armed runs once the command takes an interrupt or a SIGTERM as a request to end, before it reads a flag. A test's
// stand-in announces itself there (TestMain), so a starter that stops the child at its first output, as a cancelled
// reward run does, reaches a command that ends by its own hand and writes the coverage counters it holds: announced
// before main, the stop had landed first and killed the child, and its run was read as one whose child's code is not
// known (SQA-814).
var armed = func() {}

func main() {
	clioptions.MainNamed("train", func() error {
		// An interrupt or a SIGTERM ends every run cooperatively: a route's, the dense workflow's and an objective run's
		// training stops between updates, and the measurement after it, a child asked to end (processcontrol.SignalContext),
		// keeps what it measured; the measurement had run on a context no signal reached, and been killed (SQA-731).
		ctx, stop := processcontrol.SignalContext(context.Background())
		defer stop()
		armed()
		if err := quietmachine.Run(ctx, "train", os.Stderr, func() error { return run(ctx) }); err != nil {
			return err
		}
		measureTrained(ctx, measuredStore, os.Stdout, os.Stderr)
		return nil
	})
}

// measureTrained gives the model this run trained its one measurement, once the run is over, so the device and the quiet
// machine are free. The training stands whatever this does: a model not measured here is listed, and the next run of
// validate takes it up.
func measureTrained(ctx context.Context, store string, output, errors io.Writer) {
	if store == "" {
		return
	}
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path:   "go",
		Args:   []string{"run", "./cmd/validate", "-trained"},
		Env:    dataroot.EnvWith(os.Environ(), filepath.Dir(store)),
		Stdout: output,
		Stderr: errors,
	})
	if err == nil && receipt.ExitCode != 0 {
		err = fmt.Errorf("exit status %d", receipt.ExitCode)
	}
	if err != nil {
		fmt.Fprintf(errors, "train: the first measurement did not finish (%v); the model is listed, and the next run of validate takes it up\n", err)
	}
}

func run(ctx context.Context) error {
	if len(os.Args) > 1 && os.Args[1] == routeFlag {
		return runRoute(ctx, os.Args[2:])
	}
	var o trainingCommand
	o.flags()
	var checkpoint artifact.ID
	flag.Func("retention", "read a checkpoint artifact ID against its base on recorded suites, without training", func(value string) error {
		id, err := artifact.ParseID(value)
		if err != nil {
			return fmt.Errorf("checkpoint: %w", err)
		}
		if id.Kind() != artifact.KindCheckpoint {
			return fmt.Errorf("expected a checkpoint artifact ID")
		}
		checkpoint = id
		return nil
	})
	proof := proofFlag(flag.CommandLine)
	withObjective := clioptions.AddModeFlags(flag.CommandLine, os.Args[1:], o.inputFlags, o.objectiveFlags)
	flag.Parse()
	if checkpoint.Valid() {
		if flag.NFlag() != 1 || flag.NArg() != 0 {
			return fmt.Errorf("train: use -retention alone")
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		store, err := overgodb.OpenReadOnly(roots.Store)
		if err != nil {
			return err
		}
		defer store.Close()
		return reportRetention(ctx, store, os.Stdout, checkpoint)
	}
	o.objective.Proof = *proof
	return o.execute(ctx, withObjective)
}

// trainingCommand shares the model, output and execution bounds with objective runs.
type trainingCommand struct {
	objective                                      objectiveRun
	adapter                                        loraFlags
	dataset, resume, reference, preferenceMode     string
	bootstrapRecipe, previewDataset, audioManifest string
	scale, preferenceMargin                        float64
	measure                                        bool
}

func (o *trainingCommand) flags() {
	flag.StringVar(&o.objective.Model, "model", "", "model directory (safetensors + config.json + tokenizer.json)")
	flag.StringVar(&o.dataset, "dataset", "", "UTF-8 training dataset")
	flag.StringVar(&o.objective.Out, "out", "", "output directory for the trained checkpoint")
	flag.StringVar(&o.resume, "resume", "", "resume checkpoint directory")
	flag.StringVar(&o.reference, "reference", "", "frozen reference model directory for DPO")
	flag.Float64Var(&o.scale, "objective-scale", 0, "preference objective scale (DPO and its modes); the reward objective weighs a group by the order of its answers and takes none")
	flag.StringVar(&o.preferenceMode, "preference-mode", "", "DPO objective loss mode: empty for DPO's own, the reference-free simpo or orpo, or kto over unpaired completions (JSONL of id, group, prompt, completion and a boolean label, true for desirable)")
	flag.Float64Var(&o.preferenceMargin, "preference-margin", 0, "SimPO target reward margin")
	flag.IntVar(&o.objective.Steps, "steps", 0, "Muon update steps; omitted derives from dataset units")
	flag.IntVar(&o.objective.Sequence, "seq", 0, "maximum token sequence; omitted derives from model context")
	flag.BoolVar(&o.objective.Host, "host", false, "force host execution")
	flag.BoolVar(&o.objective.FreezeLexical, "freeze-lexical", false, "freeze tied embedding/head; requires CUDA resident training")
	flag.DurationVar(&o.objective.MaxWall, "max-wall", 0, "optional projected-wall bound")
	flag.StringVar(&o.objective.Recipe, "recipe", "", "active training recipe artifact ID")
	flag.BoolVar(&o.measure, "measure", true, "measure the trained model once when training ends (validate -trained); false leaves that to the next run of validate")
}

// inputFlags binds the optional speech and recipe bootstrap inputs.
func (o *trainingCommand) inputFlags(flags *flag.FlagSet) {
	flags.StringVar(&o.bootstrapRecipe, "bootstrap-recipe", "", "publish a token-training recipe for the model weights file at this path as a candidate, then exit; the first run under it that succeeds verifies and activates it")
	flags.StringVar(&o.previewDataset, "preview-dataset", "", "validate one speech training example from a source/split/policy JSON manifest without loading a model or updating parameters")
	flags.StringVar(&o.audioManifest, "audio-manifest", "", "CPU CTC adapter source-processing manifest; the active training recipe owns the registered dataset and split")
}

// objectiveFlags binds the adapter and checkpoint options of a registered objective.
func (o *trainingCommand) objectiveFlags(flags *flag.FlagSet) {
	flags.StringVar(&o.objective.Alias, "objective", "", "registered text objective alias: train on its training split, publish the trained model at -out and the held-out verdict that binds it (table and forecast objectives train through -route tabular and -route seriesforecast)")
	flags.IntVar(&o.adapter.Rank, "lora-rank", 0, "with -objective: train a LoRA adapter of this rank over the frozen model instead of the model, on the host; the adapter is written under -out/adapter as a Hugging Face PEFT directory")
	flags.Float64Var(&o.adapter.Alpha, "lora-alpha", 0, "with -lora-rank: the adapter's alpha, its scale being alpha over rank; omitted takes twice the rank")
	flags.StringVar(&o.adapter.Targets, "lora-targets", "", "with -lora-rank: comma-separated projections to adapt (q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj); omitted adapts all of them")
	flags.Uint64Var(&o.adapter.Seed, "lora-seed", 0, "with -lora-rank: seed of the adapter's initialization")
	flags.Float64Var(&o.objective.Average, "average", 0, "with -objective: keep a moving average of the trained weights, or of an adapter's factors, at this decay in (0, 1) (0.99 is usual), warmed up so a short run is not mostly its start, and publish the average as the trained model; runs on the host")
	flags.BoolVar(&o.adapter.RSLoRA, "lora-rslora", false, "with -lora-rank: rank-stabilized LoRA, each module scaled by alpha over the root of its rank rather than over its rank")
	flags.Float64Var(&o.adapter.Plus, "lora-plus", 0, "with -lora-rank: LoRA+, the up factor learning this many times faster than the down factor (1 or more); omitted is plain LoRA")
	flags.IntVar(&o.objective.SaveEvery, "save-every", 0, "with -objective: save a checkpoint beside -out (out-step-000040) after every this many updates but the last, on the host")
	flags.IntVar(&o.objective.Keep, "keep-last", defaultKeptCheckpoints, "with -save-every: how many of the newest saved checkpoints to keep")
	flags.StringVar(&o.objective.ResumeRun, "resume-run", "", "with -objective: continue from a checkpoint a run saved with -save-every, on the host; the run ends where an uninterrupted one would")
	flags.BoolVar(&o.adapter.Quantized, "lora-quantized", false, "with -lora-rank and a GGUF -model: keep each adapted projection as the file stores it, quantized, dequantizing it as its layer reads it, so the run needs far less memory; the model published is then the base as stored, with the adapter in its adapter directory")
	flags.StringVar(&o.adapter.From, "lora-from", "", "with -objective: continue training the PEFT adapter in this directory, which brings its own rank, alpha and targets")
	flags.Uint64Var(&o.objective.Order, "order-seed", 0, "with -objective: read the training records in the order this seed draws rather than in membership order, so a run of fewer updates than the text holds windows trains on other text for each seed")
}

// execute admits the command and holds its store for the selected mode.
func (o *trainingCommand) execute(ctx context.Context, withObjective bool) error {
	// A proof is a training run under -objective or the dense workflow's
	// -recipe; each of these does something else, or trains an audio adapter,
	// whose run takes no proof.
	unprovable := o.previewDataset != "" || o.bootstrapRecipe != "" || o.audioManifest != ""
	if o.objective.Proof && unprovable {
		return fmt.Errorf("train: -proof re-verifies a recipe by a training run alone, under -objective or the dense workflow's -recipe; it goes with no other mode and no audio manifest")
	}
	if err := provable(o.objective.Proof); err != nil {
		return err
	}
	// The recipe a run of the dense workflow or an objective verifies keeps the command the run is, which the recipe's
	// training proof re-runs (trainingworkflow.WithCommand).
	ctx = trainingworkflow.WithCommand(ctx, func() trainingworkflow.RunCommand {
		return trainingworkflow.RunCommand{Command: trainingworkflow.RecordedCommand{Args: slices.Clone(os.Args[1:])}, Provable: !unprovable, Proof: o.objective.Proof}
	})
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	if o.measure && o.objective.Out != "" && !o.objective.Proof {
		measuredStore = roots.Store
	}
	if withObjective {
		if err := o.checkObjective(); err != nil {
			return err
		}
	}
	// A command a server starts opens the store the server writes to, so it
	// waits its turn for the writer lock where a plain open would fail at once.
	store, err := overgodb.OpenContext(ctx, roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	switch {
	case o.objective.Alias != "":
		return o.trainObjective(ctx, store)
	case o.previewDataset != "":
		return o.preview(ctx, store)
	case o.bootstrapRecipe != "":
		return o.bootstrap(store)
	default:
		return o.trainRecipe(ctx, store)
	}
}

// checkObjective refuses adapter and checkpoint options without their owner.
func (o *trainingCommand) checkObjective() error {
	o.objective.LoRA = loraRequest(o.adapter)
	if o.objective.LoRA == nil && (o.adapter.Alpha != 0 || o.adapter.Targets != "" || o.adapter.Seed != 0 || o.adapter.RSLoRA || o.adapter.Plus != 0 || o.adapter.Quantized) {
		return fmt.Errorf("train: -lora-alpha, -lora-targets, -lora-seed, -lora-rslora, -lora-plus and -lora-quantized shape an adapter; they need -lora-rank or -lora-from")
	}
	if (o.objective.SaveEvery != 0 || o.objective.ResumeRun != "") && o.objective.Alias == "" {
		return fmt.Errorf("train: saving checkpoints and resuming a run belong to an -objective run; -save-every and -resume-run need -objective")
	}
	if o.objective.Average != 0 && o.objective.Alias == "" {
		return fmt.Errorf("train: a moving average of the weights is kept under an -objective; -average needs -objective")
	}
	if o.objective.LoRA != nil && o.objective.Alias == "" {
		return fmt.Errorf("train: a LoRA adapter trains under an -objective; -lora-rank and -lora-from need -objective")
	}
	if o.objective.Order != 0 && o.objective.Alias == "" {
		return fmt.Errorf("train: -order-seed needs -objective, because the seed orders the training records of an objective's run")
	}
	return nil
}

// trainObjective passes the explicit flags to the objective conflict check.
func (o *trainingCommand) trainObjective(ctx context.Context, store *overgodb.Store) error {
	set := map[string]bool{}
	flag.Visit(func(given *flag.Flag) { set[given.Name] = true })
	return runObjectiveMode(ctx, store, o.objective, set, os.Stdout)
}

// preview checks one speech example without executing a model.
func (o *trainingCommand) preview(ctx context.Context, store *overgodb.Store) error {
	if o.bootstrapRecipe != "" || o.objective.Recipe != "" || o.objective.Model != "" || o.objective.Out != "" || o.resume != "" || o.audioManifest != "" {
		return fmt.Errorf("train: -preview-dataset cannot be combined with model execution or recipe bootstrap")
	}
	return previewTrainingData(ctx, store, o.previewDataset, os.Stdout)
}

// bootstrap publishes the candidate token recipe.
func (o *trainingCommand) bootstrap(store *overgodb.Store) error {
	if o.audioManifest != "" {
		return fmt.Errorf("train: -audio-manifest cannot be combined with recipe bootstrap")
	}
	return bootstrapTrainingRecipe(store, o.bootstrapRecipe, o.dataset)
}

// trainRecipe resolves the recipe and decodes an optional audio request.
func (o *trainingCommand) trainRecipe(ctx context.Context, store *overgodb.Store) error {
	parsedRecipe, err := artifact.ParseID(o.objective.Recipe)
	if err != nil {
		return fmt.Errorf("training recipe: %w", err)
	}
	var audio *trainingworkflow.AudioTrainingSpec
	if o.audioManifest != "" {
		data, err := artifact.ReadContentFile(o.audioManifest)
		if err != nil {
			return err
		}
		audio = new(trainingworkflow.AudioTrainingSpec)
		if err := strictjson.DecodeBytes(data, audio); err != nil {
			return err
		}
	}

	request := trainingworkflow.Request{
		Audio:      audio,
		Repository: store, Recipe: parsedRecipe, Observations: store, Proof: o.objective.Proof,
		ModelDirectory: o.objective.Model, DatasetPath: o.dataset, OutputDirectory: o.objective.Out,
		ResumeDirectory: o.resume, ReferenceDirectory: o.reference,
		Steps: o.objective.Steps, MaximumSequence: o.objective.Sequence,
		ObjectiveScale: o.scale, Host: o.objective.Host, Device: denseDevice, FreezeLexical: o.objective.FreezeLexical,
		PreferenceMode: trainingprogram.PreferenceMode(o.preferenceMode), PreferenceMargin: o.preferenceMargin,
		Progress: os.Stderr, MaxProjectedWall: o.objective.MaxWall,
	}
	return executeRecipe(ctx, store, request)
}

// executeRecipe reports progress and the verdict from the completed workflow.
func executeRecipe(ctx context.Context, store *overgodb.Store, request trainingworkflow.Request) error {
	result, err := trainingworkflow.Execute(ctx, request)
	if err != nil {
		return err
	}
	if result.Observation.Valid() {
		fmt.Printf("session observation: %s\n", result.Observation)
	}
	count := len(result.Losses) + len(result.DPO) + len(result.KTO) + len(result.GRPO)
	fmt.Printf("backend=%s objective=%s batches=%d stream_position=%d steps=%d recipe_lr=%g recipe_momentum=%g\n",
		result.Backend, result.Objective, count, result.StreamPosition, result.Plan.Updates(),
		result.Optimizer.BaseLearningRate, result.Optimizer.Momentum)
	for index, loss := range result.Losses {
		fmt.Printf("step %d: loss %.6f\n", index, loss)
	}
	for _, observation := range result.DPO {
		fmt.Printf("step %d: loss %.6f relative_margin %.6f\n", observation.Step, observation.Loss, observation.RelativeMargin)
	}
	for _, observation := range result.KTO {
		fmt.Printf("step %d: loss %.6f kl %.6f desirable_reward %.6f (%d) undesirable_reward %.6f (%d)\n", observation.Step, observation.Loss,
			observation.KL, observation.DesirableReward, observation.Desirable, observation.UndesirableReward, observation.Undesirable)
	}
	for _, observation := range result.GRPO {
		fmt.Printf("step %d: loss %.6f mean_reward %.6f\n", observation.Step, observation.Loss, observation.MeanReward)
	}
	if request.Proof {
		// A proof kept no file at -out, so there is nothing there to judge.
		return reportProof(os.Stdout, trainingworkflow.HeldoutResult{Observation: result.Observation, Trained: result.Checkpoint.ID()})
	}
	fmt.Printf("checkpoint=%s written to %s\n", result.Checkpoint.ID(), request.OutputDirectory)
	if result.Candidate.Valid() {
		fmt.Printf("candidate=%s (not activated)\n", result.Candidate)
	}
	if err := judgePreference(ctx, store, request, result, os.Stdout); err != nil {
		return err
	}
	return reportRetention(ctx, store, os.Stdout, result.Checkpoint.ID())
}

// judgePreference publishes the held-out verdict of a preference run from a
// base policy whose objective holds records out, and says when a run is not
// judged.
func judgePreference(ctx context.Context, store *overgodb.Store, request trainingworkflow.Request, result trainingworkflow.Result, output io.Writer) error {
	if result.Objective != trainingprogram.ObjectiveDPO {
		return nil
	}
	if request.ModelDirectory == "" {
		_, err := fmt.Fprintln(output, "held-out verdict: not judged; a resumed run names no base policy (-model)")
		return err
	}
	verdict, judged, err := trainingworkflow.JudgePreferenceHeldout(ctx, store, request, result)
	if err != nil || !judged {
		return err
	}
	return reportVerdict(output, verdict)
}
