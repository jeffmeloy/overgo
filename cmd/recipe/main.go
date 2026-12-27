// recipe: model-recipe lifecycle CLI.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/gguf"
	"overgo/internal/heldfile"
	"overgo/internal/hfconvert"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelartifact"
	"overgo/internal/modelintake"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/processmeasure"
	"overgo/internal/quietmachine"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingattempt"
)

func main() {
	clioptions.MainNamed("recipe", quietmachine.Workload("recipe", os.Stderr, run))
}

func run() error {
	// Measurement depends only on its own flags and shared model resolution.
	// Other verbs can change without expiring the measured requests.
	if len(os.Args) > 1 && os.Args[1] == "measure" {
		var command modelCommand
		return command.run("measure", os.Args[2:])
	}
	return runOperation(os.Args[1:])
}

// runOperation selects an intake, lifecycle or inference command.
func runOperation(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: recipe <inspect|spec|register|import-local|verify|activate|retire|retire-orphan|run|measure|load-files|status|policy> [options] <model>")
	}
	verb, arguments := args[0], args[1:]
	switch verb {
	case "inspect":
		return inspectModel(arguments)
	case "register":
		return registerModels(arguments)
	case "import-local":
		return importLocal(arguments)
	case "spec":
		return assembleSpecification(arguments)
	case "validate-candidate":
		return validateCandidate(arguments)
	case "attribute":
		return attributeEvaluation(arguments)
	case "rollback":
		return rollbackActivation(arguments)
	case "route":
		return routeDecision(arguments)
	case "select":
		return selectServing(arguments)
	case "replay":
		return replayRouting(arguments)
	default:
		var command modelCommand
		return command.run(verb, arguments)
	}
}

// modelCommand keeps the selected model and its task together across verbs.
type modelCommand struct {
	task, projectorPath         string
	userSize, journey           bool
	repository, path, projector string
	selectedTask                recipe.Task
	capability                  mediacapability.Capability
	capabilityKnown             bool
}

// measureFlags defines how the measurement is taken.
func (c *modelCommand) measureFlags(flags *flag.FlagSet) {
	flags.BoolVar(&c.userSize, "user-size", false, "measure: run the verified request at the size a person asks for: the model's own defaults in place of the size its verification stated")
	flags.BoolVar(&c.journey, "journey", false, "print where a first request's time goes, three ways, and record nothing: the parts of a first load in this process, of a second load in it, and when the prompt is evaluated and the first token comes, on those and on a second request on a loaded model (measure -task inference)")
}

// recipeOperation holds lifecycle and inference inputs outside the measurement path.
type recipeOperation struct {
	*modelCommand
	sessionFlag, residencyFlag            string
	reason, gate, runID, input, inputFile string
	selection, alias, compatibility       string
	recorded, reverify, protocol, fresh   bool
	flowSage                              bool
}

// operationFlags binds the requested lifecycle or inference operation.
func (c *modelCommand) operationFlags(flags *flag.FlagSet) func(string, string) error {
	op := &recipeOperation{modelCommand: c}
	flags.BoolVar(&op.flowSage, "flow-sage", false, "verify or activate a packed image recipe with the separate SageAttention profile")
	flags.StringVar(&op.reason, "reason", "", "activation reason recorded in the decision event (activate), or why a recipe's runtime policy moves (policy)")
	flags.StringVar(&op.gate, "gate", "", "successful verifier gate artifact ID (activate)")
	flags.StringVar(&op.runID, "run-id", "", "bound verifier run artifact ID (activate)")
	flags.StringVar(&op.sessionFlag, "session", "auto", "decode session: auto (derive from plan) | request | capacity")
	flags.StringVar(&op.residencyFlag, "residency", string(recipe.ResidencyHybridNative),
		"weight residency: stream | host-cache | device-f32 | device-native | device-native-bf16 | hybrid-native | host-reference")
	flags.StringVar(&op.input, "input", "", "task input as JSON; - reads standard input (verify, run)")
	flags.StringVar(&op.inputFile, "input-file", "", "a file holding the task input, in place of -input (verify, run)")
	flags.BoolVar(&op.recorded, "recorded", false, "re-verify a model whose active inference recipe this build no longer derives, on the exact suite its accepted verification ran, read from the store, and activate the recipe this build derives once every case passes (verify -task inference, no -input)")
	flags.BoolVar(&op.reverify, "reverify", false, "re-verify the model's active projection recipe on the verification this run records; refused when the code derives another recipe (verify -task projection)")
	flags.BoolVar(&op.protocol, "protocol", false, "the input lists protocol cases sent through the serving handlers, each with the answers it accepts, in place of an exact suite; the verification is published only when every case is accepted and the closed runtime leaves no device bytes (verify -task inference or projection)")
	flags.StringVar(&op.alias, "alias", "", "OvergoDB model alias (run)")
	flags.StringVar(&op.selection, "selection", string(modelrecipe.SessionWarm), "alias session selection: pin | warm | spillover (run)")
	flags.BoolVar(&op.fresh, "fresh", false, "run the request as its own operation, where an identical request this build already answered is answered with what the store kept of it (run)")
	flags.StringVar(&op.compatibility, "compatibility", "", "remote peer compatibility evidence ID (spillover run)")
	return op.run
}

// run binds shared inputs and selects the requested verb.
func (c *modelCommand) run(verb string, arguments []string) error {
	flags := flag.NewFlagSet("recipe "+verb, flag.ContinueOnError)
	flags.StringVar(&c.task, "task", string(recipe.TaskInference), "recipe task (inference|projection|forecast|tabular|seq2seq|speech|transcription|image-gen|video-gen|vqa)")
	flags.StringVar(&c.projectorPath, "projector", "", "projector GGUF for projection recipes")
	var operation func(string, string) error
	if verb == "measure" {
		c.measureFlags(flags)
		clioptions.AddModeFlags(flags, arguments, func(f *flag.FlagSet) { operation = c.operationFlags(f) })
	} else {
		operation = c.operationFlags(flags)
		clioptions.AddModeFlags(flags, arguments, c.measureFlags)
	}
	if err := flags.Parse(arguments); err != nil {
		return err
	}
	if flags.NArg() != 1 {
		return errors.New("exactly one model reference is required")
	}
	if operation != nil {
		return operation(verb, flags.Arg(0))
	}
	return c.withModel(verb, flags.Arg(0), c.measure)
}

// withModel keeps a projection configuration open for the entire request.
func (c *modelCommand) withModel(verb, reference string, run func() error) error {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	c.repository, c.path = roots.Store, roots.ResolveModelPath(reference)
	c.selectedTask = recipe.Task(c.task)
	c.capability, c.capabilityKnown = mediacapability.Catalog()[c.selectedTask]
	if c.selectedTask == recipe.TaskProjection && verb != "status" {
		if strings.TrimSpace(c.projectorPath) == "" {
			return errors.New("projection requires -projector")
		}
		configurationStore, err := overgodb.OpenReadOnly(c.repository)
		if err != nil {
			return err
		}
		defer configurationStore.Close()
		c.projector = roots.ResolveModelPath(c.projectorPath)
		c.capability = mediacapability.Projection(context.Background(), configurationStore, c.projector)
		c.capabilityKnown = true
	}
	return run()
}

// run validates operation inputs before resolving the selected model.
func (c *recipeOperation) run(verb, reference string) error {
	if err := c.checkInput(verb); err != nil {
		return err
	}
	return c.withModel(verb, reference, func() error {
		if c.flowSage {
			c.capability.Resolve = mediacapability.ResolveSageImage
		}
		switch verb {
		case "verify":
			return c.verify()
		case "activate", "retire":
			return c.changeActivation(verb)
		case "run":
			return c.execute()
		case "measure":
			return c.measure()
		case "load-files":
			return listLoadFiles(context.Background(), c.repository, c.path, c.selectedTask, c.capability, c.capabilityKnown)
		case "status":
			return status(c.repository, c.path, c.selectedTask)
		case "policy":
			return ensurePolicy(c.repository, c.path, c.selectedTask, strings.TrimSpace(c.reason))
		case "retire-orphan":
			return c.retireOrphan(reference)
		default:
			return fmt.Errorf("unknown verb %q", verb)
		}
	})
}

// checkInput reads an explicit input and checks the verification switches.
func (c *recipeOperation) checkInput(verb string) error {
	if c.flowSage && (recipe.Task(c.task) != recipe.TaskImageGen || verb != "verify" && verb != "activate") {
		return errors.New("-flow-sage requires verify or activate with -task image-gen")
	}
	if c.inputFile != "" {
		if c.input != "" {
			return errors.New("-input and -input-file name the task input twice")
		}
		data, err := os.ReadFile(dataroot.ReadPath(c.inputFile))
		if err != nil {
			return err
		}
		c.input = string(data)
	}
	if c.reverify && (verb != "verify" || recipe.Task(c.task) != recipe.TaskProjection) {
		return errors.New("-reverify re-verifies a projection recipe: it goes with verify -task projection")
	}
	if c.recorded && (verb != "verify" || recipe.Task(c.task) != recipe.TaskInference || strings.TrimSpace(c.input) != "") {
		return errors.New("-recorded re-verifies an inference recipe on the suite the store recorded: it goes with verify -task inference and no -input")
	}
	return nil
}

// verify selects the verification protocol for the requested task.
func (c *recipeOperation) verify() error {
	if c.recorded {
		sessionOverride, sessionErr := parseSessionOverride(c.sessionFlag)
		residency, residencyErr := parseResidency(c.residencyFlag)
		if err := errors.Join(sessionErr, residencyErr); err != nil {
			return err
		}
		return reverifyRecorded(c.repository, c.path, sessionOverride, residency)
	}
	if c.selectedTask == recipe.TaskInference || c.selectedTask == recipe.TaskProjection {
		rawInput, inputErr := readInput(c.input)
		if inputErr != nil {
			return inputErr
		}
		if strings.TrimSpace(rawInput) == "" {
			return errors.New("verify requires -input JSON")
		}
		sessionOverride, sessionErr := parseSessionOverride(c.sessionFlag)
		if sessionErr != nil {
			return sessionErr
		}
		residency, residencyErr := parseResidency(c.residencyFlag)
		if residencyErr != nil {
			return residencyErr
		}
		if c.selectedTask == recipe.TaskProjection {
			return verifyProjection(c.repository, c.path, c.projector, rawInput, sessionOverride, residency, c.reverify, c.protocol)
		}
		return verifyInference(c.repository, c.path, rawInput, sessionOverride, residency, c.protocol)
	}
	if !c.capabilityKnown {
		return fmt.Errorf("task %q has no registered verifier runtime", c.selectedTask)
	}
	rawInput := ""
	if c.capability.Execute != nil {
		var inputErr error
		rawInput, inputErr = readInput(c.input)
		if inputErr != nil {
			return inputErr
		}
		if strings.TrimSpace(rawInput) == "" {
			return errors.New("verify requires -input JSON")
		}
	}
	return verifyCapability(c.repository, c.path, c.selectedTask, c.capability, rawInput)
}

// changeActivation binds activation and retirement to their decision and proof.
func (c *recipeOperation) changeActivation(verb string) error {
	retiring := verb == "retire"
	if retiring && c.selectedTask != recipe.TaskInference {
		return fmt.Errorf("retirement is unsupported for task %q", c.selectedTask)
	}
	if strings.TrimSpace(c.reason) == "" {
		if retiring {
			return errors.New("retire requires -reason: the refusal records why")
		}
		return errors.New("activate requires -reason: the decision event records why")
	}
	verification, verificationErr := parseVerification(c.gate, c.runID)
	if verificationErr != nil {
		return verificationErr
	}
	if !retiring && c.capabilityKnown {
		return activateCapability(c.repository, c.path, c.reason, c.selectedTask, c.capability, verification)
	}
	if c.selectedTask != recipe.TaskInference {
		return fmt.Errorf("unsupported model recipe task %q", c.selectedTask)
	}
	sessionOverride, sessionErr := parseSessionOverride(c.sessionFlag)
	if sessionErr != nil {
		return sessionErr
	}
	residency, residencyErr := parseResidency(c.residencyFlag)
	if residencyErr != nil {
		return residencyErr
	}
	if retiring {
		return retire(c.repository, c.path, c.reason, sessionOverride, residency, verification)
	}
	return activate(c.repository, c.path, c.reason, sessionOverride, residency, verification)
}

// execute runs a task through its selected session.
func (c *recipeOperation) execute() error {
	if !c.capabilityKnown || c.capability.Execute == nil {
		return fmt.Errorf("task %q has no registered runtime", c.selectedTask)
	}
	rawInput, inputErr := readInput(c.input)
	if inputErr != nil {
		return inputErr
	}
	if strings.TrimSpace(rawInput) == "" {
		return errors.New("run requires -input JSON")
	}
	selectedSession := modelrecipe.SessionSelection(c.selection)
	if !selectedSession.Valid() {
		return fmt.Errorf("invalid session selection %q", c.selection)
	}
	return executeCapability(
		c.repository, c.path, strings.TrimSpace(c.alias), strings.TrimSpace(c.compatibility),
		selectedSession, c.selectedTask, c.capability, rawInput, c.fresh,
	)
}

// measure measures the verified request for the selected task.
func (c *modelCommand) measure() error {
	if c.selectedTask == recipe.TaskInference {
		return measureRunner(context.Background(), c.repository, c.path, c.journey)
	}
	if !c.capabilityKnown || c.capability.Execute == nil {
		return fmt.Errorf("task %q has no registered runtime", c.selectedTask)
	}
	return measureCapability(context.Background(), c.repository, c.path, c.selectedTask, c.capability, c.userSize)
}

// retireOrphan removes a binding whose model is unavailable.
func (c *recipeOperation) retireOrphan(reference string) error {
	if strings.TrimSpace(c.reason) == "" {
		return errors.New("retire-orphan requires -reason: the refusal records why")
	}
	return retireOrphan(c.repository, reference, c.selectedTask, c.reason)
}

func readInput(value string) (string, error) {
	if value != "-" {
		return value, nil
	}
	data, err := io.ReadAll(os.Stdin)
	if err != nil {
		return "", fmt.Errorf("recipe: read input: %w", err)
	}
	return string(data), nil
}

func parseResidency(text string) (recipe.ResidencyPolicy, error) {
	policy := recipe.ResidencyPolicy(strings.ToLower(strings.TrimSpace(text)))
	if policy == "" || !policy.Valid() {
		return "", fmt.Errorf("unknown -residency %q", text)
	}
	return policy, nil
}

func parseVerification(gateText, runText string) (modelrecipe.Verification, error) {
	gate, err := artifact.ParseID(strings.TrimSpace(gateText))
	if err != nil || gate.Kind() != artifact.KindEvidence {
		return modelrecipe.Verification{}, errors.Join(err, errors.New("activate requires -gate with an evidence artifact ID"))
	}
	run, err := artifact.ParseID(strings.TrimSpace(runText))
	if err != nil || run.Kind() != artifact.KindRun {
		return modelrecipe.Verification{}, errors.Join(err, errors.New("activate requires -run-id with a run artifact ID"))
	}
	return modelrecipe.Verification{Gate: gate, Run: run}, nil
}

// activateCapability: capability facts, candidate, validation, verified promotion.
func activateCapability(
	repository, path, reason string,
	task recipe.Task,
	capability mediacapability.Capability,
	verification modelrecipe.Verification,
) error {
	ctx := context.Background()
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	modelID, definition, err := mediacapability.PrepareIdentified(ctx, store, path, task, capability, discovery.LoadMemo(ctx, store).Identify)
	if err != nil {
		return err
	}
	if err := modelrecipe.ActivateCapability(ctx, store, definition, verification, recipe.EvidenceVerified, reason); err != nil {
		return err
	}
	fmt.Printf("activated %s\n  task       %s\n  model      %s\n  recipe     %s\n  reason     %s\n",
		path, task, modelID, definition.ID, reason)
	return nil
}

func verifyCapability(repository, path string, task recipe.Task, capability mediacapability.Capability, input string) error {
	if capability.Execute == nil {
		return fmt.Errorf("task %q has no verifier executor", task)
	}
	ctx := context.Background()
	revision, err := modelintake.CleanRevision(context.Background())
	if err != nil {
		return err
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	memo := discovery.LoadMemo(ctx, store)
	heldfile.Session.Use(memo.IdentifyHeld)
	_, definition, err := mediacapability.PrepareIdentified(ctx, store, path, task, capability, memo.Identify)
	if err != nil {
		return err
	}
	if _, published, err := modelrecipe.Status(ctx, store, definition.ID); err != nil {
		return err
	} else if !published {
		if _, _, err := modelrecipe.PublishCandidate(ctx, store, "recipe/candidate/"+definition.ID.String(), definition); err != nil {
			return err
		}
	}
	program, err := modelrecipe.CompileCapability(definition)
	if err != nil {
		return err
	}
	execution, err := modelrecipe.CompileCandidateExecution(ctx, store, program)
	if err != nil {
		return err
	}
	started := time.Now()
	var measured capabilityruntime.Measured
	// A verification measures the candidate, so it runs it: an answer the
	// store keeps under the same execution identity proves nothing of this run.
	output, err := capability.Execute(capabilityruntime.FreshRun(ctx), store, path, execution, input)
	if err != nil {
		return err
	}
	if envelope, ok := output.(capabilityruntime.Measured); ok {
		measured = envelope
	}
	// Named once the candidate has run, the environment names the libraries its card loaded.
	environment, err := runrecord.CurrentEnvironment(runrecord.RecipeDevice(definition))
	if err != nil {
		return err
	}
	verification, err := modelintake.PublishMeasuredVerification(
		ctx, store, definition, revision, time.Since(started), environment, "candidate output validated", measured,
	)
	if err != nil {
		return err
	}
	result := map[string]any{
		"gate_id":   verification.Gate.String(),
		"recipe_id": definition.ID.String(), "run_id": verification.Run.String(),
		"output": output,
	}
	return json.NewEncoder(os.Stdout).Encode(result)
}

// executeCapability serves one request through the model's active recipe, or
// the one an alias selects, and prints the output. A request identical to one
// the same code already answered is answered with what the store kept of that
// answer, loading no model; fresh runs it as its own operation instead, as a
// measurement does. The same code is the capability's execution identity where
// the build counted one; under a plain go run every command is its own code
// and answers nothing from the store.
func executeCapability(
	repository, path, alias, compatibilityText string,
	selection modelrecipe.SessionSelection,
	task recipe.Task,
	capability mediacapability.Capability,
	input string,
	fresh bool,
) error {
	ctx := context.Background()
	if fresh {
		if selection == modelrecipe.SessionSpillover {
			return errors.New("recipe: -fresh runs the request here; a spillover run is the peer's")
		}
		ctx = capabilityruntime.FreshRun(ctx)
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	var compatibility artifact.ID
	if compatibilityText != "" {
		compatibility, err = artifact.ParseID(compatibilityText)
		if err != nil {
			return err
		}
	}
	var selected modelrecipe.CapabilityEvidenceSelection
	if alias != "" {
		selected, err = modelrecipe.ResolveCapabilityEvidenceSelector(
			ctx, store, modelrecipe.CapabilityEvidenceSelector{
				Alias: alias, Task: task, Session: selection, Compatibility: compatibility,
			},
		)
		if err != nil {
			return err
		}
		if selection == modelrecipe.SessionSpillover {
			// Spillover reaches the peer only through its exact derived
			// UTCP manual, and every invocation leaves a receipt chain
			// under the request's own operation identity.
			manual, manualErr := capabilityruntime.PeerCapabilityManual(selected, task)
			if manualErr != nil {
				return manualErr
			}
			operation, operationErr := artifact.IdentifyBytes(
				artifact.KindEvidence, []byte("overgo/peer-invocation/"+selected.Peer.ID.String()+"/"+string(task)),
			)
			if operationErr != nil {
				return operationErr
			}
			_, err = capabilityruntime.InvokeRemotePeer(
				ctx, http.DefaultClient, store, manual, selected, task,
				operation, strings.NewReader(input), os.Stdout,
			)
			return err
		}
	} else if selection == modelrecipe.SessionSpillover || compatibility.Valid() {
		return errors.New("recipe: spillover requires an evidence-bound alias")
	}
	source, err := servingSource(ctx, store, path, capability)
	if err != nil {
		return err
	}
	modelID := source.Inventory.Manifest.ID
	if alias != "" {
		if selected.Activation.Definition.Model != modelID {
			return errors.New("recipe: capability alias differs from loaded model")
		}
	} else {
		selected, err = modelrecipe.ResolveActiveExecution(ctx, store, modelID, task, selection)
		if err != nil {
			return err
		}
	}
	output, _, err := attemptCapability(ctx, store, path, modelID, task, selected, capability, input, false, nil, runrecord.LoadCache{})
	if err != nil {
		return err
	}
	// The run verb serves the output itself; measured decompositions
	// belong to verification evidence, not the serving contract.
	return json.NewEncoder(os.Stdout).Encode(capabilityruntime.Unwrap(output))
}

// attemptCapability executes the capability and records the execution as
// the serving attempt the scorecard counts, the way the server records a
// page's generation, with the load its executor measured as the attempt's
// load phase, the device memory the process peaked at as the attempt's, and
// the tokens a token-decoding model gave with the wall of their decode, the
// attempt's decode phase, and, where stages hold the request's ledger, the walls of
// its named parts with what none names (stagedParts), and the page-cache state its load started from (cache).
func attemptCapability(
	ctx context.Context,
	store *overgodb.Store,
	path string,
	modelID artifact.ID,
	task recipe.Task,
	selected modelrecipe.CapabilityEvidenceSelection,
	capability mediacapability.Capability,
	input string,
	userSize bool,
	stages *processmeasure.Stages,
	cache runrecord.LoadCache,
) (any, runrecord.ServingObservation, error) {
	started := time.Now()
	begin, beginErr := processmeasure.Counter()
	output, err := capability.Execute(ctx, store, path, selected, input)
	end, endErr := processmeasure.Counter()
	// A start that could not be read is no time: the run had been recorded as lasting since the counter's zero.
	err = errors.Join(err, beginErr, endErr)
	measured, _ := output.(capabilityruntime.Measured)
	process := processDevicePeak(ctx)
	peak, peakMeasured := devicePeak(process, measured, err)
	parts, unstaged := stagedParts(stages, end-begin)
	var measuredRequest string
	if stages != nil {
		measuredRequest = input
	}
	defer processmeasure.Stage(ctx, "serving attempt recorded")()
	recorded, recordErr := servingattempt.RecordWholeOutput(context.WithoutCancel(ctx), store, servingattempt.WholeOutput{
		MeasuredRequest: measuredRequest,
		Model:           modelID, Recipe: selected.Activation.Definition.ID, Run: measured.Run, Task: task, Started: started, Wall: end - begin,
		Load: measured.Load, Decode: measured.Decode, OutputTokens: measured.OutputTokens,
		PeakDeviceBytes: peak, PeakMeasured: peakMeasured, UserSize: userSize, Preset: media.PresetOf(measured.Output), Encoding: media.EncodingOf(measured.Output), Stages: parts,
		LoadCache: cache, Lost: slices.DeleteFunc(append(lostOf(unstaged), executorPeakLost(process, measured)), func(lost string) bool { return lost == "" }), Cause: err,
	})
	return output, recorded, errors.Join(err, recordErr)
}

// unnamedPart names the part of a request's wall that no stage names.
const unnamedPart = "(no part names)"

// stagedParts are the named parts of a request of wall, and what of it none names as one more: none where no ledger
// was kept, and why where its parts divide nothing (a clock unread, parts that overlapped), which its record names as
// lost.
func stagedParts(stages *processmeasure.Stages, wall time.Duration) ([]processmeasure.Part, error) {
	if stages == nil {
		return nil, nil
	}
	parts, err := stages.Parts()
	if err != nil {
		return nil, fmt.Errorf("its stages, which divide nothing: %w", err)
	}
	unnamed := wall
	for _, part := range parts {
		unnamed -= part.Wall
	}
	return append(parts, processmeasure.Part{Name: unnamedPart, Wall: max(unnamed, 0), Times: 1}), nil
}

// lostOf is what a record names lost of err: nothing for none.
func lostOf(err error) []string {
	if err == nil {
		return nil
	}
	return []string{err.Error()}
}

// devicePeakKey keys, in a run's context, what the run reads the device memory its process peaked at from, in place of
// the device's own reading (processDevicePeak): a test's, so tests that stand in for the device with different peaks
// run at once. The key is the package's own.
type devicePeakKey struct{}

// processDevicePeak is the device memory the process of the run under ctx has peaked at: the device's reading
// (driver.ProcessPeakBytes), unless the run's context names another (devicePeakKey).
func processDevicePeak(ctx context.Context) uint64 {
	if peak, named := ctx.Value(devicePeakKey{}).(func() uint64); named {
		return peak()
	}
	return driver.ProcessPeakBytes()
}

// handoffKey keys, in a run's context, the file the run hands its parent the attempts it published in, in place of
// the one the process's environment names (handoffFile): a test's, so tests that read different handoffs run at once.
// The key is the package's own.
type handoffKey struct{}

// handoffFile is the file the run under ctx hands its parent what it published in: the one its context names
// (handoffKey), else the one its parent names in the process's environment (servingattempt.OutputEnvironment), none
// where neither does.
func handoffFile(ctx context.Context) string {
	if path, named := ctx.Value(handoffKey{}).(string); named {
		return path
	}
	return os.Getenv(servingattempt.OutputEnvironment)
}

// executorPeakLost is what the attempt lost where its executor's meter could not be read (measured.PeakUnread): a lost
// reading only where the attempt's peak is the executor's, the process having allocated nothing on the card
// (devicePeak). Where the process's own peak was read, the attempt's peak is that one, and a meter that failed beside
// it lost nothing the attempt records; recorded as lost, it had rejected every Wan control's candidate whose peak the
// process read.
func executorPeakLost(process uint64, measured capabilityruntime.Measured) string {
	if process != 0 {
		return ""
	}
	return measured.PeakUnread
}

// devicePeak is the device memory a capability attempt peaked at, and
// whether that is a measurement even when it is zero. The command runs one
// attempt in one process, so what the process peaked at across every device
// worker is the attempt's own peak, and it is preferred to the peak the
// executor reports of its model, which counts a video runtime's sessions
// together as they are resident but sees only its own sessions' ledgers. A process that allocated nothing leaves the
// executor's figure. That zero is a measurement only of an attempt that
// succeeded having loaded its model here: the model was placed, and on no
// device. A failed attempt, or one that served a recorded answer without
// loading, as vqa's does, placed nothing a peak could be read from, and an
// executor whose meter could not be read (executorPeakLost) measured nothing.
func devicePeak(process uint64, measured capabilityruntime.Measured, cause error) (uint64, bool) {
	if process != 0 {
		return process, true
	}
	return measured.PeakDeviceBytes, cause == nil && measured.Load > 0 && measured.PeakUnread == ""
}

// servingSource shares the source inventory's memo with its sidecar reads.
func servingSource(ctx context.Context, store *overgodb.Store, path string, capability mediacapability.Capability) (source mediacapability.Source, err error) {
	err = discovery.Remembered(ctx, store, func(memo *discovery.Memo) (err error) {
		heldfile.Session.Use(memo.IdentifyHeld)
		source, err = capability.Resolve(ctx, path, memo.Identify)
		return err
	})
	return source, err
}

// measureCapability runs the active capability once on the request its
// verification ran, so the scorecard measures the model the way its users
// meet it, and reports the observation. Its fresh operation runs the model even
// when verification already retained the identical request's output. With
// userSize the request is the one a person's would be (mediacapability.PersonRequest), and a
// request already at that size is measured as verified. It hands its parent what it published
// (handoffAttempt), and measures what its run's context reads (processDevicePeak).
func measureCapability(ctx context.Context, repository, path string, task recipe.Task, capability mediacapability.Capability, userSize bool) error {
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	source, err := servingSource(ctx, store, path, capability)
	if err != nil {
		return err
	}
	modelID := source.Inventory.Manifest.ID
	selected, err := modelrecipe.ResolveActiveExecution(ctx, store, modelID, task, modelrecipe.SessionWarm)
	if err != nil {
		return err
	}
	request, err := verifiedRequest(ctx, store, selected.Activation)
	if err != nil {
		return err
	}
	if userSize {
		stages := selected.Program.Stages()
		if len(stages) == 0 {
			return fmt.Errorf("recipe: %s's program has no stage to read a person's request through", path)
		}
		request, _, err = mediacapability.PersonRequest(stages[0].Module.ID, path, request)
		if err != nil {
			return err
		}
	}
	if err := clioptions.Ready(); err != nil {
		return err
	}
	// The load starts from its files dropped from the page cache, wherever an earlier cell, the proof before a
	// person's request among them, left them, and the attempt records what stayed resident.
	cache, err := droppedLoad(append([]modelartifact.Inventory{source.Inventory}, source.Related...)...)
	if err != nil {
		return err
	}
	ctx, stages := processmeasure.WithDeviceStages(capabilityruntime.FreshRun(ctx), driver.StagePeakBytes, driver.ResetStagePeakBytes)
	clock := processmeasure.NewStopwatch()
	_, attempt, err := attemptCapability(ctx, store, path, modelID, task, selected, capability, request, userSize, stages, cache)
	if err = errors.Join(err, handoffAttempt(ctx, []artifact.ID{attempt.ID})); err != nil {
		return err
	}
	// Report the measured work and observation. Only the run verb serves the output.
	if wall, clockErr := clock.Elapsed(); clockErr != nil {
		fmt.Fprintf(os.Stderr, "recipe: the request's time is unread: %v\n", clockErr)
	} else {
		fmt.Fprintf(os.Stderr, "recipe: the request took %.2f s\n", time.Duration(wall).Seconds())
		if _, err := stages.Report(os.Stderr, time.Duration(wall)); err != nil {
			fmt.Fprintf(os.Stderr, "recipe: its parts are no division of it: %v\n", err)
		}
	}
	// The cell the request recorded is its last line, so whoever measured can state it.
	fmt.Fprintln(os.Stderr, recordedLine(attempt))
	return nil
}

// gibibyte is the unit a recorded peak of device memory is stated in.
const gibibyte = 1 << 30

// recordedLine says what a measured request recorded: the observation, its time, the preset a picture or clip ran, its
// peak device memory, and whether it was at the size a person asks for.
func recordedLine(observation runrecord.ServingObservation) string {
	parts := []string{fmt.Sprintf("recipe: recorded %s: %.1f s", observation.ID, time.Duration(observation.MeasuredNS).Seconds())}
	if observation.Preset != (media.Preset{}) {
		parts = append(parts, observation.Preset.String())
	}
	if peak := observation.Resources.PeakDeviceBytes; peak > 0 {
		parts = append(parts, fmt.Sprintf("peak %.2f GiB on the card", float64(peak)/gibibyte))
	}
	if observation.UserSize {
		parts = append(parts, "at a person's size")
	}
	return strings.Join(parts, ", ")
}

// verifiedRequest is the request the activation's accepted verification ran,
// when that run retained it whole. A request it kept only as a digest, or
// not at all, is a measurement gap reported before anything executes, so no
// serving attempt fails on input that was never runnable.
func verifiedRequest(ctx context.Context, store artifact.Reader, activation modelrecipe.Activation) (string, error) {
	verification := activation.Verified
	for _, input := range verification.Run.Inputs {
		content, found, err := artifact.ReadContent(ctx, store, input)
		if err != nil {
			return "", err
		}
		if request, retained := capabilityruntime.RetainedRequest(content); found && retained {
			return request, nil
		}
	}
	return "", fmt.Errorf("recipe: %s's accepted verification run %s retained no runnable request (a request over the inline bound keeps only its digest): verify it again with an -input it can retain",
		activation.Definition.ID, verification.Run.ID)
}

func parseSessionOverride(text string) (modelintake.SessionOverride, error) {
	switch strings.ToLower(strings.TrimSpace(text)) {
	case "", "auto":
		return modelintake.SessionOverride{}, nil
	case "request":
		return modelintake.SessionOverride{Set: true, Value: modelrecipe.DecodeSessionRequest}, nil
	case "capacity":
		return modelintake.SessionOverride{Set: true, Value: modelrecipe.DecodeSessionCapacity}, nil
	default:
		return modelintake.SessionOverride{}, fmt.Errorf("unknown -session %q (auto|request|capacity)", text)
	}
}

func activate(
	repository, path, reason string,
	override modelintake.SessionOverride,
	residency recipe.ResidencyPolicy,
	verification modelrecipe.Verification,
) error {
	ctx := context.Background()
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, path, override, residency)
	if err != nil {
		return err
	}
	modelID := candidate.Inventory.Manifest.ID
	if err := modelintake.RegisterCandidate(ctx, store, candidate); err != nil {
		return err
	}
	if err := modelrecipe.ActivateCapability(
		ctx, store, candidate.Definition, verification, recipe.EvidenceVerified, reason,
	); err != nil {
		return err
	}
	fmt.Printf("activated %s\n  model      %s\n  definition %s\n  recipe     %s\n  reason     %s\n",
		path, modelID, candidate.Resolved.Document.ID, candidate.Definition.ID, reason)
	return nil
}

func retire(
	repository, path, reason string,
	override modelintake.SessionOverride,
	residency recipe.ResidencyPolicy,
	verification modelrecipe.Verification,
) error {
	ctx := context.Background()
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	candidate, err := modelintake.PrepareInferenceCandidate(ctx, store, path, override, residency)
	if err != nil {
		return err
	}
	if err := modelrecipe.RetireActiveCapability(
		ctx, store, candidate.Definition, verification, reason,
	); err != nil {
		return err
	}
	fmt.Printf("retired %s\n  model  %s\n  reason %s\n", path, candidate.Inventory.Manifest.ID, reason)
	return nil
}

// ensurePolicy binds the catalog runtime policy to a model's ACTIVE
// recipe: the repair for activations that predate the runtime-policy
// schema, whose golden suites may no longer be local for a full
// reverify, and the way a catalog edit reaches a recipe already
// published, which moves it and records reason. It touches nothing but
// the policy alias: the recipe, its evidence, and its activation stay
// exactly as committed.
func ensurePolicy(repository, path string, task recipe.Task, reason string) error {
	ctx := context.Background()
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	inventory, err := taskModelInventory(ctx, store, path, task)
	if err != nil {
		return err
	}
	activation, active, err := modelrecipe.ActiveRecord(ctx, store, inventory.Manifest.ID, task)
	if err != nil {
		return err
	}
	if !active {
		return fmt.Errorf("recipe: %s has no active %s recipe to bind a policy to", path, task)
	}
	if err := modelrecipe.MoveRuntimePolicy(ctx, store, activation.Definition, reason); err != nil {
		return err
	}
	policy, err := modelrecipe.ResolveRuntimePolicy(ctx, store, activation.Definition)
	if err != nil {
		return err
	}
	fmt.Printf("runtime policy %s bound to recipe %s\n", policy.ID, activation.Definition.ID)
	return nil
}

// taskModelInventory shares task-specific identity resolution between status, policy and measurement operations
// through the existing capability source owners, over store's own digest memo, kept (discovery.Remembered): weights
// unchanged since a judging of them are named by what it read, a GGUF's shards by the claims the memo makes of them
// (modelartifact.FromGGUFClaimed). Each had read the model's weights whole, a
// measurement's preflight over every inference model some 200 GB (SQA-756).
func taskModelInventory(ctx context.Context, store *overgodb.Store, path string, task recipe.Task) (inventory modelartifact.Inventory, err error) {
	if capability, known := mediacapability.Catalog()[task]; known && capability.Resolve != nil {
		source, err := discovery.Identified(ctx, store, path, capability.Resolve)
		return source.Inventory, err
	}
	if task != recipe.TaskInference && task != recipe.TaskProjection {
		return modelartifact.Inventory{}, fmt.Errorf("unsupported model recipe task %q", task)
	}
	err = discovery.Remembered(ctx, store, func(memo *discovery.Memo) (err error) {
		inventory, err = languageInventory(ctx, memo, path, task, hfconvert.OpenDirectory)
		return err
	})
	return inventory, err
}

// languageInventory is an inference or projection model's inventory over memo: a GGUF's, or a view's (directory),
// its shards claimed where memo remembers them, or else, for inference, a Hugging Face directory's.
func languageInventory(ctx context.Context, memo *discovery.Memo, path string, task recipe.Task, directory gguf.DirectoryOpener) (modelartifact.Inventory, error) {
	file, err := gguf.OpenThrough(path, directory)
	if err == nil {
		inventory, _, inventoryErr := modelartifact.FromGGUFClaimedContext(ctx, file, artifact.KindModel, memo.Claim)
		return inventory, errors.Join(inventoryErr, file.Close())
	}
	if task == recipe.TaskInference {
		info, present, statErr := pathidentity.Present(path)
		if statErr != nil {
			return modelartifact.Inventory{}, errors.Join(err, statErr)
		}
		if present && info.IsDir() {
			return modelartifact.FromHFPathContext(ctx, path, memo.Identify)
		}
	}
	return modelartifact.Inventory{}, err
}

func status(repository, path string, task recipe.Task) error {
	ctx := context.Background()
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	inventory, err := taskModelInventory(ctx, store, path, task)
	if err != nil {
		return err
	}
	activation, state, err := modelrecipe.ReadModelState(ctx, store, inventory.Manifest.ID, task)
	if err != nil {
		return err
	}
	if state.Verification == modelrecipe.StateBroken {
		return fmt.Errorf("recipe: %s: %s", state.Verification, state.Reason)
	}
	if state.Verification == modelrecipe.StateNotVerified {
		fmt.Printf("%s\n  model  %s\n  active %s recipe: ABSENT\n", path, inventory.Manifest.ID, task)
		return nil
	}
	fmt.Printf("%s\n  model  %s\n  recipe %s\n  tier   %s\n",
		path, inventory.Manifest.ID, activation.Definition.ID, activation.Tier)
	if state.Verification != modelrecipe.StateVerified {
		fmt.Printf("  state  %s (%s)\n", state.Verification, state.Reason)
	}
	return nil
}

// registerModels publishes exact physical inventories and their supplied source
// declaration. It never derives recipes, selects runtimes or changes activation.
func registerModels(args []string) error {
	flags := flag.NewFlagSet("recipe register", flag.ContinueOnError)
	root := flags.String("root", "", "root containing the declared model directories")
	declaration := flags.String("spec", "", "JSON array of exact model, tensor, source and license identities")
	inspection := flags.String("inspection", "", "saved inspection JSON to replay against one model directory or GGUF")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *inspection != "" {
		if flags.NArg() != 1 || *root != "" || *declaration != "" {
			return errors.New("usage: recipe register -inspection JSON MODEL_DIRECTORY_OR_GGUF")
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return registerInspection(context.Background(), roots.Store, flags.Arg(0), *inspection)
	}
	if flags.NArg() != 0 || *root == "" || *declaration == "" {
		return errors.New("usage: recipe register -root MODELS -spec JSON")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	ctx := context.Background()
	batch, err := modelartifact.PrepareRegistration(ctx, *root, *declaration)
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	if err := modelartifact.PreserveRawFileDescriptors(ctx, store, &batch); err != nil {
		return err
	}
	// Include physical locations in the idempotency key: the same exact models
	// may be registered at another root without changing their identities.
	identityBytes, err := json.Marshal(batch)
	if err != nil {
		return err
	}
	identity, err := artifact.IdentifyBytes(artifact.KindFile, identityBytes)
	if err != nil {
		return err
	}
	batch.Key = "recipe/registration/" + identity.DigestHex()
	if _, err := artifact.Publish(ctx, store, batch); err != nil {
		return err
	}
	fmt.Printf("registered=%d source_declaration=%s; exact model, tensor, source and license identities checked; model bytes copied=0; runtime execution and activation did not run\n", len(batch.Manifests), batch.Contents[0].Descriptor.ID)
	return nil
}

// handoffAttempt preserves the public output while returning every exact
// published observation, in the order published, to the parent of the run
// under ctx (handoffFile); an attempt that was not published is
// left out, and none published hands off nothing. The parent owns this unique
// path until child completion; exclusive creation refuses stale or repeated
// handoffs.
func handoffAttempt(ctx context.Context, attempts []artifact.ID) error {
	path := handoffFile(ctx)
	published := slices.DeleteFunc(slices.Clone(attempts), func(attempt artifact.ID) bool { return !attempt.Valid() })
	if path == "" || len(published) == 0 {
		return nil
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, clioptions.PrivateFileMode)
	if err != nil {
		return fmt.Errorf("serving attempt handoff: %w", err)
	}
	return errors.Join(clioptions.WriteJSON(file, published), file.Close())
}
