package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/discovery"
	"overgo/internal/hfrepo"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingattempt"
)

// generationCatalog is what the store generation workspace needs from the
// media capability catalog, supplied by the assembly root so this package
// names no media executor package: one executor per media task, the
// controls a stage's request declares for a model directory, and the
// media artifact an executor's output becomes.
type generationCatalog struct {
	Avatar  media.AvatarRenderer
	encoder avatarEncoder
	Execute map[recipe.Task]capabilityruntime.Executor
	Plan    map[recipe.Task]capabilityruntime.Executor
	// Preview shows, per task that previews, what a run reads of its input before any run (a MOSS depth section's map).
	Preview       map[recipe.Task]capabilityruntime.Executor
	Controls      func(entry recipe.ModuleID, directory string) ([]workflowControl, string)
	OutputContent func(output any) (artifact.Content, error)
	// Levels reads, per task whose answer is given at levels, those levels from a model's directory (a forecast's
	// quantiles, WorkflowCapability.Levels).
	Levels map[recipe.Task]func(directory string) ([]float64, error)
}

// BindGenerationCatalog builds the catalog from a capability catalog's
// executors, its control declarations and its output publisher, so the
// launcher and the tests bind the same shape once while the catalog's own
// types stay outside this package: a capability names its executor, and its
// controls are the one declaration internal/media holds, their defaults
// resolved only when the workspace asks for them.
func BindGenerationCatalog[
	Capability interface {
		Executor() capabilityruntime.Executor
		Planner() capabilityruntime.Executor
		// Previewer reports what shows a run's input before any run, nil where the capability previews nothing.
		Previewer() capabilityruntime.Executor
		// Leveller reports what reads the levels of the capability's answer from a model's directory, nil where its
		// answer has none.
		Leveller() func(directory string) ([]float64, error)
		AvatarRenderer() media.AvatarRenderer
		avatarEncoder
	},
](
	catalog map[recipe.Task]Capability,
	controls func(recipe.ModuleID, string) ([]workflowControl, string),
	output func(any) (artifact.Content, error),
) generationCatalog {
	execute, preview := make(map[recipe.Task]capabilityruntime.Executor, len(catalog)), map[recipe.Task]capabilityruntime.Executor{}
	levels := map[recipe.Task]func(string) ([]float64, error){}
	plan := map[recipe.Task]capabilityruntime.Executor{}
	var avatar media.AvatarRenderer
	var encoder avatarEncoder
	for task, capability := range catalog {
		if task == recipe.TaskVideoGen {
			avatar = capability.AvatarRenderer()
			encoder = capability
		}
		execute[task] = capability.Executor()
		if planner := capability.Planner(); planner != nil {
			plan[task] = planner
		}
		if previewer := capability.Previewer(); previewer != nil {
			preview[task] = previewer
		}
		if leveller := capability.Leveller(); leveller != nil {
			levels[task] = leveller
		}
	}
	return generationCatalog{
		Avatar:  avatar,
		encoder: encoder,
		Execute: execute,
		Plan:    plan,
		Preview: preview,
		Controls: func(entry recipe.ModuleID, directory string) ([]workflowControl, string) {
			declared, refusal := controls(entry, directory)
			return media.Resolved(declared), refusal
		},
		OutputContent: output,
		Levels:        levels,
	}
}

// storeGenerationWorkspace is the generation workspace over the store
// (professional GUI campaign, gui-generation-workspace): every active or
// candidate media recipe the store declares lists as a capability with the controls
// its request declares and the media inputs its recipe binds, executes
// through the same executors the recipe command uses, and publishes its
// output as a media artifact. Any launcher gets it with the store; no
// flag and no model name is involved.
type storeGenerationWorkspace struct {
	store   *overgodb.Store
	catalog generationCatalog
	limit   int
	mu      sync.Mutex
	memo    *discovery.Memo
}

// NewStoreGenerationWorkspace binds the workspace to the store and to the
// capability catalog the recipe command shares.
func NewStoreGenerationWorkspace(store *overgodb.Store, catalog generationCatalog, limit int) *storeGenerationWorkspace {
	return &storeGenerationWorkspace{store: store, catalog: catalog, limit: limit}
}

// generationTasks are the tasks a generation capability serves: the media
// outputs, the text answer to a question about an image, and what a model of
// numbers gives a series or a table. The last two were left out, so the
// forecasting and table models the store activates were listed to no page:
// the page's real-use journey, the first to ask a served store for them,
// found neither (page-close/real-use, 2026-11-28).
var generationTasks = []recipe.Task{recipe.TaskImageGen, recipe.TaskVideoGen, recipe.TaskSpeech, recipe.TaskAudioGeneration, recipe.TaskVQA, recipe.TaskForecast, recipe.TaskTabular, recipe.TaskActivityDetection, recipe.TaskImageEmbedding}

// generationRunKeyPrefix roots every generation run record's batch key.
const generationRunKeyPrefix = "generation/run/"

// recordedInput is the request document the runtime recorded for an
// executed output (the decoded request under the capability's input
// schema): the run cites it as its input, so a gallery re-opens the
// record beside the output and a page regenerates from it. A bare
// output outside the measured envelope records none.
func recordedInput(output any) (artifact.Content, bool) {
	measured, ok := output.(capabilityruntime.Measured)
	if !ok || measured.Input.Descriptor.ID == (artifact.ID{}) {
		return artifact.Content{}, false
	}
	return measured.Input, true
}

// WorkflowCapabilities lists one capability per active or candidate media
// recipe with present bytes, controls declared by the executor's request
// type, its verification beside it, and a refusal on the entry when its
// request carries what a page cannot type.
func (workspace *storeGenerationWorkspace) WorkflowCapabilities(ctx context.Context, kind WorkflowKind) ([]WorkflowCapability, error) {
	if workspace == nil || kind != workflowGeneration {
		return nil, nil
	}
	// Retain verified file identities; refresh activations on every read.
	workspace.mu.Lock()
	defer workspace.mu.Unlock()
	if err := workspace.store.Refresh(ctx); err != nil {
		return nil, err
	}
	if workspace.memo == nil {
		workspace.memo = discovery.LoadMemo(ctx, workspace.store)
	}
	entries, _, err := discovery.CapabilityCatalogForTasks(ctx, workspace.store, workspace.limit, workspace.memo, generationTasks...)
	if err != nil {
		return nil, err
	}
	var capabilities []WorkflowCapability
	listed := map[artifact.ID]bool{}
	for _, entry := range entries {
		if !entry.Present {
			continue
		}
		listed[entry.Model] = true
		for _, capability := range entry.Capabilities {
			if capability.Stale != "" || !slices.Contains(generationTasks, capability.Task) {
				continue
			}
			if _, known := workspace.catalog.Execute[capability.Task]; !known {
				continue
			}
			selection, executionErr := modelrecipe.ResolveActiveExecution(ctx, workspace.store, entry.Model, capability.Task, modelrecipe.SessionWarm)
			program, refusal, state := selection.Program, "", modelrecipe.StateVerified
			if executionErr != nil {
				// An activation whose execution the store cannot resolve (a
				// recipe declaring no component session, a model without a
				// recorded extent) lists with the reason rather than failing
				// the workspace for every other activation.
				var err error
				if _, program, err = modelrecipe.ResolveActiveCapability(ctx, workspace.store, entry.Model, capability.Task); err != nil {
					return nil, fmt.Errorf("generation workspace: %s for %s: %w", capability.Task, entry.Model, err)
				}
				refusal, state = executionErr.Error(), modelrecipe.StateBroken
			}
			// One with no directory here is listed without it.
			directory, _ := workspace.executionPath(ctx, entry.Model, entry.Location)
			if listing, staged := workspace.listing(entry, directory, program, selection, refusal, state); staged {
				capabilities = append(capabilities, listing)
			}
		}
	}
	registered, _, err := discovery.RegisteredCatalog(ctx, workspace.store, workspace.limit, workspace.memo)
	if err != nil {
		return nil, err
	}
	for _, entry := range registered {
		if !entry.Present || listed[entry.Model] || len(entry.Capabilities) != 0 {
			continue
		}
		directory, err := workspace.executionPath(ctx, entry.Model, entry.Location)
		if err != nil {
			capabilities = append(capabilities, unlistable(entry, "", err))
			continue
		}
		candidates := workspace.candidates(ctx, entry, directory)
		if len(candidates) == 0 {
			candidates = unrecipedMedia(entry, directory)
		}
		capabilities = append(capabilities, candidates...)
	}
	return capabilities, nil
}

// listing is the capability a page shows for program over entry's files, with the controls its first stage declares;
// staged is false for a program with no stage to run.
func (workspace *storeGenerationWorkspace) listing(entry discovery.CatalogEntry, directory string, program recipe.Program, execution modelrecipe.CapabilityEvidenceSelection, refusal string, state modelrecipe.VerificationState) (WorkflowCapability, bool) {
	definition := program.Definition()
	// Music is offered only through a verified, active four-stage recipe.
	if definition.Task == recipe.TaskAudioGeneration && (state != modelrecipe.StateVerified || refusal != "" || directory == "") {
		return WorkflowCapability{}, false
	}
	stages := program.Stages()
	if len(stages) == 0 {
		return WorkflowCapability{}, false
	}
	var declared []workflowControl
	if workspace.catalog.Controls != nil && refusal == "" {
		declared, refusal = workspace.catalog.Controls(stages[0].Module.ID, directory)
	}
	// The levels a forecast is given at are the model's to say; one whose files do not say them is listed with that
	// as the reason it cannot run, since its answer could not be read.
	var levels []float64
	if read := workspace.catalog.Levels[definition.Task]; read != nil && refusal == "" {
		var err error
		if levels, err = read(directory); err != nil {
			refusal = fmt.Sprintf("the levels of the model's answer are unavailable: %v", err)
		}
	}
	var avatar media.AvatarRenderer
	var encoder avatarEncoder
	if definition.Task == recipe.TaskVideoGen && directory != "" && nativeControl(declared, "reference_1").Media == "image" && nativeControl(declared, "driving_audio").Media == "audio" {
		avatar = workspace.catalog.Avatar
		encoder = workspace.catalog.encoder
	}
	return WorkflowCapability{
		Task: definition.Task, Recipe: definition.ID, Stages: stages,
		Inputs: definition.Inputs, Outputs: definition.Outputs, Controls: declared, Levels: levels,
		Model: entry.Model, Name: filepath.Base(directory), Location: entry.Location, Refusal: refusal, Verification: state,
		execution: execution, directory: directory, avatar: avatar, encoder: encoder,
	}, true
}

// candidates lists each media recipe the catalog holds over entry's model, which nothing has activated: offered to run as
// validation would run it, with its state beside it, since nothing has verified it.
func (workspace *storeGenerationWorkspace) candidates(ctx context.Context, entry discovery.CatalogEntry, directory string) []WorkflowCapability {
	var candidates []WorkflowCapability
	for _, definition := range entry.Candidates {
		if _, known := workspace.catalog.Execute[definition.Task]; !known || !slices.Contains(generationTasks, definition.Task) {
			continue
		}
		// A candidate whose execution does not resolve is shown with why, as a broken activation is; one this build
		// cannot compile has no stage to show.
		program, err := modelrecipe.CompileCapability(definition)
		var execution modelrecipe.CapabilityEvidenceSelection
		if err == nil {
			execution, err = modelrecipe.CompileCandidateExecution(ctx, workspace.store, program)
		}
		refusal := ""
		if err != nil {
			refusal = err.Error()
		}
		if listing, staged := workspace.listing(entry, directory, program, execution, refusal, modelrecipe.StateNotVerified); staged {
			candidates = append(candidates, listing)
		}
	}
	return candidates
}

// unrecipedMedia lists a media model the store holds with no recipe this build can run, as a capability the page shows
// and cannot run, saying what it needs: a source profile names its task, and no recipe it holds compiles. A model whose files no
// profile names lists nothing here, since nothing can say what it would run.
func unrecipedMedia(entry discovery.CatalogEntry, directory string) []WorkflowCapability {
	identity, err := hfrepo.InspectIdentity(directory)
	if err != nil {
		return []WorkflowCapability{unlistable(entry, directory, fmt.Errorf("its files' identity: %w", err))}
	}
	source, err := modelrecipe.ResolveGenerationSource("", identity)
	if errors.Is(err, modelrecipe.ErrGenerationSourceAbsent) {
		return nil
	}
	if err != nil {
		return []WorkflowCapability{unlistable(entry, directory, err)}
	}
	if source.Task == recipe.TaskAudioGeneration || !slices.Contains(generationTasks, source.Task) {
		return nil
	}
	return []WorkflowCapability{{
		Task: source.Task, Model: entry.Model, Name: filepath.Base(directory), Location: entry.Location,
		Refusal: fmt.Sprintf("no %s recipe this build can run is held for this model: go run ./cmd/validate -onboard %s registers and validates one",
			source.Task, filepath.ToSlash(directory)),
		Verification: modelrecipe.StateNotVerified,
	}}
}

// unlistable is a present model the workspace cannot say what it would run, listed with no task and why, so the
// page names the model it leaves out rather than leaving it out unsaid.
func unlistable(entry discovery.CatalogEntry, directory string, err error) WorkflowCapability {
	capability := WorkflowCapability{
		Model: entry.Model, Location: entry.Location, Verification: modelrecipe.StateNotVerified,
		Refusal: fmt.Sprintf("the workspace cannot say what this model would run: %v", err),
	}
	capability.Name = entry.Model.String()
	if directory != "" {
		capability.Name = filepath.Base(directory)
	}
	return capability
}

// ExecuteWorkflow runs a listed capability against its model bytes with the
// execution its listing resolved and the request the page typed, publishes
// the output as a media artifact and a run record, and returns both as the
// operation's receipt.
func (workspace *storeGenerationWorkspace) ExecuteWorkflow(ctx context.Context, kind WorkflowKind, capability WorkflowCapability, raw json.RawMessage, reporter operation.Reporter) (operation.Completion, error) {
	if workspace == nil || ctx == nil || reporter == nil || kind != workflowGeneration {
		return operation.Completion{}, errors.New("generation workspace: workflow is not admitted")
	}
	if capability.Refusal != "" {
		return operation.Completion{}, errors.New("generation workspace: " + capability.Refusal)
	}
	task, recipeID, listed := capability.Task, capability.Recipe, capability.execution.Activation.Definition
	execute, known := workspace.catalog.Execute[task]
	if capability.planOnly {
		execute, known = workspace.catalog.Plan[task]
	}
	if !known || listed.ID != recipeID || listed.Task != task {
		return operation.Completion{}, fmt.Errorf("generation workspace: recipe %s is not a listed %s capability", recipeID, task)
	}
	if workspace.catalog.OutputContent == nil {
		return operation.Completion{}, errors.New("generation workspace: the catalog publishes no output")
	}
	// The submission's sources (a prompt enhancement the page accepted) are
	// the run's inputs beside its request, so the original stays its source.
	sources := workflowSources(ctx)
	started := time.Now()
	begin, beginErr := processmeasure.Counter()
	var repository artifact.Repository = workspace.store
	phases := generationPhases(capability.Stages)
	if len(phases) != 0 {
		reporter.Text("Loading model")
		repository = &generationProgressRepository{Store: workspace.store, recipe: recipeID, phases: phases, reporter: reporter}
	}
	// Each sampling step the model finishes is the operation's progress, which the page shows as the run goes
	// (moss-page/result).
	stepped := processmeasure.WithSteps(ctx, func(done, total int) {
		steps := uint64(total)
		reporter.Progress(uint64(done), &steps)
	})
	output, err := execute(stepped, repository, capability.directory, capability.execution, string(raw))
	end, endErr := processmeasure.Counter()
	// A start that could not be read is no time: the run had been recorded as lasting since the counter's zero.
	err = errors.Join(err, beginErr, endErr)
	measured, _ := output.(capabilityruntime.Measured)
	var content artifact.Content
	if err == nil {
		content, err = workspace.catalog.OutputContent(capabilityruntime.Unwrap(output))
	}
	if err != nil {
		completion, failed := failWorkflow(ctx, workspace.store, recipeID, sources, generationFailure, err)
		workspace.observe(ctx, capability, completion.Run, started, end-begin, measured, failed)
		return completion, failed
	}
	// The recorded request is the run's input: the record a gallery opens.
	inputs := slices.Clone(sources)
	request, recorded := recordedInput(output)
	if recorded {
		inputs = append(inputs, request.Descriptor.ID)
	}
	// What the output was drawn from, where it says so, is an output of the run beside it, which the page shows; so is
	// the picture it was before its finishing sharpened it, the run's first output (moss-sharpened-pair).
	published := []artifact.Content{content}
	if before, sharpened := beforeFinishing(capabilityruntime.Unwrap(output)); sharpened && err == nil {
		var first artifact.Content
		if first, err = workspace.catalog.OutputContent(before); err == nil {
			published = append([]artifact.Content{first}, published...)
		}
	}
	if used, drawn, usedErr := promptsUsedContent(capabilityruntime.Unwrap(output)); usedErr != nil {
		err = usedErr
	} else if drawn {
		published = append(published, used)
	}
	saved, tailErr := savedTailContents(capabilityruntime.Unwrap(output))
	if tailErr == nil && saved == nil && recorded {
		saved, tailErr = workspace.storedTail(ctx, recipeID, request.Descriptor.ID, content.Descriptor.ID)
	}
	published, err = append(published, saved...), errors.Join(err, tailErr)
	outputs := make([]artifact.ID, len(published))
	for index, output := range published {
		outputs[index] = output.Descriptor.ID
	}
	var run runrecord.Run
	if err == nil {
		var requestID artifact.ID
		if recorded {
			requestID = request.Descriptor.ID
		}
		run, err = runrecord.NewRunWithRequest(recipeID, runrecord.OutcomeSucceeded, inputs, requestID, outputs, "")
	}
	var batch artifact.Batch
	if err == nil {
		batch, err = run.Batch(generationRunKeyPrefix + run.ID.String())
	}
	if err == nil {
		if recorded {
			batch.Contents = append(batch.Contents, request)
		}
		batch.Contents = append(batch.Contents, published...)
		_, err = artifact.Publish(ctx, workspace.store, batch)
	}
	if err != nil {
		// A Stop in this window, or any refused publication, ends as a recorded run: the operation's
		// completion needs one, and no success was stored for it to name.
		completion, failed := failWorkflow(ctx, workspace.store, recipeID, sources, generationFailure, err)
		workspace.observe(ctx, capability, completion.Run, started, end-begin, measured, failed)
		return completion, failed
	}
	workspace.observe(ctx, capability, run.ID, started, end-begin, measured, nil)
	reporter.Publishing()
	return operation.Completion{Run: run.ID, Outputs: outputs}, nil
}

// generationPreview is what a preview shows of a run's input: a stored picture (a MOSS depth section's map) and its
// media type, which a page shows beside the controls it previews.
type generationPreview struct {
	Output    artifact.ID `json:"output"`
	MediaType string      `json:"media_type"`
}

// PreviewWorkflow shows what a listed capability's run would read of the page's request before any run, as the
// capability's preview makes it (a MOSS depth section's depth map as the workflow's PreviewImage shows it), and stores
// it so the page shows it; a capability that previews nothing answers errWorkflowPreviewUnavailable. A preview is one
// picture, so its page is the whole of it.
func (workspace *storeGenerationWorkspace) PreviewWorkflow(ctx context.Context, kind WorkflowKind, task recipe.Task, recipeID artifact.ID, raw json.RawMessage, _, _ int) (any, error) {
	capabilities, err := workspace.WorkflowCapabilities(ctx, kind)
	if err != nil {
		return nil, err
	}
	capability, err := selectWorkflowCapability(capabilities, task, recipeID)
	if err != nil {
		return nil, err
	}
	preview := workspace.catalog.Preview[task]
	if preview == nil || workspace.catalog.OutputContent == nil {
		return nil, errWorkflowPreviewUnavailable
	}
	if capability.Refusal != "" {
		return nil, errors.New("generation workspace: " + capability.Refusal)
	}
	if _, err := validateWorkflowInput(capability.Controls, raw); err != nil {
		return nil, err
	}
	output, err := preview(ctx, workspace.store, capability.directory, capability.execution, string(raw))
	if err != nil {
		return nil, err
	}
	content, err := workspace.catalog.OutputContent(capabilityruntime.Unwrap(output))
	if err != nil {
		return nil, err
	}
	if _, err := artifact.Publish(ctx, workspace.store, artifact.Batch{Key: "generation/preview/" + content.Descriptor.ID.String(),
		Artifacts: []artifact.Descriptor{content.Descriptor}, Contents: []artifact.Content{content}}); err != nil {
		return nil, err
	}
	return generationPreview{Output: content.Descriptor.ID, MediaType: content.Descriptor.MediaType}, nil
}

// generationPhases names the existing image pipeline's user-visible stages.
func generationPhases(stages []recipe.Stage) map[recipe.NodeID]string {
	labels := map[recipe.NodeID]string{}
	for _, stage := range stages {
		var label string
		switch stage.Module.ID {
		case modelrecipe.ModuleLatentImagePrepare:
			label = "Processing prompt"
		case modelrecipe.ModuleLatentImageIntegrate:
			label = "Generating image"
		case modelrecipe.ModuleLatentImageDecode:
			label = "Decoding image"
		}
		if label != "" {
			labels[stage.Node.ID] = label
		}
	}
	return labels
}

// generationProgressRepository projects durable stages onto the operation stream.
// Failed commits and receipts for other recipes publish no progress.
type generationProgressRepository struct {
	*overgodb.Store
	recipe   artifact.ID
	phases   map[recipe.NodeID]string
	reporter operation.Reporter
}

// Commit publishes progress only after the underlying stage batch is durable.
func (repository *generationProgressRepository) Commit(ctx context.Context, batch artifact.Batch) (artifact.CommitID, error) {
	id, err := repository.Store.Commit(ctx, batch)
	if err != nil {
		return id, err
	}
	for _, content := range batch.Contents {
		if content.Descriptor.Schema != runrecord.StageReceiptSchema {
			continue
		}
		receipt, parseErr := runrecord.ParseStageReceipt(content.Data)
		if parseErr != nil || receipt.Recipe != repository.recipe || receipt.State != runrecord.StageRunning {
			continue
		}
		if label := repository.phases[receipt.Node]; label != "" {
			repository.reporter.Text(label)
		}
	}
	return id, nil
}

// generationFailure is the failure code a failed media execution records.
const generationFailure = "generation_failed"

// observe records one media execution as the serving attempt the scorecard
// counts. The output is already made or refused, so a record the store
// refuses fails nothing.
func (workspace *storeGenerationWorkspace) observe(ctx context.Context, capability WorkflowCapability, run artifact.ID, started time.Time, wall time.Duration, measured capabilityruntime.Measured, cause error) {
	// A Fantasi plan returns codes. A recovered recording runs no synthesis stages.
	if capability.planOnly || (capability.Task == recipe.TaskAudioGeneration && cause == nil && len(measured.Phases) == 0) {
		return
	}
	// The run the executor recorded is the one that made the attempt; the workspace's stands in where it reported none.
	if measured.Run.Valid() {
		run = measured.Run
	}
	_, _ = servingattempt.RecordWholeOutput(context.WithoutCancel(ctx), workspace.store, servingattempt.WholeOutput{
		Model: capability.Model, Recipe: capability.Recipe, Run: run, Task: capability.Task, Started: started, Wall: wall,
		Load: measured.Load, Decode: measured.Decode, OutputTokens: measured.OutputTokens,
		// The server's process holds other models, so the executor's own peak is the attempt's, and a zero of it is a
		// measurement only where the session's meter was read: a model with no meter, a failed read and a stored answer
		// leave the peak absent, which the scorecard must not read as a model that runs on the host.
		PeakDeviceBytes: measured.PeakDeviceBytes, PeakMeasured: cause == nil && measured.PeakMeasured, Preset: media.PresetOf(measured.Output), Encoding: media.EncodingOf(measured.Output), Cause: cause,
	})
}

// executionPath names the model directory an executor reads: every media
// capability resolves a repository directory (config beside weights), so
// the most specific directory recorded for the model serves when the store
// holds one (a composite's own, never the parent its inventory shares),
// else the directory holding the present file the catalog resolved.
func (workspace *storeGenerationWorkspace) executionPath(ctx context.Context, model artifact.ID, location string) (string, error) {
	path, err := discovery.ExecutionDirectory(ctx, workspace.store, model)
	if !errors.Is(err, discovery.ErrNoBytesOnDisk) {
		return path, err
	}
	if location == "" {
		return "", fmt.Errorf("generation workspace: model %s has no bytes on disk", model)
	}
	return filepath.Dir(location), nil
}

// promptsUsedContract is the document of what a picture was drawn from, its prompt and negative prompt, published
// beside it as an output of its run (moss-prompts-used).
var promptsUsedContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: "application/json", Schema: "overgo.prompts-used.v1"}

// promptsUsed is what a picture was drawn from, as the MOSS Ultra workflow shows it beside each section's picture
// ("Prompt used", "Negative prompt used").
type promptsUsed struct {
	Prompt         string `json:"prompt"`
	NegativePrompt string `json:"negative_prompt"`
}

// promptsUsedContent is the document of the prompt and negative prompt output was drawn from, where it says so (a MOSS
// picture, latentimage EncodedImage.DrawnFrom), and false where it says nothing.
func promptsUsedContent(output any) (artifact.Content, bool, error) {
	drawn, says := output.(interface {
		DrawnFrom() (prompt, negative string)
	})
	if !says {
		return artifact.Content{}, false, nil
	}
	prompt, negative := drawn.DrawnFrom()
	if prompt == "" && negative == "" {
		return artifact.Content{}, false, nil
	}
	content, err := artifact.JSONContent(promptsUsedContract, promptsUsed{Prompt: prompt, NegativePrompt: negative})
	return content, err == nil, err
}

// h3TailContract is the tail a reference shot saved for its next hop, the .h3latent a continued hop names
// (continuation_latent_id), and h3DriftContract a first hop's drift numbers, each published beside its clip as an output
// of its run.
var (
	h3TailContract  = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: "application/octet-stream", Schema: "overgo.h3latent.v1"}
	h3DriftContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.h3-drift.v1"}
)

// savedTailContents are the tail output saved and its drift numbers, where it says so (latentvideo
// EncodedVideo.SavedTail), and none where it saved no tail.
func savedTailContents(output any) ([]artifact.Content, error) {
	saved, says := output.(interface{ SavedTail() ([]byte, [][]float32) })
	if !says {
		return nil, nil
	}
	tail, drift := saved.SavedTail()
	if tail == nil {
		return nil, nil
	}
	content, err := h3TailContract.OwnedContentBytes(tail)
	contents := []artifact.Content{content}
	if err == nil && drift != nil {
		content, err = artifact.JSONContent(h3DriftContract, drift)
		contents = append(contents, content)
	}
	return contents, err
}

// storedTail holds the tail and the drift numbers an earlier run of request published beside clip, none where it
// published none: a request the store answers comes back as its clip alone, and a next hop continues from its tail.
func (workspace *storeGenerationWorkspace) storedTail(ctx context.Context, recipeID, request, clip artifact.ID) (saved []artifact.Content, err error) {
	producers, err := workspace.store.Parents(ctx, clip)
	if err != nil {
		return nil, err
	}
	for _, edge := range producers {
		if edge.Relation != artifact.RelationProducedBy || edge.Parent.Kind() != artifact.KindRun {
			continue
		}
		run, err := runrecord.RequireRun(ctx, workspace.store, edge.Parent)
		if err != nil {
			return nil, err
		}
		if run.Recipe != recipeID || run.Request != request {
			continue
		}
		beside := slices.DeleteFunc(slices.Clone(run.Outputs), func(id artifact.ID) bool { return id == clip })
		if err := artifact.ReadContents(ctx, workspace.store, beside, func(content artifact.Content) error {
			if schema := content.Descriptor.Schema; schema == h3TailContract.Schema || schema == h3DriftContract.Schema {
				saved = append(saved, content)
			}
			return nil
		}); err != nil || len(saved) != 0 {
			return saved, err
		}
	}
	return nil, nil
}

// beforeFinishing is the picture output was before its finishing sharpened it, as its capability publishes a picture,
// where it says so (a MOSS picture, latentimage EncodedImage.BeforeFinishing), and false where it was not sharpened.
func beforeFinishing(output any) (any, bool) {
	finished, says := output.(interface{ BeforeFinishing() (any, bool) })
	if !says {
		return nil, false
	}
	return finished.BeforeFinishing()
}
