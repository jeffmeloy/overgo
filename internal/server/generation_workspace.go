package server

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/media"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/speechrecognition"
	"overgo/internal/strictjson"
)

type workflowControlType string

const (
	workflowControlText       workflowControlType = "text"
	workflowControlInteger    workflowControlType = "integer"
	workflowControlNumber     workflowControlType = "number"
	workflowControlBoolean    workflowControlType = "boolean"
	workflowControlDataset    workflowControlType = "dataset"
	workflowControlCheckpoint workflowControlType = "checkpoint"
	workflowControlOutput     workflowControlType = "managed-output"
	// workflowControlArtifact names an artifact the store holds; a page
	// fills it from a media card's stored id rather than typing it.
	workflowControlArtifact workflowControlType = "artifact"
	// workflowControlObject is a setting a page sets field by field, each one of its Fields (a MOSS section's
	// schedule); workflowControlList is one it sets as items, each its Item (the adapters a section stacks).
	workflowControlObject workflowControlType = "object"
	workflowControlList   workflowControlType = "list"
)

type workflowControl struct {
	Name     string              `json:"name"`
	Type     workflowControlType `json:"type"`
	Required bool                `json:"required,omitzero"`
	Advanced bool                `json:"advanced,omitzero"`
	Help     string              `json:"help,omitzero"`
	// Choices are the values the model's artifact exports for the field;
	// a page offers them instead of a free input.
	Choices []string `json:"choices,omitempty"`
	// Default describes the field left unset. A hint shows a recipe default that a preset may override.
	// A null default leaves the field to the model or selected preset.
	Default     any `json:"default,omitempty"`
	hint        bool
	nativeModel string
	fixed       float64
	Shape       *media.FrameShape `json:"shape,omitempty"`
	// With names the field the control applies with (a clip's upscale level, its upscale): a request is given Default
	// only where it asks for that field, and a page may offer the control beside it.
	With string `json:"with,omitzero"`
	// Label and Media describe an artifact slot: what a page calls it and
	// the kind of stored file it takes (image, video, audio), so the page
	// lists matching intakes beside it and routes an attachment to it.
	Label string `json:"label,omitzero"`
	Media string `json:"media,omitzero"`
	// Format is the catalog format a dataset control takes: a page offers the
	// catalogued datasets that hold it by name. A dataset control with none
	// takes an identity typed in, as a dataset the catalog does not hold needs.
	Format string `json:"format,omitzero"`
	// Bounds are a numeric control's declared default, step and rate, from
	// which a page derives its presets (aspect ratios, durations).
	Bounds *workflowControlBounds               `json:"bounds,omitempty"`
	Audio  *speechrecognition.InputRequirements `json:"audio,omitempty"`
	// Role is the common control the field is on every media page (guidance strength is "guidance" whatever the
	// model's request calls it), the name a page shows it by where it has no label.
	Role string `json:"role,omitzero"`
	// Fields are an object control's own controls and Item a list control's one item, which a page sets as it sets a
	// request's fields and which a value is validated by part by part.
	Fields []workflowControl `json:"fields,omitempty"`
	Item   *workflowControl  `json:"item,omitempty"`
	// Settings are what each of the control's choices fills in a request that sets nothing (a preset's steps,
	// schedule and size), each an object of the request's fields, which a page sets its controls to on the choice.
	Settings map[string]json.RawMessage `json:"settings,omitempty"`
	// Shows are, for each of a choice control's choices, the controls it shows: a control a choice names is shown and
	// sent only while a choice naming it is chosen (a MOSS prompt mode's fields, moss-prompt-mode).
	Shows map[string][]string `json:"shows,omitempty"`
	// Whole says the control's value is the whole request (a forecast's series): a page sends it among its controls as
	// any other, and the request the executor is given is the value alone (wholeRequest).
	Whole bool `json:"whole,omitzero"`
	// Names are the plain names a page offers a choice control's choices by (a MOSS Ultra section's), each its value the
	// choice; a choice with none is offered as written (moss-page/sections).
	Names map[string]string `json:"names,omitempty"`
	// Group is the group of tuning a page shows the control in behind its disclosure (a MOSS request's sampling), none
	// where it stands alone (moss-page/groups).
	Group string `json:"group,omitzero"`
}

func audioFormatMessage(audio *speechrecognition.InputRequirements) string {
	if audio == nil {
		return "Audio format does not match this model. Attach a compatible audio file."
	}
	channels := fmt.Sprintf("%d-channel", audio.Format.Channels)
	if audio.Format.Channels == 1 {
		channels = "mono"
	} else if audio.Format.Channels == 2 {
		channels = "stereo"
	}
	return fmt.Sprintf("This model needs %d Hz %s audio. Record in Transcribe or attach a compatible audio file.", audio.Format.SampleRate, channels)
}

// workflowControlBounds is a numeric control's declared default, the step a
// valid value moves by (zero when any value is valid) and, for a frame
// count, the frames one second holds.
type workflowControlBounds struct {
	Default int `json:"default"`
	Step    int `json:"step,omitzero"`
	Rate    int `json:"rate,omitzero"`
}

// slotMedia: the media kinds an artifact slot may declare.
var slotMedia = map[string]bool{"": true, "image": true, "video": true, "audio": true}

type WorkflowCapability struct {
	Task     recipe.Task       `json:"task"`
	Recipe   artifact.ID       `json:"recipe,omitzero"`
	Stages   []recipe.Stage    `json:"stages"`
	Inputs   []recipe.Input    `json:"inputs,omitempty"`
	Outputs  []recipe.Output   `json:"outputs"`
	Controls []workflowControl `json:"controls"`
	// Levels are the levels of the quantiles a forecasting model answers with. Its answer is one flat list, each step
	// its point value and then its value at each level, so a page reads the list in steps of one more than these and
	// draws the point values as the forecast, between the values at the lowest and highest level.
	Levels []float64 `json:"levels,omitempty"`
	// Model and Name identify the activated model behind a store-derived
	// capability, so a task served by several models lists each of them;
	// Refusal names why the page cannot run this one (its request carries
	// what no page can type), and such a capability is listed, not run.
	Model    artifact.ID `json:"model,omitzero"`
	Name     string      `json:"name,omitzero"`
	Location string      `json:"location,omitzero"`
	Refusal  string      `json:"refusal,omitzero"`
	// Verification is what the store records of the model's verification for the task, shown beside a capability
	// that runs whatever it says: a candidate nothing has verified runs as an activated one does.
	Verification modelrecipe.VerificationState `json:"verification,omitzero"`
	// Host: the run executes on the host processor and needs no device memory.
	Host bool `json:"host,omitzero"`
	// Note states what the page cannot derive from the controls, such as how
	// a run learns from its dataset.
	Note string `json:"note,omitzero"`
	// model is projected from the compiled recipe by native workspace owners.
	// It must not be inferred from an unrelated co-hosted text runner.
	model artifact.ID
	// workspace is the member of a workspace set that listed the capability,
	// so its run goes there without listing again.
	workspace WorkflowWorkspaceAPI
	// execution and directory are what a store generation listing resolved,
	// so its run resolves neither again.
	execution modelrecipe.CapabilityEvidenceSelection
	directory string
	// Native streaming remains attached to the selected workspace capability;
	// aggregating workspaces does not create a separate audio registry.
	transcriptionStream func(context.Context, speechrecognition.StreamRequest) (*transcriptionHTTPStream, error)
	// liveTranscription transcribes one chunk of a page's live stream, resumed from the chunk before (liveTranscription).
	liveTranscription func(context.Context, liveTranscriptionRequest) (liveTranscriptionAnswer, error)
}

type WorkflowKind string

const (
	workflowGeneration WorkflowKind = "generation"
	WorkflowTraining   WorkflowKind = "training"
	workflowExport     WorkflowKind = "export"
	workflowModelBuild WorkflowKind = "model-builder"
)

type WorkflowWorkspaceAPI interface {
	WorkflowCapabilities(context.Context, WorkflowKind) ([]WorkflowCapability, error)
	// ExecuteWorkflow runs a capability the workspace listed, as listed.
	ExecuteWorkflow(context.Context, WorkflowKind, WorkflowCapability, json.RawMessage, operation.Reporter) (operation.Completion, error)
}

// workflowPreviewAPI is a workflow workspace that shows one page of a run's
// input as the run would read it, before any run.
type workflowPreviewAPI interface {
	PreviewWorkflow(ctx context.Context, kind WorkflowKind, task recipe.Task, recipeID artifact.ID, raw json.RawMessage, position, limit int) (any, error)
}

// workflowSizeAPI is a workflow workspace that answers the bytes a run of an
// admitted submission would write, before any run; 0 is no answer.
type workflowSizeAPI interface {
	workflowBytes(ctx context.Context, capability WorkflowCapability, raw json.RawMessage) (uint64, error)
}

type WorkflowWorkspaceSet []WorkflowWorkspaceAPI

// PreviewWorkflow asks the workspace that admits the task and recipe.
func (set WorkflowWorkspaceSet) PreviewWorkflow(ctx context.Context, kind WorkflowKind, task recipe.Task, recipeID artifact.ID, raw json.RawMessage, position, limit int) (any, error) {
	for _, workspace := range set {
		capabilities, err := workspace.WorkflowCapabilities(ctx, kind)
		if err != nil {
			return nil, err
		}
		_, err = selectWorkflowCapability(capabilities, task, recipeID)
		if errors.Is(err, errWorkflowNotAdmitted) {
			continue
		}
		if err != nil {
			return nil, err
		}
		return previewWorkflowIn(ctx, workspace, kind, task, recipeID, raw, position, limit)
	}
	return nil, errWorkflowNotAdmitted
}

// errWorkflowNotAdmitted: no workspace lists the task and recipe a request names.
var errWorkflowNotAdmitted = errors.New("workflow workspace: task and recipe are not admitted")

// errWorkflowPreviewUnavailable: the workflow reads its input only when it runs.
var errWorkflowPreviewUnavailable = errors.New("workflow workspace: this workflow has no input preview")

// previewWorkflowIn asks a workspace for a preview.
func previewWorkflowIn(ctx context.Context, workspace WorkflowWorkspaceAPI, kind WorkflowKind, task recipe.Task, recipeID artifact.ID, raw json.RawMessage, position, limit int) (any, error) {
	previewer, ok := workspace.(workflowPreviewAPI)
	if !ok {
		return nil, errWorkflowPreviewUnavailable
	}
	return previewer.PreviewWorkflow(ctx, kind, task, recipeID, raw, position, limit)
}

func failWorkflow(ctx context.Context, store artifact.Repository, recipeID artifact.ID, inputs []artifact.ID, failure string, cause error) (operation.Completion, error) {
	outcome := runrecord.OutcomeFailed
	if errors.Is(cause, context.Canceled) || errors.Is(cause, context.DeadlineExceeded) {
		outcome, failure = runrecord.OutcomeCancelled, ""
	}
	run, err := runrecord.NewRun(recipeID, outcome, inputs, nil, failure)
	if err == nil {
		batch, batchErr := run.Batch("workflow/failed-run/" + run.ID.String())
		if batchErr == nil {
			_, batchErr = artifact.CommitBatch(context.WithoutCancel(ctx), store, batch)
			if errors.Is(batchErr, artifact.ErrNoChange) {
				batchErr = nil
			}
		}
		err = batchErr
	}
	return operation.Completion{Run: run.ID}, errors.Join(cause, err)
}

func (set WorkflowWorkspaceSet) WorkflowCapabilities(ctx context.Context, kind WorkflowKind) ([]WorkflowCapability, error) {
	var capabilities []WorkflowCapability
	for _, workspace := range set {
		current, err := workspace.WorkflowCapabilities(ctx, kind)
		if err != nil {
			return nil, err
		}
		for _, capability := range current {
			capability.workspace = cmp.Or(capability.workspace, workspace)
			capabilities = append(capabilities, capability)
		}
	}
	return capabilities, nil
}

// ExecuteWorkflow runs the capability in the member workspace that listed it.
func (set WorkflowWorkspaceSet) ExecuteWorkflow(ctx context.Context, kind WorkflowKind, capability WorkflowCapability, raw json.RawMessage, reporter operation.Reporter) (operation.Completion, error) {
	if capability.workspace == nil {
		return operation.Completion{}, errWorkflowNotAdmitted
	}
	return capability.workspace.ExecuteWorkflow(ctx, kind, capability, raw, reporter)
}

type workflowRequest struct {
	Task   recipe.Task     `json:"task"`
	Recipe artifact.ID     `json:"recipe"`
	Input  json.RawMessage `json:"input"`
	// Sources are stored documents the run cites as inputs beside its
	// request: a prompt enhancement the page accepted keeps the original
	// prompt as the request's source. Each must be an artifact the
	// repository holds.
	Sources []artifact.ID `json:"sources,omitempty"`
	// Request, when set, numbers the submission: a repeat of it, as a retry
	// after a lost response is, is answered with the operation the first started
	// and starts none (see runLedger).
	Request string `json:"request,omitzero"`
}

type workflowResponse struct {
	Operation artifact.ID `json:"operation"`
}

// workflowSourcesKey carries a submission's sources to the workspace that
// records the run, since the workflow API takes the request bytes alone.
type workflowSourcesKey struct{}

// withWorkflowSources binds the sources a run cites to the context its
// execution receives.
func withWorkflowSources(ctx context.Context, sources []artifact.ID) context.Context {
	if len(sources) == 0 {
		return ctx
	}
	return context.WithValue(ctx, workflowSourcesKey{}, slices.Clone(sources))
}

// workflowSources reads the sources bound to an execution's context.
func workflowSources(ctx context.Context) []artifact.ID {
	sources, _ := ctx.Value(workflowSourcesKey{}).([]artifact.ID)
	return sources
}

// errSourceNotStored refuses a run that names a file the store lacks.
var errSourceNotStored = errors.New("workflow workspace: a source is not stored")

// validateWorkflowSources requires every source to be an artifact the
// repository holds with its content.
func validateWorkflowSources(ctx context.Context, repository *overgodb.Store, sources []artifact.ID) error {
	if len(sources) > 0 && repository == nil {
		return errors.New("workflow workspace: sources need a durable repository")
	}
	if len(sources) > 0 {
		if err := repository.Refresh(ctx); err != nil {
			return err
		}
	}
	for _, source := range sources {
		_, found, err := repository.Artifact(ctx, source)
		if err != nil {
			return err
		}
		available := false
		if found {
			if available, err = repository.HasContent(ctx, source); err != nil {
				return err
			}
		}
		if !available {
			return fmt.Errorf("%w: %s", errSourceNotStored, source)
		}
	}
	return nil
}

// workflowRoute serves one workflow kind's route over the workflow
// workspace; a launch without one answers 501 with what is missing.
func workflowRoute(kind WorkflowKind, serve func(*Handler, http.ResponseWriter, *http.Request, WorkflowKind)) routeHandler {
	return func(h *Handler, response http.ResponseWriter, request *http.Request) {
		if h.config.Workflows == nil {
			writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, string(kind)+" workspace is unavailable")
			return
		}
		serve(h, response, request, kind)
	}
}

func (h *Handler) workflowCapabilities(response http.ResponseWriter, request *http.Request, kind WorkflowKind) {
	capabilities, err := h.config.Workflows.WorkflowCapabilities(request.Context(), kind)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	if len(capabilities) == 0 {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, string(kind)+" workspace is unavailable")
		return
	}
	if err := validateWorkflowCapabilities(capabilities); err != nil {
		writeGenerationError(response, err)
		return
	}
	writeJSON(response, http.StatusOK, capabilities)
}

// admitWorkflow decodes a submission and holds it to the checks a run
// makes: an active capability, its controls, stored sources; a refusal
// is written.
func (h *Handler) admitWorkflow(response http.ResponseWriter, request *http.Request, kind WorkflowKind) (workflowRequest, WorkflowCapability, bool) {
	var body workflowRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return body, WorkflowCapability{}, false
	}
	capabilities, err := h.config.Workflows.WorkflowCapabilities(request.Context(), kind)
	if err != nil {
		writeGenerationError(response, err)
		return body, WorkflowCapability{}, false
	}
	capability, err := selectWorkflowCapability(capabilities, body.Task, body.Recipe)
	if err != nil {
		writeInvalidRequest(response, err)
		return body, WorkflowCapability{}, false
	}
	if _, err := validateWorkflowInput(capability.Controls, body.Input); err != nil {
		writeInvalidRequest(response, err)
		return body, WorkflowCapability{}, false
	}
	if err := validateWorkflowSources(request.Context(), h.repository, body.Sources); err != nil {
		writeInvalidRequest(response, err)
		return body, WorkflowCapability{}, false
	}
	return body, capability, true
}

func (h *Handler) workflowRun(response http.ResponseWriter, request *http.Request, kind WorkflowKind) {
	body, capability, admitted := h.admitWorkflow(response, request, kind)
	if !admitted {
		return
	}
	if body.Request != "" && !validRequestID(body.Request) {
		writeInvalidRequestMessage(response, "request must be 1 to 64 letters, digits, hyphens or underscores")
		return
	}
	if request.Header.Get("Accept") == "text/event-stream" {
		if kind != workflowGeneration || capability.Task != recipe.TaskSpeech {
			writeInvalidRequestMessage(response, "streaming output requires a speech generation capability")
			return
		}
		h.speechOutputStream(response, request, capability, body)
		return
	}
	id, _, err := h.startWorkflow(context.WithoutCancel(request.Context()), request.Context(), kind, capability, body)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	writeJSON(response, http.StatusAccepted, workflowResponse{Operation: id})
}

// startWorkflow submits once under the request number and identifies its owner.
// Only the owner binds execution cancellation and provisional output.
func (h *Handler) startWorkflow(ctx, wait context.Context, kind WorkflowKind, capability WorkflowCapability, body workflowRequest) (artifact.ID, bool, error) {
	if body.Request == "" {
		id, err := h.submitWorkflow(ctx, kind, capability, body.Input, body.Sources)
		return id, true, err
	}
	fingerprint, err := submissionFingerprint(body)
	if err != nil {
		return artifact.ID{}, false, err
	}
	key := string(kind) + "/" + body.Request
	entry, owner, err := h.runs.begin(key, fingerprint)
	if err != nil {
		return artifact.ID{}, false, err
	}
	var id artifact.ID
	started := false
	if owner {
		id, err = h.runs.run(key, entry, func() (artifact.ID, error) {
			opID, didStart, submitErr := h.submitNumberedWorkflow(ctx, kind, capability, body.Input, body.Sources, key, fingerprint)
			started = didStart
			return opID, submitErr
		})
	} else {
		id, err = entry.wait(wait)
	}
	return id, owner && started, err
}

// submitNumberedWorkflow binds a numbered submission atomically to a durable
// operation identity in OvergoDB before starting execution, returning or
// recovering the same operation across retries and server restarts (SQA-571).
// started is true only when this call actually started or recovered execution.
func (h *Handler) submitNumberedWorkflow(
	ctx context.Context,
	kind WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	sources []artifact.ID,
	key string,
	fingerprint [sha256.Size]byte,
) (artifact.ID, bool, error) {
	if h.repository == nil {
		return artifact.ID{}, false, errors.New("workflow workspace: durable repository required")
	}
	if boundID, found, completed, completion, err := resolveDurableSubmission(ctx, h.repository, key, fingerprint); err != nil {
		return artifact.ID{}, false, err
	} else if found {
		return h.resumeOrReturnSubmission(ctx, kind, capability, input, sources, key, fingerprint, boundID, completed, completion)
	}
	normalized, sources, err := h.prepareWorkflowInput(ctx, kind, capability, input, sources)
	if err != nil {
		return artifact.ID{}, false, err
	}
	opID, alreadyBound, completed, completion, err := claimDurableSubmission(ctx, h.repository, key, fingerprint, capability.Task, capability.Recipe)
	if err != nil {
		return artifact.ID{}, false, err
	}
	if alreadyBound {
		return h.resumeOrReturnSubmission(ctx, kind, capability, input, sources, key, fingerprint, opID, completed, completion)
	}
	id, err := h.operations.Submit(ctx, operation.Request{Task: capability.Task, Recipe: capability.Recipe, OperationID: opID},
		h.workflowExecutor(kind, capability, normalized, sources, key, fingerprint))
	return id, err == nil, err
}

// resumeOrReturnSubmission answers a retry of an already-bound numbered
// submission: if the operation is live in this server or already completed
// before a restart it returns boundID without re-executing (restoring completed
// status so Wait/Status succeed across restarts); otherwise (a crash after
// binding and before completion) it recovers boundID under the same ID.
func (h *Handler) resumeOrReturnSubmission(
	ctx context.Context,
	kind WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	sources []artifact.ID,
	key string,
	fingerprint [sha256.Size]byte,
	boundID artifact.ID,
	completed bool,
	completion operation.Completion,
) (artifact.ID, bool, error) {
	if _, live := h.operations.Status(boundID); live {
		return boundID, false, nil
	}
	if completed {
		// A completion is restored only while the store holds what it names, as it ran (executeObservedOperation).
		if _, err := operation.ExecuteHeld(ctx, h.repository, func(context.Context) (operation.Completion, error) { return completion, nil }); err != nil {
			return artifact.ID{}, false, err
		}
		if err := h.operations.RestoreCompleted(boundID, operation.Request{Task: capability.Task, Recipe: capability.Recipe}, completion); err != nil {
			return artifact.ID{}, false, err
		}
		return boundID, false, nil
	}
	normalized, sources, err := h.prepareWorkflowInput(ctx, kind, capability, input, sources)
	if err != nil {
		return artifact.ID{}, false, err
	}
	id, err := h.operations.Recover(ctx, boundID, operation.Request{Task: capability.Task, Recipe: capability.Recipe},
		h.workflowExecutor(kind, capability, normalized, sources, key, fingerprint))
	return id, err == nil, err
}

// workflowCommand is one way to reproduce a submission outside the page:
// "cli" runs the recipe from a command, "http" posts the submission again.
type workflowCommand struct {
	Kind string `json:"kind"`
	Text string `json:"text"`
}

// workflowCommands answers the commands that reproduce an admitted
// submission without running it: a generation recipe also runs from
// cmd/recipe on the same executor catalog and store, and every submission
// runs again by posting it to this server. Where the workspace that listed the
// capability can size the run's file, the answer has its bytes, or its writer's
// refusal of the type or the models' headers; the output name is not checked.
func (h *Handler) workflowCommands(response http.ResponseWriter, request *http.Request, kind WorkflowKind) {
	body, capability, admitted := h.admitWorkflow(response, request, kind)
	if !admitted {
		return
	}
	submission, err := json.Marshal(body)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	commands := []workflowCommand{}
	if kind == workflowGeneration && capability.Location != "" {
		commands = append(commands, workflowCommand{Kind: "cli", Text: "go run ./cmd/recipe run -task " + shellQuote(string(body.Task)) +
			" -input " + shellQuote(string(body.Input)) + " " + shellQuote(capability.Location)})
	}
	scheme, authorization := "http", ""
	if request.TLS != nil {
		scheme = "https"
	}
	if h.config.APIKey != "" {
		authorization = ` -H "Authorization: Bearer $OVERGO_API_KEY"`
	}
	commands = append(commands, workflowCommand{Kind: "http", Text: "curl -X POST " + shellQuote(scheme+"://"+request.Host+"/"+string(kind)+"/run") +
		" -H 'Content-Type: application/json'" + authorization + " -d " + shellQuote(string(submission))})
	answer := map[string]any{"commands": commands}
	if sized, ok := cmp.Or(capability.workspace, h.config.Workflows).(workflowSizeAPI); ok {
		size, err := sized.workflowBytes(request.Context(), capability, body.Input)
		if err != nil {
			writeInvalidRequest(response, err)
			return
		}
		if size != 0 {
			answer["bytes"] = size
		}
	}
	writeJSON(response, http.StatusOK, answer)
}

// shellQuote quotes a word for a POSIX shell.
func shellQuote(word string) string {
	return "'" + strings.ReplaceAll(word, "'", `'\''`) + "'"
}

type workflowPreviewRequest struct {
	Task     recipe.Task     `json:"task"`
	Recipe   artifact.ID     `json:"recipe"`
	Input    json.RawMessage `json:"input"`
	Position int             `json:"position"`
	Limit    int             `json:"limit"`
}

// workflowPreview answers one page of a run's input as the workflow reads it;
// the input need hold only what the preview reads.
func (h *Handler) workflowPreview(response http.ResponseWriter, request *http.Request, kind WorkflowKind) {
	var body workflowPreviewRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	if body.Position < 0 || body.Limit <= 0 || body.Limit > h.config.MaxStoredResponses {
		writeInvalidRequestMessage(response, "invalid workflow preview page")
		return
	}
	preview, err := previewWorkflowIn(request.Context(), h.config.Workflows, kind, body.Task, body.Recipe, body.Input, body.Position, body.Limit)
	if errors.Is(err, errWorkflowPreviewUnavailable) {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, err.Error())
		return
	}
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	writeJSON(response, http.StatusOK, preview)
}

// prepareWorkflowInput validates controls, sources and device admission before a
// workflow operation is claimed or submitted. A run's sources are the caller's,
// then every file its artifact controls name in declared order, each once and
// each stored with its content.
func (h *Handler) prepareWorkflowInput(
	ctx context.Context,
	kind WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	sources []artifact.ID,
) (json.RawMessage, []artifact.ID, error) {
	if h.repository == nil {
		return nil, nil, errors.New("workflow workspace: durable repository required")
	}
	input, err := withDefaults(capability.Controls, input)
	if err != nil {
		return nil, nil, err
	}
	named, err := validateWorkflowInput(capability.Controls, input)
	if err != nil {
		return nil, nil, err
	}
	sources = slices.Clone(sources)
	for _, id := range named {
		if !slices.Contains(sources, id) {
			sources = append(sources, id)
		}
	}
	if err := validateWorkflowSources(ctx, h.repository, sources); err != nil {
		return nil, nil, err
	}
	if input, err = wholeRequest(capability.Controls, input); err != nil {
		return nil, nil, err
	}
	if deviceTrainingRun(kind, capability) {
		// A run that fits only with the served model parked is placed as it starts (runDeviceRun).
		if _, err := h.admitDeviceRun(ctx, capability.Recipe); err != nil {
			return nil, nil, err
		}
	}
	return input, sources, nil
}

// workflowExecutor builds the observed workflow executor, optionally marking
// the durable numbered submission complete once execution succeeds.
func (h *Handler) workflowExecutor(
	kind WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	sources []artifact.ID,
	key string,
	fingerprint [sha256.Size]byte,
) operation.Executor {
	return func(ctx context.Context, reporter operation.Reporter) (operation.Completion, error) {
		completion, err := h.executeObservedOperation(ctx, reporter, capability.Task, capability.Recipe, capability.model,
			func(ctx context.Context, reporter operation.Reporter) (operation.Completion, error) {
				return h.runDeviceRun(ctx, kind, capability, func(ctx context.Context) (operation.Completion, error) {
					return h.config.Workflows.ExecuteWorkflow(withWorkflowSources(ctx, sources), kind, capability, input, reporter)
				})
			})
		if key != "" && err == nil && completion.Run.Kind() == artifact.KindRun {
			if markErr := markDurableSubmissionDone(context.WithoutCancel(ctx), h.repository, key, fingerprint, capability.Task, capability.Recipe, completion); markErr != nil {
				return completion, markErr
			}
		}
		return completion, err
	}
}

// submitWorkflow runs the capability as its listing resolved it.
func (h *Handler) submitWorkflow(
	ctx context.Context,
	kind WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	sources []artifact.ID,
) (artifact.ID, error) {
	normalized, sources, err := h.prepareWorkflowInput(ctx, kind, capability, input, sources)
	if err != nil {
		return artifact.ID{}, err
	}
	return h.operations.Submit(ctx, operation.Request{Task: capability.Task, Recipe: capability.Recipe},
		h.workflowExecutor(kind, capability, normalized, sources, "", [sha256.Size]byte{}))
}

func validateWorkflowCapabilities(capabilities []WorkflowCapability) error {
	// A task is served by every model activated for it, so the recipe is
	// the identity; a task listed twice under one recipe is the fault.
	// One listed with a refusal and no stages is shown and never run, and only such a one may have no task: a model
	// the workspace cannot say what it would run (unlistable).
	seen := make(map[artifact.ID]bool, len(capabilities))
	for _, capability := range capabilities {
		shown := capability.Refusal != "" && len(capability.Stages) == 0
		tasked := capability.Task.Valid() || shown && capability.Task == ""
		if !tasked || !shown && (capability.Recipe.Kind() != artifact.KindRecipe || len(capability.Stages) == 0) {
			return errors.New("workflow workspace: invalid runtime capability")
		}
		if shown {
			continue
		}
		if seen[capability.Recipe] {
			return fmt.Errorf("workflow workspace: duplicate capability %s for %q", capability.Recipe, capability.Task)
		}
		seen[capability.Recipe] = true
		if err := validateWorkflowControls(capability.Controls); err != nil {
			return err
		}
	}
	return nil
}

// validateWorkflowControls refuses a set of controls a page could not offer: one unnamed or named twice, of an unknown
// type or media, with a default, format or bounds its type does not take, an audio input that is no audio slot, or an
// object or list whose own controls are such, or that holds none.
func validateWorkflowControls(controls []workflowControl) error {
	fields := make(map[string]bool, len(controls))
	for _, control := range controls {
		if control.Name == "" || fields[control.Name] {
			return fmt.Errorf("workflow workspace: invalid control %q", control.Name)
		}
		if err := validateWorkflowControl(control); err != nil {
			return err
		}
		fields[control.Name] = true
	}
	return nil
}

func validateWorkflowControl(control workflowControl) error {
	if control.Default != nil {
		raw, err := json.Marshal(control.Default)
		if err == nil && string(raw) != "null" {
			_, err = validateWorkflowValue(control.Type, raw)
		}
		if err != nil {
			return fmt.Errorf("workflow workspace: invalid default for %q: %w", control.Name, err)
		}
	}
	value, _ := control.Default.(string)
	if !control.Type.valid() || !slotMedia[control.Media] ||
		control.Format != "" && control.Type != workflowControlDataset ||
		value != "" && len(control.Choices) > 0 && !slices.Contains(control.Choices, value) ||
		control.Bounds != nil && (control.Bounds.Step < 0 || control.Bounds.Rate < 0) ||
		(control.Type == workflowControlObject) != (len(control.Fields) > 0) || (control.Type == workflowControlList) != (control.Item != nil) {
		return fmt.Errorf("workflow workspace: invalid control %q", control.Name)
	}
	if control.Audio != nil && (control.Type != workflowControlArtifact || control.Media != "audio" || control.Audio.Format.Validate() != nil || control.Audio.MaximumEncodedBytes == 0 || control.Audio.MaximumSamples == 0) {
		return fmt.Errorf("workflow workspace: invalid audio input %q", control.Name)
	}
	for choice, name := range control.Names {
		if !slices.Contains(control.Choices, choice) || strings.TrimSpace(name) == "" {
			return fmt.Errorf("workflow workspace: control %q names its choice %q %q", control.Name, choice, name)
		}
	}
	for choice, settings := range control.Settings {
		var fields map[string]json.RawMessage
		if !slices.Contains(control.Choices, choice) || strictjson.DecodeBytes(settings, &fields) != nil || fields == nil {
			return fmt.Errorf("workflow workspace: control %q's choice %q fills no request's fields", control.Name, choice)
		}
	}
	if control.Item != nil {
		if err := validateWorkflowControl(*control.Item); err != nil {
			return fmt.Errorf("workflow workspace: control %q's item: %w", control.Name, err)
		}
	}
	if err := validateWorkflowControls(control.Fields); err != nil {
		return fmt.Errorf("workflow workspace: control %q: %w", control.Name, err)
	}
	return nil
}

func (kind workflowControlType) valid() bool {
	return kind == workflowControlText || kind == workflowControlInteger ||
		kind == workflowControlNumber || kind == workflowControlBoolean ||
		kind == workflowControlDataset || kind == workflowControlCheckpoint ||
		kind == workflowControlOutput || kind == workflowControlArtifact ||
		kind == workflowControlObject || kind == workflowControlList
}

func selectWorkflowCapability(capabilities []WorkflowCapability, task recipe.Task, recipeID artifact.ID) (WorkflowCapability, error) {
	if err := validateWorkflowCapabilities(capabilities); err != nil {
		return WorkflowCapability{}, err
	}
	for _, capability := range capabilities {
		if capability.Task == task && capability.Recipe == recipeID {
			return capability, nil
		}
	}
	return WorkflowCapability{}, errWorkflowNotAdmitted
}

// validateWorkflowInput validates a request's input against its controls and answers the files its artifact controls
// name, nested ones included, in declared order: run ids are content-addressed, so the order never follows the map's.
func validateWorkflowInput(controls []workflowControl, raw json.RawMessage) ([]artifact.ID, error) {
	fields := make(map[string]json.RawMessage, len(controls))
	if err := strictjson.Decode(bytes.NewReader(raw), &fields); err != nil {
		return nil, fmt.Errorf("workflow workspace: invalid input: %w", err)
	}
	for name := range fields {
		if !slices.ContainsFunc(controls, func(control workflowControl) bool { return control.Name == name }) {
			return nil, fmt.Errorf("workflow workspace: input %q is undeclared", name)
		}
	}
	var named []artifact.ID
	for _, control := range controls {
		rawValue, ok := fields[control.Name]
		if !ok && control.Required {
			return nil, fmt.Errorf("workflow workspace: input %q is required", control.Name)
		}
		if !ok {
			continue
		}
		ids, err := validateWorkflowPart(control, rawValue)
		if err != nil {
			return nil, fmt.Errorf("workflow workspace: input %q: %w", control.Name, err)
		}
		named = append(named, ids...)
	}
	return named, nil
}

// validateWorkflowPart validates a control's value: an object's as a request's input is, field by field, a list's item
// by item, and a scalar's by its type; null sets an object or a list to nothing. It answers the files the value names.
func validateWorkflowPart(control workflowControl, raw json.RawMessage) ([]artifact.ID, error) {
	if control.Type != workflowControlObject && control.Type != workflowControlList {
		id, err := validateWorkflowValue(control.Type, raw)
		if err != nil || control.Type != workflowControlArtifact {
			return nil, err
		}
		return []artifact.ID{id}, nil
	}
	if string(bytes.TrimSpace(raw)) == "null" {
		return nil, nil
	}
	if control.Type == workflowControlObject {
		return validateWorkflowInput(control.Fields, raw)
	}
	var items []json.RawMessage
	if err := strictjson.Decode(bytes.NewReader(raw), &items); err != nil {
		return nil, err
	}
	var named []artifact.ID
	for index, item := range items {
		ids, err := validateWorkflowPart(*control.Item, item)
		if err != nil {
			return nil, fmt.Errorf("item %d: %w", index+1, err)
		}
		named = append(named, ids...)
	}
	return named, nil
}

// withDefaults gives a request that leaves a field out, or states it as null,
// the value the field's control declares for it, so the request recorded names
// what ran: a clip asked for in no format is written as an MP4 and its request
// says so. A request recorded before a default was declared keeps what naming
// nothing meant then, since a recorded request is never taken in again. A
// request that states every defaulted field is passed on as it came.
func withDefaults(controls []workflowControl, input json.RawMessage) (json.RawMessage, error) {
	var fields map[string]json.RawMessage
	filled, preset := false, false
	for _, control := range controls {
		value := control.Default
		if control.hint {
			// Unconditional sampling defaults belong in the recorded request.
			// Hints on optional modules (camera, adapter, etc.) would enable them.
			switch cmp.Or(control.Role, control.Name) {
			case "steps", "seed", "guidance", "negative prompt", "shift", "timestep_shift", "batch", "num_train_timesteps", "sampler", "schedule", "preset":
				if control.Bounds != nil {
					value = control.Bounds.Default
				} else if _, ok := value.(string); !ok {
					continue
				}
			default:
				continue
			}
		}
		if value == nil {
			continue
		}
		if fields == nil {
			if err := strictjson.Decode(bytes.NewReader(input), &fields); err != nil {
				return nil, fmt.Errorf("workflow workspace: invalid input: %w", err)
			}
			if fields == nil {
				fields = map[string]json.RawMessage{}
			}
			// A named preset can supply sampling settings itself. A choice
			// with no settings leaves them to the recipe's defaults.
			preset = !unasked(fields["preset"]) && slices.ContainsFunc(controls, func(c workflowControl) bool {
				return c.Name == "preset" && len(c.Settings) != 0
			})
		}
		if stated, held := fields[control.Name]; held && string(bytes.TrimSpace(stated)) != "null" {
			continue
		}
		// A schedule alone can imply its own sampler.
		if control.hint && (preset || control.Name == "sampler" && !unasked(fields["schedule"])) {
			continue
		}
		// A control that applies with another field is given nothing where the request does not ask for that field:
		// a clip asked for at its own size is not given an upscale's level, which it would be refused.
		if control.With != "" && unasked(fields[control.With]) {
			continue
		}
		raw, err := json.Marshal(value)
		if err != nil {
			return nil, err
		}
		fields[control.Name], filled = raw, true
	}
	if !filled {
		return input, nil
	}
	return json.Marshal(fields)
}

// wholeRequest is the request a capability's executor takes where one control is the whole of it (a forecast's
// series): the control's value, taken out of the object a page sends its controls in. A request that is no object
// is passed on as it came, the form a caller that knows the model's own request sends, and an object that holds
// anything beside the control is refused.
func wholeRequest(controls []workflowControl, input json.RawMessage) (json.RawMessage, error) {
	index := slices.IndexFunc(controls, func(control workflowControl) bool { return control.Whole })
	trimmed := bytes.TrimSpace(input)
	if index < 0 || !bytes.HasPrefix(trimmed, []byte("{")) && !bytes.Equal(trimmed, []byte("null")) {
		return input, nil
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &fields); err != nil {
		return nil, fmt.Errorf("workflow workspace: the request's controls: %w", err)
	}
	value, held := fields[controls[index].Name]
	if !held || len(fields) != 1 {
		return nil, fmt.Errorf("workflow workspace: the request is its %s and nothing else", controls[index].Name)
	}
	return value, nil
}

// unasked reports a field a request leaves out or states as nothing: absent, null, zero, false or empty.
func unasked(raw json.RawMessage) bool {
	switch string(bytes.TrimSpace(raw)) {
	case "", "null", "0", "false", `""`:
		return true
	}
	return false
}

// validateWorkflowValue validates a scalar control's value and answers the file an artifact control's value names.
func validateWorkflowValue(controlType workflowControlType, raw json.RawMessage) (artifact.ID, error) {
	var target any
	switch controlType {
	case workflowControlText, workflowControlOutput:
		target = new(string)
	case workflowControlArtifact:
		// The page fills an artifact control from a media card's stored id;
		// a value that is no artifact id is refused before any run.
		var value string
		if err := strictjson.Decode(bytes.NewReader(raw), &value); err != nil {
			return artifact.ID{}, err
		}
		return artifact.ParseID(value)
	case workflowControlDataset, workflowControlCheckpoint:
		var value string
		if err := strictjson.Decode(bytes.NewReader(raw), &value); err != nil {
			return artifact.ID{}, err
		}
		id, err := artifact.ParseID(value)
		artifactKind := artifact.KindDataset
		if controlType == workflowControlCheckpoint {
			artifactKind = artifact.KindCheckpoint
		}
		if err != nil || id.Kind() != artifactKind {
			return artifact.ID{}, errors.Join(err, fmt.Errorf("%s artifact required", artifactKind))
		}
		return artifact.ID{}, nil
	case workflowControlInteger:
		target = new(int64)
	case workflowControlNumber:
		target = new(float64)
	case workflowControlBoolean:
		target = new(bool)
	default:
		return artifact.ID{}, errors.New("invalid control type")
	}
	if err := strictjson.Decode(bytes.NewReader(raw), target); err != nil {
		return artifact.ID{}, err
	}
	if number, ok := target.(*float64); ok && !checked.Finite64(*number) {
		return artifact.ID{}, errors.New("number must be finite")
	}
	return artifact.ID{}, nil
}

// speechOutputStream delivers provisional chunks through the selected operation.
// One synchronous write bounds producer progress and preserves chunk order.
// Only a stored final output establishes completion or replay eligibility.
// Accept text/event-stream selects created, audio and terminal operation events.
// Audio carries a zero-based sequence and base64 little-endian FP32 pcm_f32le.
func (h *Handler) speechOutputStream(response http.ResponseWriter, request *http.Request, capability WorkflowCapability, body workflowRequest) {
	if _, ok := response.(http.Flusher); !ok {
		writeError(response, http.StatusInternalServerError, "server_error", "streaming is unavailable")
		return
	}
	ctx, cancel := context.WithCancel(request.Context())
	defer cancel()
	ready := make(chan struct{})
	var stream *sseEmitter
	sequence := 0
	ctx = media.WithAudioOutput(ctx, func(execution context.Context, audio media.DecodedAudio) error {
		select {
		case <-ready:
		case <-execution.Done():
			return context.Cause(execution)
		}
		defer interruptResponseWrite(execution, response)()
		stream.named("audio", struct {
			Sequence   int    `json:"sequence"`
			SampleRate uint64 `json:"sample_rate"`
			Channels   uint32 `json:"channels"`
			PCM        []byte `json:"pcm_f32le"`
		}{sequence, audio.Format.SampleRate, audio.Format.Channels, binaryschema.LittleEndian.Float32s(audio.Samples)})
		sequence++
		return stream.stopped()
	})
	id, owner, err := h.startWorkflow(ctx, ctx, workflowGeneration, capability, body)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	defer func() {
		cancel()
		if owner {
			_, _ = h.operations.Wait(context.WithoutCancel(ctx), id)
		}
	}()
	response.Header().Set("X-Overgo-Operation", id.String())
	flusher, _ := beginSSE(response)
	stream = newSSEEmitter(ctx, response, flusher)
	defer interruptResponseWrite(ctx, response)()
	stream.named("created", workflowResponse{Operation: id})
	close(ready)
	status, err := h.operations.Wait(ctx, id)
	if err != nil {
		// A wait its client's departure ended writes nothing; any other end of it is the stream's error.
		emitNamedGenerationError(stream.named, "error", err)
		return
	}
	if status.State == operation.StateCompleted {
		valid := false
		if len(status.Outputs) == 1 {
			descriptor, found, err := h.repository.Artifact(ctx, status.Outputs[0])
			valid = err == nil && found && strings.HasPrefix(descriptor.MediaType, "audio/")
		}
		if !valid {
			status.State, status.Failure = operation.StateFailed, "speech output requires one stored audio artifact"
		}
	}
	stream.named(string(status.State), status)
}
