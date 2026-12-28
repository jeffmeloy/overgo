package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

// agentDefinitionInput is the typed editing boundary shared by API and GUI.
type agentDefinitionInput struct {
	Name              string        `json:"name"`
	Prompt            artifact.ID   `json:"prompt"`
	ModelRecipe       artifact.ID   `json:"model_recipe"`
	ToolManuals       []artifact.ID `json:"tool_manuals,omitempty"`
	CapabilityBundles []artifact.ID `json:"capability_bundles,omitempty"`
	Datasets          []artifact.ID `json:"datasets,omitempty"`
	Policies          []artifact.ID `json:"policies"`
}

// agentInventoryEntry projects current immutable lifecycle authority.
type agentInventoryEntry struct {
	Name        string               `json:"name"`
	Definition  artifact.ID          `json:"definition"`
	Activation  artifact.ID          `json:"activation"`
	State       runrecord.AgentState `json:"state"`
	Prompt      artifact.ID          `json:"prompt"`
	ModelRecipe artifact.ID          `json:"model_recipe"`
	Tools       []artifact.ID        `json:"tools,omitempty"`
	Bundles     []artifact.ID        `json:"capability_bundles,omitempty"`
	Datasets    []artifact.ID        `json:"datasets,omitempty"`
	Policies    []artifact.ID        `json:"policies"`
	Refusal     string               `json:"refusal,omitzero"`
}

// agentObservable is a structured tool event; model hidden reasoning is never projected.
type agentObservable struct {
	Interaction artifact.ID                 `json:"interaction"`
	Transcript  artifact.ID                 `json:"transcript"`
	Step        int                         `json:"step"`
	Calls       []agentToolCallObservable   `json:"calls,omitempty"`
	Results     []agentToolResultObservable `json:"results,omitempty"`
}

// agentToolCallObservable identifies admitted tool authority without copying arguments.
type agentToolCallObservable struct {
	Name   string      `json:"name"`
	Manual artifact.ID `json:"manual"`
}

// agentToolResultObservable projects one durable tool result without model reasoning.
type agentToolResultObservable struct {
	ToolCallID string `json:"tool_call_id"`
	Error      bool   `json:"error,omitzero"`
}

type agentDefinitionRequest struct {
	Definition artifact.ID `json:"definition"`
}

type agentStateRequest struct {
	Name  string               `json:"name"`
	State runrecord.AgentState `json:"state"`
}

type agentChatRequest struct {
	Agent    string                 `json:"agent"`
	Messages []modelapi.ChatMessage `json:"messages"`
	// Session: the agent session a turn belongs to; its answered turns are kept.
	Session string `json:"session,omitzero"`
}

// The agent routes: each serves one path of the route table under the agent runtime (agentRoute).

func (h *Handler) agentList(response http.ResponseWriter, request *http.Request) {
	inventory, err := h.agentInventory(request.Context())
	writeAgentResult(response, http.StatusOK, inventory, err)
}

func (h *Handler) agentDefine(response http.ResponseWriter, request *http.Request) {
	var body agentDefinitionInput
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	definition, err := h.publishAgentDefinition(request.Context(), body)
	writeAgentResult(response, http.StatusCreated, struct {
		ID         artifact.ID            `json:"id"`
		Definition recipe.AgentDefinition `json:"definition"`
	}{definition.ID, definition}, err)
}

func (h *Handler) agentActivate(response http.ResponseWriter, request *http.Request) {
	var body agentDefinitionRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	active, err := h.activateAgent(request.Context(), body.Definition)
	writeAgentResult(response, http.StatusOK, active, err)
}

func (h *Handler) agentTransition(response http.ResponseWriter, request *http.Request) {
	var body agentStateRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	active, err := h.transitionAgent(request.Context(), body.Name, body.State)
	writeAgentResult(response, http.StatusOK, active, err)
}

func (h *Handler) agentObservables(response http.ResponseWriter, request *http.Request) {
	value, err := h.agentEvidence(request.Context(), request.URL.Query().Get("session"))
	writeAgentResult(response, http.StatusOK, value, err)
}

func (h *Handler) agentChat(response http.ResponseWriter, request *http.Request) {
	var body agentChatRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	if !h.requireChatFormatter(response) {
		return
	}
	ctx := request.Context()
	active, err := (runrecord.AgentAuthority{Repository: h.repository}).RequireActive(ctx, body.Agent)
	description, described := h.interactionDescription()
	serving := h.agentCoordinator.ServingIdentity()
	if err != nil || !described || active.Definition.ModelRecipe != serving.Recipe || description.Identity.Recipe != serving.Recipe || description.Identity.Model != serving.Model {
		writeAgentResult(response, http.StatusOK, nil, errors.Join(errors.New("server: active agent chat authority differs"), err))
		return
	}
	var session *agentloop.Session
	if body.Session != "" {
		id := agentSessionID(body.Agent, body.Session)
		session, err = h.agentSessions.get(ctx, h.agentCoordinator, id)
		if err != nil {
			writeAgentResult(response, http.StatusOK, nil, err)
			return
		}
		ctx = agenttool.WithOutputObserver(ctx, h.agentOutput(id))
		ctx = agenttool.WithAgentDatasets(ctx, active.Definition.Datasets)
	}
	var answered chatResponse
	var usage completionUsage
	var failed *bufferedResponse
	generate := func(ctx context.Context, messages []modelapi.ChatMessage, tools []modelapi.ChatTool) (modelapi.ChatMessage, error) {
		buffered := &bufferedResponse{header: http.Header{}}
		maxTokens := h.config.MaxTokens
		h.generateChat(buffered, request.WithContext(ctx), chatCompletionRequest{Messages: messages, Tools: tools, MaxTokens: &maxTokens}, false)
		if writtenStatus(buffered.status) != http.StatusOK {
			failed = buffered
			return modelapi.ChatMessage{}, errors.New("server: agent generation failed")
		}
		answered = chatResponse{}
		if err := json.Unmarshal(buffered.body.Bytes(), &answered); err != nil || len(answered.Choices) != 1 {
			return modelapi.ChatMessage{}, errors.Join(errors.New("server: missing agent answer"), err)
		}
		usage.PromptTokens += answered.Usage.PromptTokens
		usage.CompletionTokens += answered.Usage.CompletionTokens
		usage.TotalTokens += answered.Usage.TotalTokens
		usage.PromptTokenDetails.CachedTokens += answered.Usage.PromptTokenDetails.CachedTokens
		return answered.Choices[0].Message, nil
	}
	answer, err := h.agentCoordinator.Turn(ctx, session, body.Agent, body.Messages, h.host.properties().ChatTools, generate)
	if failed != nil {
		failed.relay(response)
		return
	}
	if err == nil && session != nil && len(answer.ToolCalls) == 0 {
		err = h.recordAgentTurn(ctx, session.ID, body.Messages[len(body.Messages)-1], answer)
	}
	if err != nil {
		writeAgentResult(response, http.StatusOK, nil, err)
		return
	}
	answered.Choices[0].Message = answer
	answered.Usage = usage
	writeJSON(response, http.StatusOK, answered)
}

// aliasNamesUnder lists the names bound under an alias root, reading the
// aliases under it alone: paging the catalog to reach them took tens of
// seconds per call on a real store, and decoding each bound document read
// what a name list never shows. With kinds, a name counts only when its
// target's descriptor is one of them (a stray alias under the root stays out).
func aliasNamesUnder(ctx context.Context, store *overgodb.Store, root string, kinds ...artifact.DocumentContract) ([]string, error) {
	var names []string
	err := store.VisitAliases(ctx, root, func(alias overgodb.AliasView) error {
		if len(kinds) != 0 {
			descriptor, found, err := store.Artifact(ctx, alias.Target)
			if err != nil || !found || !slices.ContainsFunc(kinds, func(kind artifact.DocumentContract) bool {
				return alias.Target.Kind() == kind.Kind && descriptor.MediaType == kind.MediaType && descriptor.Schema == kind.Schema
			}) {
				return err
			}
		}
		names = append(names, strings.TrimPrefix(alias.Name, root))
		return nil
	})
	return names, err
}

// activeAgentNames lists the agents the active root binds to their activation.
func (h *Handler) activeAgentNames(ctx context.Context) ([]string, error) {
	return aliasNamesUnder(ctx, h.repository, runrecord.AgentActiveAliasRoot,
		artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: runrecord.AgentActivationMediaType, Schema: runrecord.AgentActivationSchema})
}

// responseInteractionNames lists the stored responses the response root binds to their interaction.
func responseInteractionNames(ctx context.Context, store *overgodb.Store) ([]string, error) {
	return aliasNamesUnder(ctx, store, runrecord.InteractionResponseAliasRoot,
		artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: runrecord.InteractionMediaType, Schema: runrecord.InteractionSchema})
}

func (h *Handler) agentInventory(ctx context.Context) ([]agentInventoryEntry, error) {
	names, err := h.activeAgentNames(ctx)
	if err != nil {
		return nil, err
	}
	authority := runrecord.AgentAuthority{Repository: h.repository}
	entries := make([]agentInventoryEntry, 0)
	for _, name := range names {
		active, resolved, resolveErr := authority.Resolve(ctx, name)
		if resolveErr != nil || !resolved {
			return nil, errors.Join(errors.New("server: agent active alias differs"), resolveErr)
		}
		definition := active.Definition
		entry := agentInventoryEntry{
			Name: name, Definition: definition.ID, Activation: active.Activation.ID, State: active.Activation.State,
			Prompt: definition.Prompt, ModelRecipe: definition.ModelRecipe, Tools: slices.Clone(definition.ToolManuals),
			Bundles: slices.Clone(definition.CapabilityBundles), Datasets: slices.Clone(definition.Datasets),
			Policies: slices.Clone(definition.Policies),
		}
		if active.Activation.State != runrecord.AgentActive {
			entry.Refusal = "agent is paused"
		}
		entries = append(entries, entry)
	}
	slices.SortFunc(entries, func(left, right agentInventoryEntry) int { return strings.Compare(left.Name, right.Name) })
	return entries, nil
}

// agentSimpleCreateRequest is everything a person supplies to create
// an agent: a name, plain instructions, and tool NAMES. Every artifact
// identity -- the committed prompt, the served model recipe, the exact
// tool manuals, the default policy -- is derived server-side; nobody
// types a hash into a form.
type agentSimpleCreateRequest struct {
	Name         string   `json:"name"`
	Instructions string   `json:"instructions"`
	Tools        []string `json:"tools,omitempty"`
}

// agentSimpleCreate publishes and activates an agent from the simple
// request: the instructions commit as the prompt artifact, the model
// recipe is the one this server is serving (the only recipe a step
// would admit anyway), tool names resolve to their exact registered
// manuals, and the default agent policy profile grounds the required
// policy set.
func (h *Handler) agentSimpleCreate(response http.ResponseWriter, request *http.Request) {
	var body agentSimpleCreateRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	if strings.TrimSpace(body.Name) == "" || strings.TrimSpace(body.Instructions) == "" {
		writeError(response, http.StatusBadRequest, "invalid_request", "a name and instructions are required")
		return
	}
	description, described := h.interactionDescription()
	if !described {
		writeError(response, http.StatusServiceUnavailable, "agent_unavailable", "the served runtime has no interaction identity")
		return
	}
	ctx := request.Context()
	promptBytes := []byte(body.Instructions)
	promptID, err := artifact.IdentifyBytes(artifact.KindFile, promptBytes)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	policyID, err := artifact.IdentifyBytes(artifact.KindProfile, []byte("overgo/agent/default-policy"))
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	manuals := make([]artifact.ID, 0, len(body.Tools))
	var datasets []artifact.ID
	for _, name := range body.Tools {
		manual, err := agenttool.ResolveRegisteredManual(ctx, h.repository, name)
		if err != nil {
			writeError(response, http.StatusUnprocessableEntity, "agent_create_refused", err.Error())
			return
		}
		manuals = append(manuals, manual.ID)
		if manual.Research != nil {
			datasets = append(datasets, manual.Research.Corpus)
		}
	}
	if _, err := artifact.Publish(ctx, h.repository, artifact.Batch{
		Key: "agent/simple-create/" + promptID.String(),
		Contents: []artifact.Content{{
			Descriptor: artifact.Descriptor{
				ID: promptID, MediaType: "text/plain; charset=utf-8",
				Schema: "overgo/agent-prompt/v1", Size: uint64(len(promptBytes)),
			},
			Data: promptBytes,
		}},
		Artifacts: []artifact.Descriptor{{ID: policyID}},
	}); err != nil {
		writeGenerationError(response, err)
		return
	}
	definition, err := h.publishAgentDefinition(ctx, agentDefinitionInput{
		Name: body.Name, Prompt: promptID, ModelRecipe: description.Identity.Recipe,
		ToolManuals: manuals, Datasets: datasets, Policies: []artifact.ID{policyID},
	})
	if err != nil {
		writeError(response, http.StatusUnprocessableEntity, "agent_create_refused", err.Error())
		return
	}
	active, err := h.activateAgent(ctx, definition.ID)
	writeAgentResult(response, http.StatusOK, active, err)
}

func (h *Handler) publishAgentDefinition(ctx context.Context, input agentDefinitionInput) (recipe.AgentDefinition, error) {
	definition, err := recipe.NewAgentDefinition(recipe.AgentDefinition{
		Name: input.Name, Prompt: input.Prompt, ModelRecipe: input.ModelRecipe,
		ToolManuals: input.ToolManuals, CapabilityBundles: input.CapabilityBundles,
		Datasets: input.Datasets, Policies: input.Policies,
	})
	if err != nil {
		return recipe.AgentDefinition{}, err
	}
	err = (runrecord.AgentAuthority{Repository: h.repository}).PublishDefinition(
		ctx, "agent/workspace/definition/"+definition.ID.String(), definition,
	)
	return definition, err
}

func (h *Handler) activateAgent(ctx context.Context, id artifact.ID) (runrecord.ActiveAgent, error) {
	definition, err := recipe.RequireAgentDefinition(ctx, h.repository, id)
	if err != nil {
		return runrecord.ActiveAgent{}, err
	}
	current, found, err := (runrecord.AgentAuthority{Repository: h.repository}).Resolve(ctx, definition.Name)
	if err != nil {
		return runrecord.ActiveAgent{}, err
	}
	prior := artifact.ID{}
	if found {
		prior = current.Activation.ID
	}
	decision, err := h.publishAgentDecision(ctx, definition.Name, definition.ID, runrecord.AgentActive, prior)
	if err != nil {
		return runrecord.ActiveAgent{}, err
	}
	return (runrecord.AgentAuthority{Repository: h.repository}).Activate(
		ctx, "agent/workspace/activate/"+definition.ID.String(), definition, decision,
	)
}

func (h *Handler) transitionAgent(ctx context.Context, name string, state runrecord.AgentState) (runrecord.ActiveAgent, error) {
	authority := runrecord.AgentAuthority{Repository: h.repository}
	current, found, err := authority.Resolve(ctx, name)
	if err != nil || !found {
		return runrecord.ActiveAgent{}, errors.Join(errors.New("server: agent authority is absent"), err)
	}
	decision, err := h.publishAgentDecision(ctx, name, current.Definition.ID, state, current.Activation.ID)
	if err != nil {
		return runrecord.ActiveAgent{}, err
	}
	switch state {
	case runrecord.AgentPaused:
		return authority.Pause(ctx, "agent/workspace/pause/"+decision.String(), name, decision)
	case runrecord.AgentActive:
		return authority.Resume(ctx, "agent/workspace/resume/"+decision.String(), name, decision)
	default:
		return runrecord.ActiveAgent{}, errors.New("server: invalid agent state")
	}
}

func (h *Handler) publishAgentDecision(
	ctx context.Context,
	name string,
	definition artifact.ID,
	state runrecord.AgentState,
	prior artifact.ID,
) (artifact.ID, error) {
	content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.agent-workspace-decision/v1"}, struct {
		Name       string               `json:"name"`
		Definition artifact.ID          `json:"definition"`
		State      runrecord.AgentState `json:"state"`
		Prior      artifact.ID          `json:"prior,omitzero"`
	}{Name: name, Definition: definition, State: state, Prior: prior})
	if err != nil {
		return artifact.ID{}, err
	}
	batch, err := artifact.NewDocumentBatch(
		"agent/workspace/decision/"+content.Descriptor.ID.String(), []artifact.Content{content},
		artifact.DependencyLineage(content.Descriptor.ID, definition), nil,
	)
	if err == nil {
		_, err = artifact.Publish(ctx, h.repository, batch)
	}
	if err != nil {
		return artifact.ID{}, err
	}
	return content.Descriptor.ID, nil
}

func (h *Handler) agentEvidence(ctx context.Context, session string) ([]agentObservable, error) {
	if session == "" {
		return nil, errors.New("server: agent session is required")
	}
	result := make([]agentObservable, 0)
	for index := range h.config.MaxStoredResponses {
		step := index
		step++
		interaction, found, err := runrecord.ResolveInteraction(ctx, h.repository, fmt.Sprintf("%s-step-%d", session, step))
		if err != nil {
			return nil, err
		}
		if !found {
			break
		}
		transcript, err := runrecord.RequireInteractionTranscript(ctx, h.repository, interaction.Message)
		if err != nil {
			return nil, err
		}
		observable := agentObservable{Interaction: interaction.ID, Transcript: interaction.Message, Step: step}
		for _, message := range transcript.Messages {
			for _, call := range message.ToolCalls {
				observable.Calls = append(observable.Calls, agentToolCallObservable{Name: call.Name, Manual: call.Manual})
			}
			if message.ToolCallID != "" {
				observable.Results = append(observable.Results, agentToolResultObservable{
					ToolCallID: message.ToolCallID, Error: message.ToolResultError,
				})
			}
		}
		result = append(result, observable)
	}
	return result, nil
}

func writeAgentResult(response http.ResponseWriter, status int, value any, err error) {
	writeRefusableResult(response, status, value, err, "agent_refused")
}
