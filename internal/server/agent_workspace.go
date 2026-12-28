package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/runrecord"
)

// The agent workspace is protocol projection only: it decodes requests,
// calls the coordinator that owns admission, and encodes results. It
// holds no tool runtime and no session store of its own -- sessions are
// coordinator state keyed by id, and every durable fact lives in the
// interaction ledger the coordinator writes.

type agentSessions struct {
	mu       sync.Mutex
	sessions map[string]*agentloop.Session
	// turns serializes a session's chat turn numbering with its publication.
	turns sync.Mutex
}

// get returns the live session, restoring it from the durable
// interaction ledger on first sight so a restarted server neither
// forgets a session's step count and inspection state nor forges them.
// The session itself serializes its steps; this map only names it.
func (s *agentSessions) get(ctx context.Context, coordinator *agentloop.Coordinator, id string) (*agentloop.Session, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.sessions == nil {
		s.sessions = map[string]*agentloop.Session{}
	}
	if session, found := s.sessions[id]; found {
		return session, nil
	}
	session, err := coordinator.RestoreSession(ctx, id)
	if err != nil {
		return nil, err
	}
	s.sessions[id] = session
	return session, nil
}

// agentTools projects the registered tool catalog with its effect
// classes and publication coverage; the GUI reads effect to badge
// mutation tools and drives the approval control from it.
func (h *Handler) agentTools(response http.ResponseWriter, request *http.Request) {
	if err := h.repository.Refresh(request.Context()); err != nil {
		writeError(response, http.StatusInternalServerError, "agent_error", err.Error())
		return
	}
	names, err := aliasNamesUnder(request.Context(), h.repository, agenttool.RegisteredAliasPrefix)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "agent_error", err.Error())
		return
	}
	tools := make([]agentToolView, 0, len(names))
	registered := 0
	for _, name := range names {
		registered++
		manual, err := agenttool.ResolveRegisteredManual(request.Context(), h.repository, name)
		if err != nil {
			tools = append(tools, agentToolView{Name: name, Stale: err.Error()})
			continue
		}
		tools = append(tools, agentToolView{
			Name: manual.Name, Description: manual.Description, Effect: string(manual.Effect), Manual: manual.ID,
		})
	}
	writeJSON(response, http.StatusOK, map[string]any{
		"tools": tools, "coverage": map[string]any{"registered": registered, "published": len(tools)},
	})
}

// agentStep projects one coordinator step: decode the proposed tool,
// admit it under the coordinator's rules, and encode the durable
// result or the typed refusal.
func (h *Handler) agentStep(response http.ResponseWriter, request *http.Request) {
	var body agentStepRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	// A step names its session and tool; an agent name binds the session to that active agent,
	// and without one the session is the coordinator's own.
	if body.Session == "" || body.Tool == "" {
		writeError(response, http.StatusBadRequest, "invalid_request", "session and tool are required")
		return
	}
	arguments := body.Arguments
	if len(arguments) == 0 {
		arguments = json.RawMessage(`{}`)
	}
	sessionID := agentSessionID(body.Agent, body.Session)
	var active runrecord.ActiveAgent
	var err error
	if body.Agent != "" {
		active, err = (runrecord.AgentAuthority{Repository: h.repository}).RequireActive(request.Context(), body.Agent)
		description, described := h.interactionDescription()
		if err != nil || !described || active.Definition.ModelRecipe != description.Identity.Recipe {
			writeError(response, http.StatusUnprocessableEntity, "agent_step_refused", "active agent model recipe differs from served runtime")
			return
		}
	}
	session, err := h.agentSessions.get(request.Context(), h.agentCoordinator, sessionID)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "agent_error", err.Error())
		return
	}
	// An approved step first RECORDS the operator's grant as a durable
	// decision bound to the exact tool identity and argument bytes; the
	// proposal gate then verifies that committed decision. The grant must
	// name the operation identity the /agents/approval preview projected --
	// a step request cannot approve state its operator never saw.
	if body.Approval != "" {
		approved, parseErr := artifact.ParseID(body.Approval)
		if parseErr != nil {
			writeError(response, http.StatusBadRequest, "invalid_request", "approval must name the previewed operation identity: "+parseErr.Error())
			return
		}
		if body.Agent == "" {
			_, err = h.agentCoordinator.ApproveMutation(request.Context(), session, body.Tool, arguments, approved)
		} else {
			_, err = h.agentCoordinator.ApproveMutationWithManuals(
				request.Context(), session, body.Tool, arguments, approved, active.Definition.ID, active.Definition.ToolManuals,
			)
		}
		if err != nil {
			writeError(response, http.StatusUnprocessableEntity, "agent_step_refused", err.Error())
			return
		}
	}
	// A running tool's output reaches the page as it arrives; the result below stays the authority.
	ctx := agenttool.WithOutputObserver(request.Context(), h.agentOutput(sessionID))
	var result json.RawMessage
	if body.Agent == "" {
		result, err = h.agentCoordinator.Propose(ctx, session, body.Tool, arguments)
	} else {
		ctx = agenttool.WithAgentDatasets(ctx, active.Definition.Datasets)
		result, err = h.agentCoordinator.ProposeWithManuals(
			ctx, session, body.Tool, arguments, active.Definition.ID, active.Definition.ToolManuals,
		)
	}
	if err != nil {
		writeError(response, http.StatusUnprocessableEntity, "agent_step_refused", err.Error())
		return
	}
	writeJSON(response, http.StatusOK, map[string]any{
		"session": session.ID, "steps": session.Steps, "bound": h.config.MaxStoredResponses, "inspected": session.Inspection.Valid(),
		"interaction": idText(session.Interaction), "result": result,
	})
}

type agentToolView struct {
	Name        string      `json:"name"`
	Description string      `json:"description,omitzero"`
	Effect      string      `json:"effect,omitzero"`
	Stale       string      `json:"stale,omitzero"`
	Manual      artifact.ID `json:"manual,omitzero"`
}

type agentStepRequest struct {
	Agent     string          `json:"agent,omitzero"`
	Session   string          `json:"session"`
	Tool      string          `json:"tool"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
	// Approval names the operation identity the /agents/approval preview
	// projected for this step; a boolean can no longer grant blind.
	Approval string `json:"approval,omitzero"`
}

// agentApprovalPreview projects the decision facts an operator grants
// on: the next step's operation, the manual's identity and effect, the
// exact argument bytes a grant would bind, any committed decision, and
// whether it binds these facts. It publishes and executes nothing.
func (h *Handler) agentApprovalPreview(response http.ResponseWriter, request *http.Request) {
	var body agentStepRequest
	if !h.decodeBoundedJSON(response, request, &body) {
		return
	}
	if body.Session == "" || body.Tool == "" {
		writeError(response, http.StatusBadRequest, "invalid_request", "session and tool are required")
		return
	}
	arguments := body.Arguments
	if len(arguments) == 0 {
		arguments = json.RawMessage(`{}`)
	}
	sessionID := agentSessionID(body.Agent, body.Session)
	session, err := h.agentSessions.get(request.Context(), h.agentCoordinator, sessionID)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "agent_error", err.Error())
		return
	}
	preview, err := h.agentCoordinator.PreviewMutationDecision(request.Context(), session, body.Tool, arguments)
	if err != nil {
		writeError(response, http.StatusUnprocessableEntity, "agent_preview_refused", err.Error())
		return
	}
	payload := map[string]any{
		"call_id": preview.CallID, "operation": idText(preview.Operation),
		"manual": idText(preview.Manual), "tool": preview.Tool,
		"effect": string(preview.Effect), "arguments": wireArguments(preview.Arguments),
		"binds": preview.Binds,
	}
	if preview.Decision != nil {
		payload["decision"] = map[string]any{
			"id": idText(preview.Decision.ID), "answer": string(preview.Decision.Answer),
			"tool": preview.Decision.Tool, "arguments": wireArguments(preview.Decision.Arguments),
		}
	}
	writeJSON(response, http.StatusOK, payload)
}

// wireArguments: arguments are lists on the wire; a call without them is [], never null.
func wireArguments(arguments []string) []string {
	if arguments == nil {
		return []string{}
	}
	return arguments
}

// agentSessionList projects every durable agent session from the
// interaction alias namespace: the session identity, its recorded
// step count, the interaction tip, and its inspection state against the
// step bound, each read from the session's end, so a list builds no
// session and an agent step never waits on one. A restarted server lists
// exactly what the ledger remembers.
func (h *Handler) agentSessionList(response http.ResponseWriter, request *http.Request) {
	names, err := responseInteractionNames(request.Context(), h.repository)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "agent_error", err.Error())
		return
	}
	steps := map[string]int{}
	for _, name := range names {
		base, stepText, ok := strings.Cut(name, "-step-")
		if !ok {
			continue
		}
		step, err := strconv.Atoi(stepText)
		if err != nil {
			writeError(response, http.StatusInternalServerError, "agent_error", fmt.Sprintf("agent response %s names a step that is no number: %v", name, err))
			return
		}
		if step > steps[base] {
			steps[base] = step
		}
	}
	sessions := make([]map[string]any, 0, len(steps))
	for id, last := range steps {
		tip, err := h.agentCoordinator.ReadSessionTip(request.Context(), id, last)
		if err != nil {
			// A session whose end cannot be read is not left out of a list that answers as whole.
			writeError(response, http.StatusInternalServerError, "agent_error", fmt.Sprintf("read agent session %s: %v", id, err))
			return
		}
		sessions = append(sessions, map[string]any{
			"id": id, "steps": tip.Steps, "bound": h.config.MaxStoredResponses, "inspected": tip.Inspected,
			"interaction": idText(tip.Interaction),
		})
	}
	slices.SortFunc(sessions, func(left, right map[string]any) int {
		return strings.Compare(left["id"].(string), right["id"].(string))
	})
	writeJSON(response, http.StatusOK, map[string]any{"sessions": sessions})
}

// agentProvenance walks one recorded step's full evidence: the
// interaction and its transcript facts (tool name, exact manual
// identity, arguments, result), the mutation receipt chain from tip
// back to admission, and the committed decision -- every link an
// artifact identity the operator can open. The walk reads what the
// step durably wrote; it derives nothing.
func (h *Handler) agentProvenance(response http.ResponseWriter, request *http.Request) {
	session := request.URL.Query().Get("session")
	step := request.URL.Query().Get("step")
	if session == "" || step == "" {
		writeError(response, http.StatusBadRequest, "invalid_request", "session and step are required")
		return
	}
	callID := session + "-step-" + step
	interaction, found, err := runrecord.ResolveInteraction(request.Context(), h.repository, callID)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	if !found {
		writeError(response, http.StatusNotFound, "not_found", "no interaction is recorded for this step")
		return
	}
	payload := map[string]any{
		"call_id": callID, "interaction": idText(interaction.ID),
		"transcript": idText(interaction.Message), "trace": idText(interaction.Trace),
	}
	if interaction.Parent.Valid() {
		payload["parent"] = idText(interaction.Parent)
	}
	transcript, err := runrecord.RequireInteractionTranscript(request.Context(), h.repository, interaction.Message)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	for _, message := range transcript.Messages {
		for _, call := range message.ToolCalls {
			payload["tool"] = call.Name
			payload["arguments"] = call.Arguments
			if call.Manual.Valid() {
				payload["manual"] = idText(call.Manual)
			}
		}
		if message.ToolCallID != "" {
			payload["result"] = map[string]any{"content": message.Content, "error": message.ToolResultError}
		}
	}
	operation, err := agentloop.MutationReceiptOperation(callID)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	tip, found, err := runrecord.ResolveStageReceipt(request.Context(), h.repository, operation, h.agentCoordinator.ServingIdentity().Node)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	if found {
		receipts := []map[string]any{}
		for current := tip; ; {
			entry := map[string]any{"id": idText(current.ID), "state": string(current.State)}
			if current.Failure != "" {
				entry["failure"] = current.Failure
			}
			receipts = append(receipts, entry)
			if !current.Previous.Valid() {
				break
			}
			content, present, err := artifact.ReadContent(request.Context(), h.repository, current.Previous)
			if err != nil {
				writeGenerationError(response, err)
				return
			}
			if !present {
				break // the chain's earlier receipts are not held here
			}
			if current, err = runrecord.ParseStageReceipt(content.Data); err != nil {
				writeGenerationError(response, err)
				return
			}
		}
		payload["operation"] = idText(operation)
		payload["receipts"] = receipts
	}
	decision, found, err := runrecord.ResolveHumanDecision(request.Context(), h.repository, operation)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	if found {
		payload["decision"] = map[string]any{
			"id": idText(decision.ID), "answer": string(decision.Answer),
			"tool": decision.Tool, "arguments": decision.Arguments,
		}
	}
	writeJSON(response, http.StatusOK, payload)
}

// buildAgentRuntime binds a coordinator over the served store when a
// serving identity is available; without one the agent routes report
// unavailability rather than serve a runtime with no durable identity.
func (h *Handler) buildAgentRuntime() {
	if h.repository == nil {
		h.agentUnavailable = errors.New("the server holds no store")
		return
	}
	// MCP can search even on a server without a chat model.
	executor := agenttool.NewExecutor()
	search, err := agenttool.RegisterSearch(executor, h.repository)
	if err != nil {
		h.agentUnavailable = err
		return
	}
	h.search = search
	description, ok := h.interactionDescription()
	if !ok {
		h.agentUnavailable = errors.New("the served model has no durable interaction identity")
		return
	}
	if err := agenttool.RegisterStandardBuiltins(executor, h.repository); err != nil {
		h.agentUnavailable = fmt.Errorf("its standard tools cannot be registered: %w", err)
		return
	}
	// The standard manuals publish idempotently at boot: a fresh store
	// serves a working agent workspace out of the box instead of
	// refusing every tool until an operator runs the CLI.
	manuals, err := agenttool.StandardManuals()
	if err != nil {
		h.agentUnavailable = fmt.Errorf("its standard manuals cannot be read: %w", err)
		return
	}
	if _, err := agenttool.PublishManualCatalog(context.Background(), h.repository, manuals); err != nil {
		h.agentUnavailable = fmt.Errorf("its standard manuals cannot be published: %w", err)
		return
	}
	coordinator, err := agentloop.New(h.repository, executor, agentloop.Identity{
		Recipe: description.Identity.Recipe, Model: description.Identity.Model,
		Node: description.Interaction.Node,
	}, h.config.MaxStoredResponses)
	if err != nil {
		h.agentUnavailable = fmt.Errorf("its coordinator cannot be made: %w", err)
		return
	}
	h.agentCoordinator = coordinator
}
