package server

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
)

func serveMCP(w http.ResponseWriter, r *http.Request, limit int64, rpc func(context.Context, []byte) any) {
	var message json.RawMessage
	if !decodeJSONBounded(w, r, &message, limit) {
		return
	}
	if answer := rpc(r.Context(), message); answer != nil {
		writeJSON(w, http.StatusOK, answer)
		return
	}
	w.WriteHeader(http.StatusAccepted)
}

func (h *Handler) capabilityTools(w http.ResponseWriter, r *http.Request) {
	if h.config.APIKey == "" {
		writeError(w, http.StatusForbidden, errorCodeUnsupportedOperation, "configure a bearer credential to enable MCP tools")
		return
	}
	server := agenttool.MCPServer{Name: "overgo", Version: "1", List: h.listCapabilityTools, Lookup: h.lookupCapabilityTool}
	serveMCP(w, r, maxRequestBytes, server.RPC)
}

// The generation listing also includes candidates a person can try, and
// entries shown with the reason they cannot run. Neither grants a tool.
func (h *Handler) toolCapabilities(ctx context.Context) ([]WorkflowCapability, error) {
	if h.config.Workflows == nil || h.repository == nil {
		return nil, nil
	}
	listed, err := h.config.Workflows.WorkflowCapabilities(ctx, workflowGeneration)
	if err != nil {
		return nil, err
	}
	if err := validateWorkflowCapabilities(listed); err != nil {
		return nil, err
	}
	var active []WorkflowCapability
	for _, c := range listed {
		if c.Refusal != "" || c.Task != recipe.TaskTranscription && !slices.Contains(generationTasks, c.Task) {
			continue
		}
		// A music tool must render a recording from a verified activation.
		// Planning alone only produces a document of semantic codes.
		if c.Task == recipe.TaskAudioGeneration {
			def := c.execution.Activation.Definition
			if c.Verification != modelrecipe.StateVerified || !c.Model.Valid() || c.planOnly || def.Model != c.Model || def.Task != c.Task {
				continue
			}
		}
		if c.Model.Valid() {
			// Store generation resolves the activation on each listing. The
			// resident transcriber pins a recipe at startup, so read its
			// current activation too. Candidates have no activation event.
			activation := c.execution.Activation
			if c.Task == recipe.TaskTranscription {
				if err := h.repository.Refresh(ctx); err != nil {
					return nil, err
				}
				activation, _, err = modelrecipe.ReadModelState(ctx, h.repository, c.Model, c.Task)
				if err != nil {
					return nil, err
				}
			}
			if activation.Definition.ID != c.Recipe || activation.Event.To != recipe.StatusActive {
				continue
			}
		}
		active = append(active, c)
	}
	return active, nil
}

// The full recipe or search manual digest fits in a tool name in unpadded URL-safe base64.
// A stale name can never select a different model serving the same task.
func identifiedToolName(name string, id artifact.ID) string {
	digest := id.Digest()
	return name + "_" + base64.RawURLEncoding.EncodeToString(digest[:])
}

func (h *Handler) listCapabilityTools(ctx context.Context) ([]agenttool.MCPTool, error) {
	active, err := h.toolCapabilities(ctx)
	if err != nil {
		return nil, err
	}
	tools := make([]agenttool.MCPTool, 0, len(active))
	for _, c := range active {
		tools = append(tools, agenttool.MCPTool{
			Name: identifiedToolName(string(c.Task), c.Recipe), Description: fmt.Sprintf("Run %s with %s (%s). Returns operation status, run and output artifact IDs.", c.Task, c.Name, c.Recipe),
			InputSchema: toolInputSchema(c.Controls), Annotations: map[string]bool{"readOnlyHint": false},
		})
	}
	if h.search != nil {
		m, err := agenttool.ResolveRegisteredManual(ctx, h.repository, "search")
		if err != nil && !errors.Is(err, agenttool.ErrManualUnregistered) {
			return nil, err
		}
		if m.Research != nil {
			tools = append(tools, agenttool.MCPTool{
				Name: identifiedToolName(m.Name, m.ID), Description: m.Description,
				InputSchema: toolInputSchema([]workflowControl{{Name: m.Arguments[0].Name, Type: workflowControlText, Required: true}}),
				Annotations: map[string]bool{"readOnlyHint": true},
			})
		}
	}
	return tools, nil
}

func (h *Handler) lookupCapabilityTool(ctx context.Context, name string) (agenttool.MCPCall, error) {
	if h.search != nil && strings.HasPrefix(name, "search_") {
		m, err := agenttool.ResolveRegisteredManual(ctx, h.repository, "search")
		if err != nil {
			return nil, err
		}
		if m.Research == nil || name != identifiedToolName(m.Name, m.ID) {
			return nil, errWorkflowNotAdmitted
		}
		return func(input json.RawMessage) (any, error) {
			args, err := agenttool.CanonicalArguments(m, input)
			if err != nil {
				return nil, err
			}
			return h.search(ctx, m, args)
		}, nil
	}
	active, err := h.toolCapabilities(ctx)
	if err != nil {
		return nil, err
	}
	for _, c := range active {
		if identifiedToolName(string(c.Task), c.Recipe) != name {
			continue
		}
		return func(input json.RawMessage) (any, error) {
			// Check the submitted fields before the workflow fills defaults,
			// just as /generation/run does. The operation owns execution and
			// its request context carries the client's cancellation.
			if _, err := validateWorkflowInput(c.Controls, input); err != nil {
				return nil, err
			}
			status, err := h.waitNativeWorkflow(ctx, c, input, "")
			if err != nil {
				return nil, err
			}
			if status.State != operation.StateCompleted {
				return nil, fmt.Errorf("operation %s %s: %s", status.ID, status.State, status.Failure)
			}
			return status, nil
		}, nil
	}
	return nil, errWorkflowNotAdmitted
}

func toolInputSchema(controls []workflowControl) map[string]any {
	fields := map[string]any{}
	var required []string
	for _, control := range controls {
		fields[control.Name] = toolControlSchema(control)
		if control.Required {
			required = append(required, control.Name)
		}
	}
	schema := map[string]any{"type": "object", "properties": fields, "additionalProperties": false}
	if len(required) > 0 {
		schema["required"] = required
	}
	return schema
}

func toolControlSchema(c workflowControl) map[string]any {
	schema := map[string]any{"type": "string"}
	switch c.Type {
	case workflowControlInteger, workflowControlNumber, workflowControlBoolean:
		schema["type"] = c.Type
	case workflowControlArtifact:
		c.Help = strings.TrimSpace("Stored " + c.Media + " artifact ID. " + c.Help)
	case workflowControlList:
		schema["type"] = "array"
		schema["items"] = toolControlSchema(*c.Item)
	case workflowControlObject:
		schema = toolInputSchema(c.Fields)
	}
	if c.Help != "" {
		schema["description"] = c.Help
	}
	if len(c.Choices) > 0 {
		schema["enum"] = c.Choices
	}
	if c.Default != nil && !c.Hint {
		schema["default"] = c.Default
	}
	return schema
}
