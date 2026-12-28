package agentloop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/runrecord"
)

// GenerateTurn returns the parsed assistant message for one model invocation.
type GenerateTurn func(context.Context, []modelapi.ChatMessage, []modelapi.ChatTool) (modelapi.ChatMessage, error)

// Turn checks the active definition's exact manuals even for a plain chat
// model. Only tools offered to the generator can be called.
// A sessionless chat has no tool history or mutation gate and gets no tools.
// An undecided write returns to the operator without running or granting it.
func (c *Coordinator) Turn(ctx context.Context, session *Session, agent string, history []modelapi.ChatMessage, supportsTools bool, generate GenerateTurn) (modelapi.ChatMessage, error) {
	var none modelapi.ChatMessage
	if ctx == nil || generate == nil || len(history) == 0 || history[len(history)-1].Role != modelapi.ChatRoleUser {
		return none, errors.New("agent loop: missing user turn or generator")
	}
	for _, m := range history {
		if m.Role != modelapi.ChatRoleUser && m.Role != modelapi.ChatRoleAssistant || m.Name != "" || m.ReasoningContent != "" || len(m.ToolCalls) != 0 || m.ToolCallID != "" || m.ToolResultError || len(m.Media) != 0 {
			return none, errors.New("agent loop: expected plain user and assistant messages")
		}
	}
	authority := runrecord.AgentAuthority{Repository: c.store}
	active, err := authority.RequireActive(ctx, agent)
	if err != nil {
		return none, err
	}
	def := active.Definition
	if def.ModelRecipe != c.identity.Recipe {
		return none, errors.New("agent loop: active recipe differs from generator")
	}
	prompt, found, err := artifact.ReadContent(ctx, c.store, def.Prompt)
	if err != nil || !found {
		return none, errors.Join(errors.New("agent loop: missing prompt"), err)
	}
	messages := append([]modelapi.ChatMessage{{Role: modelapi.ChatRoleSystem, Content: string(prompt.Data)}}, history...)
	var tools []modelapi.ChatTool
	bound := map[string]agenttool.Manual{}
	if session != nil {
		if !session.turn.TryLock() {
			return none, errors.New("agent loop: another chat turn is in progress")
		}
		defer session.turn.Unlock()
		for _, id := range def.ToolManuals {
			manual, err := agenttool.RequireManual(ctx, c.store, id)
			if err != nil {
				return none, err
			}
			registered, err := agenttool.ResolveRegisteredManual(ctx, c.store, manual.Name)
			if err != nil || registered.ID != id {
				return none, errors.Join(fmt.Errorf("agent loop: stale manual %q", manual.Name), err)
			}
			if !supportsTools {
				continue
			}
			tool, err := manualTool(manual)
			if err != nil {
				return none, err
			}
			bound[manual.Name] = manual
			tools = append(tools, tool)
		}
	}
	check := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		current, err := authority.RequireActive(ctx, agent)
		if err != nil || current.Activation.ID != active.Activation.ID {
			return errors.Join(errors.New("agent loop: activation changed during turn"), err)
		}
		return nil
	}
	for {
		if err := ctx.Err(); err != nil {
			return none, err
		}
		answer, err := generate(ctx, messages, tools)
		if err != nil {
			return none, err
		}
		if err := check(); err != nil {
			return none, err
		}
		if answer.Role != modelapi.ChatRoleAssistant {
			return none, errors.New("agent loop: expected assistant message")
		}
		if len(answer.ToolCalls) == 0 {
			return answer, nil
		}
		// Validate the complete batch before admitting even its first call.
		seen := make(map[string]bool, len(answer.ToolCalls))
		for _, call := range answer.ToolCalls {
			if err := modelapi.ValidateChatToolCall(call); err != nil {
				return none, err
			}
			m, ok := bound[call.Function.Name]
			if !ok || call.ID == "" || seen[call.ID] {
				return none, fmt.Errorf("agent loop: unbound or ambiguous tool call %q", call.Function.Name)
			}
			seen[call.ID] = true
			if _, err := agenttool.CanonicalArguments(m, json.RawMessage(call.Function.Arguments)); err != nil {
				return none, err
			}
		}
		messages = append(messages, answer)
		for i, call := range answer.ToolCalls {
			if i > 0 {
				if err := check(); err != nil {
					return none, err
				}
			}
			result, err := c.ProposeWithManuals(ctx, session, call.Function.Name, json.RawMessage(call.Function.Arguments), def.ID, def.ToolManuals)
			if errors.Is(err, errUndecided) {
				answer.ToolCalls = []modelapi.ChatToolCall{call}
				return answer, nil
			}
			if err != nil {
				return none, err
			}
			messages = append(messages, modelapi.ChatMessage{Role: modelapi.ChatRoleTool, ToolCallID: call.ID, Content: string(result)})
		}
	}
}

func manualTool(m agenttool.Manual) (modelapi.ChatTool, error) {
	properties := map[string]any{}
	var required []string
	for _, field := range m.Arguments {
		property := map[string]string{"type": string(field.Kind)}
		if field.Description != "" {
			property["description"] = field.Description
		}
		properties[field.Name] = property
		if field.Required {
			required = append(required, field.Name)
		}
	}
	schema := map[string]any{"type": "object", "properties": properties, "additionalProperties": false}
	if len(required) > 0 {
		schema["required"] = required
	}
	data, err := json.Marshal(schema)
	if err != nil {
		return modelapi.ChatTool{}, err
	}
	return modelapi.FunctionTool(m.Name, m.Description, data)
}
