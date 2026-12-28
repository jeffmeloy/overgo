package server

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

const (
	identifierRadix = 10
	identifierBits  = 64
)

func cloneResponseMessages(messages []modelapi.ChatMessage) []modelapi.ChatMessage {
	cloned := slices.Clone(messages)
	for index := range cloned {
		cloned[index].Media = slices.Clone(messages[index].Media)
		cloned[index].ToolCalls = slices.Clone(messages[index].ToolCalls)
	}
	return cloned
}

func interactionMessages(messages []modelapi.ChatMessage) []runrecord.InteractionMessage {
	result := make([]runrecord.InteractionMessage, len(messages))
	for index, message := range messages {
		converted := runrecord.InteractionMessage{
			Role: string(message.Role), Content: message.Content, ReasoningContent: message.ReasoningContent,
			Name: message.Name, ToolCallID: message.ToolCallID, ToolResultError: message.ToolResultError,
		}
		if len(message.Media) != 0 {
			converted.Media = make([]runrecord.InteractionMedia, len(message.Media))
		}
		for mediaIndex, media := range message.Media {
			converted.Media[mediaIndex] = runrecord.InteractionMedia{
				Type: string(media.Type), Data: media.Data, Format: media.Format,
				TextOffset: media.TextOffset, FPS: media.FPS,
			}
		}
		if len(message.ToolCalls) != 0 {
			converted.ToolCalls = make([]runrecord.InteractionToolCall, len(message.ToolCalls))
		}
		for toolIndex, call := range message.ToolCalls {
			converted.ToolCalls[toolIndex] = runrecord.InteractionToolCall{
				ID: call.ID, Type: string(call.Type), Name: call.Function.Name, Arguments: call.Function.Arguments,
			}
		}
		result[index] = converted
	}
	return result
}

func responseMessages(messages []runrecord.InteractionMessage) []modelapi.ChatMessage {
	result := make([]modelapi.ChatMessage, len(messages))
	for index, message := range messages {
		converted := modelapi.ChatMessage{
			Role: modelapi.ChatRole(message.Role), Content: message.Content, ReasoningContent: message.ReasoningContent,
			Name: message.Name, ToolCallID: message.ToolCallID, ToolResultError: message.ToolResultError,
		}
		if len(message.Media) != 0 {
			converted.Media = make([]modelapi.ChatMediaPart, len(message.Media))
		}
		for mediaIndex, media := range message.Media {
			converted.Media[mediaIndex] = modelapi.ChatMediaPart{
				Type: modelapi.ChatMediaType(media.Type), Data: media.Data, Format: media.Format,
				TextOffset: media.TextOffset, FPS: media.FPS,
			}
		}
		if len(message.ToolCalls) != 0 {
			converted.ToolCalls = make([]modelapi.ChatToolCall, len(message.ToolCalls))
		}
		for toolIndex, call := range message.ToolCalls {
			converted.ToolCalls[toolIndex] = modelapi.ChatToolCall{
				ID: call.ID, Type: modelapi.ChatToolType(call.Type),
				Function: modelapi.ChatToolFunction{Name: call.Name, Arguments: call.Arguments},
			}
		}
		result[index] = converted
	}
	return result
}

// publishResponseInteraction commits the durable record behind a
// response identifier. Failure surfaces to the caller: an identifier
// whose alias still names an older conversation must not be handed to
// a client as if it were durable.
func (h *Handler) publishResponseInteraction(
	ctx context.Context,
	responseID string,
	parent artifact.ID,
	messages []modelapi.ChatMessage,
	terminal runrecord.Outcome,
	reason runrecord.InteractionTerminalReason,
	record turnRecord,
) error {
	if h.repository == nil {
		return nil
	}
	description, ok := h.interactionDescription()
	if !ok {
		h.observationErrors.Add(counterStep)
		return errors.New("server: interaction authority is unavailable; the response cannot be stored")
	}
	_, err := runrecord.PublishInteractionWithContext(ctx, h.repository, runrecord.Interaction{
		Response: responseID, Recipe: description.Identity.Recipe, Model: description.Identity.Model,
		Node: description.Interaction.Node, Parent: parent, TerminalReason: reason, Continues: record.continues, Tools: record.tools,
	}, interactionMessages(messages), terminal, record.context)
	if err != nil {
		h.observationErrors.Add(counterStep)
		return fmt.Errorf("server: response interaction publication failed: %w", err)
	}
	h.events.publish(hubRecordsChanged, nil)
	return nil
}

// loadResponseInteraction answers the recorded turn the response names and its visible messages; found is false for a
// response the store does not hold or that the served recipe did not answer, and err a record that cannot be read.
func (h *Handler) loadResponseInteraction(ctx context.Context, responseID string) ([]modelapi.ChatMessage, runrecord.Interaction, bool, error) {
	if h.repository == nil {
		return nil, runrecord.Interaction{}, false, nil
	}
	interaction, found, err := runrecord.ResolveInteraction(ctx, h.repository, responseID)
	if err != nil {
		return nil, runrecord.Interaction{}, false, fmt.Errorf("server: response %q: %w", responseID, err)
	}
	if !found {
		return nil, runrecord.Interaction{}, false, nil
	}
	description, admitted := h.interactionDescription()
	if !admitted || interaction.Recipe != description.Identity.Recipe {
		return nil, runrecord.Interaction{}, false, nil
	}
	messages, err := runrecord.VisibleInteractionMessages(ctx, h.repository, description.Interaction, interaction)
	if err != nil {
		return nil, runrecord.Interaction{}, false, fmt.Errorf("server: response %q's messages: %w", responseID, err)
	}
	restored := responseMessages(messages)
	if !h.observeResponseID(responseID) {
		// Agent steps and turns have their own authority. Reading one
		// must never grant its calls to a Responses client.
		return restored, interaction, true, nil
	}
	// Durably replayed tool calls were model-produced when recorded;
	// they re-enter the issued set so a resumed conversation executes.
	for _, message := range restored {
		if message.Role == modelapi.ChatRoleAssistant && len(message.ToolCalls) != 0 {
			h.issuedCalls.record(message.ToolCalls...)
		}
	}
	return restored, interaction, true, nil
}

func (h *Handler) interactionDescription() (modelrecipe.RuntimeDescription, bool) {
	if h.host.recipeRuntimeDescription == nil {
		return modelrecipe.RuntimeDescription{}, false
	}
	description, err := h.host.recipeRuntimeDescription(recipe.TaskInference)
	return description, err == nil && description.Interaction.Valid()
}

// seedResponseIdentifiers advances the identifier counter past every
// durably recorded response, so a restarted server never reissues an
// identifier whose interaction alias already names an older
// conversation. Truncation of the alias listing is refused: a partial
// seed would silently reopen the collision.
func (h *Handler) seedResponseIdentifiers(ctx context.Context) error {
	if h.repository == nil {
		return nil
	}
	responses, err := responseInteractionNames(ctx, h.repository)
	for _, response := range responses {
		h.observeResponseID(response)
	}
	return err
}

// observeResponseID advances the identifier counter past a recorded response it could issue again. One not named
// resp_ and a counter value (another writer's, such as an agent step) is no identifier the counter issues, so it
// holds the counter at nothing.
func (h *Handler) observeResponseID(responseID string) bool {
	suffix, found := strings.CutPrefix(responseID, "resp_")
	if !found {
		return false
	}
	value, err := strconv.ParseUint(suffix, identifierRadix, identifierBits)
	if errors.Is(err, strconv.ErrSyntax) || errors.Is(err, strconv.ErrRange) {
		return false
	}
	for current := h.nextID.Load(); current < value && !h.nextID.CompareAndSwap(current, value); current = h.nextID.Load() {
	}
	return true
}

// responseTerminal projects the existing durable trace into Responses states.
// Legacy immutable traces omitted Terminal and were published only on success.
func responseTerminal(ctx context.Context, reader artifact.Reader, interaction runrecord.Interaction) (string, string) {
	trace, err := runrecord.RequireInteractionTrace(ctx, reader, interaction.Trace)
	if err != nil {
		return "failed", "The turn's terminal record could not be read: " + err.Error()
	}
	switch trace.Terminal {
	case "", runrecord.OutcomeSucceeded:
		if interaction.TerminalReason == runrecord.InteractionOutputLimit {
			return "incomplete", ""
		}
		return "completed", ""
	case runrecord.OutcomeCancelled:
		return "cancelled", "Stopped"
	case runrecord.OutcomeInconclusive:
		return "failed", "The server stopped before this turn was confirmed. Its saved prompt is available to send again."
	default:
		return "failed", "The turn failed. Its saved prompt is available to send again."
	}
}
