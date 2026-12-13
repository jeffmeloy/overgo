package inference

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"

	"overgo/internal/jinja"
	"overgo/internal/modelapi"
	"overgo/internal/tokenizer"
)

const (
	chatMLStart       = "<|im_start|>"
	chatMLEnd         = "<|im_end|>"
	gemmaTurnStart    = "<start_of_turn>"
	gemmaTurnEnd      = "<end_of_turn>"
	llama3HeaderStart = "<|start_header_id|>"
	llama3HeaderEnd   = "<|end_header_id|>"
	llama3EndTurn     = "<|eot_id|>"
	llama3BeginText   = "<|begin_of_text|>"
)

// FormatChat: selects native formatter from boundary tokens in loaded
// vocabulary; Supported families currently include ChatML and Gemma turns
func (r *Runner) FormatChat(messages []modelapi.ChatMessage) (string, error) {
	return r.FormatChatWithOptions(messages, modelapi.ChatFormatOptions{
		AddGenerationPrompt: true,
		EnableThinking:      true,
	})
}

func (r *Runner) FormatChatWithOptions(
	messages []modelapi.ChatMessage,
	options modelapi.ChatFormatOptions,
) (string, error) {
	if r == nil || r.vocab == nil {
		return "", errRunnerNil
	}
	for index := range messages {
		if len(messages[index].Media) != 0 {
			return "", fmt.Errorf("inference: chat message %d requires multimodal projection", index)
		}
	}
	source := r.chatTemplateSource(options.Tools)
	if source != "" {
		return r.formatJinjaChatNative(source, messages, options)
	}
	if len(options.Tools) != 0 {
		return "", errors.New("inference: tools require a GGUF Jinja chat template")
	}
	if !options.AddGenerationPrompt {
		return "", errors.New("inference: native chat formatters require add_generation_prompt")
	}
	if _, start := r.vocab.ID(chatMLStart); start {
		if _, end := r.vocab.ID(chatMLEnd); end {
			return formatChatML(messages)
		}
	}
	if _, start := r.vocab.ID(gemmaTurnStart); start {
		if _, end := r.vocab.ID(gemmaTurnEnd); end {
			return formatGemmaChat(messages)
		}
	}
	if _, start := r.vocab.ID(llama3HeaderStart); start {
		if _, end := r.vocab.ID(llama3HeaderEnd); end {
			if _, eot := r.vocab.ID(llama3EndTurn); eot {
				return formatLlama3Chat(messages)
			}
		}
	}
	return "", errors.New("inference: vocabulary has no supported chat-template boundaries")
}

// lastTurnStart is the index of the prompt's last turn-opening token, where its history ends and its newest turn
// begins (the assistant turn a chat prompt asks for); zero without one.
func (r *Runner) lastTurnStart(ids []tokenizer.TokenID) int {
	for _, marker := range []string{chatMLStart, gemmaTurnStart, llama3HeaderStart} {
		if id, ok := r.vocab.ID(marker); ok {
			for index := len(ids) - 1; index > 0; index-- {
				if ids[index] == id {
					return index
				}
			}
			return 0
		}
	}
	return 0
}

// buildChatContext assembles the variables a chat template is rendered over,
// as transformers hands them to a template: the messages, the tools or None,
// the two tokens, the switches, and no documents.
func (r *Runner) buildChatContext(
	messages []modelapi.ChatMessage,
	options modelapi.ChatFormatOptions,
) (map[string]any, error) {
	wireMessages := make([]any, len(messages))
	for index, message := range messages {
		if !message.Role.Valid() {
			return nil, fmt.Errorf(
				"inference: chat message %d has unsupported role %q",
				index,
				message.Role,
			)
		}
		wire := map[string]any{
			"role":    string(message.Role),
			"content": message.Content,
		}
		if message.ReasoningContent != "" {
			wire["reasoning_content"] = message.ReasoningContent
		}
		if message.Name != "" {
			wire["name"] = message.Name
		}
		if message.ToolCallID != "" {
			wire["tool_call_id"] = message.ToolCallID
		}
		if message.ToolResultError {
			wire["is_error"] = true
		}
		if len(message.ToolCalls) != 0 {
			calls := make([]any, len(message.ToolCalls))
			for callIndex, call := range message.ToolCalls {
				described, err := templateToolCall(call)
				if err != nil {
					return nil, fmt.Errorf(
						"inference: chat message %d tool_call %d: %w",
						index,
						callIndex,
						err,
					)
				}
				calls[callIndex] = described
			}
			wire["tool_calls"] = calls
		}
		wireMessages[index] = wire
	}
	// A request that offers no tool gives a template None for its tools, as
	// transformers does, and not an empty list.
	tools := jinja.None
	if len(options.Tools) != 0 {
		wireTools := make([]any, len(options.Tools))
		for index, tool := range options.Tools {
			if err := modelapi.ValidateChatTool(tool); err != nil {
				return nil, fmt.Errorf("inference: chat tool %d: %w", index, err)
			}
			described, err := templateTool(tool)
			if err != nil {
				return nil, fmt.Errorf("inference: chat tool %d: %w", index, err)
			}
			wireTools[index] = described
		}
		tools = wireTools
	}
	bos := vocabularyTokenText(r.vocab, r.vocab.BOS)
	eos := vocabularyTokenText(r.vocab, r.vocab.EOS)
	context := map[string]any{
		"messages":              wireMessages,
		"bos_token":             bos,
		"eos_token":             eos,
		"add_generation_prompt": options.AddGenerationPrompt,
		"enable_thinking":       options.EnableThinking,
		"tools":                 tools,
		"documents":             jinja.None,
	}
	for name, value := range options.TemplateKwargs {
		if _, reserved := context[name]; reserved {
			return nil, fmt.Errorf("inference: chat template kwarg %q overrides a reserved context key", name)
		}
		if value == nil {
			// A variable a request sets to null is None to a template, not a name left undefined.
			value = jinja.None
		}
		context[name] = value
	}
	return context, nil
}

// templateTool is a tool as a template is handed it, which is as
// transformers hands a template the tool a caller passes: a mapping with its
// keys, and those of every object in it, in the order the request wrote
// them. A tool built here and written by no request, or changed since it was
// read, has no such order, and is handed over as its fields marshal: type
// before function, name before description before parameters, and each
// object of the parameters by sorted key.
func templateTool(tool modelapi.ChatTool) (any, error) {
	if len(tool.Written()) != 0 {
		var read modelapi.ChatTool
		if err := read.UnmarshalJSON(tool.Written()); err != nil {
			return nil, fmt.Errorf("inference: the tool %s as written: %w", tool.Function.Name, err)
		}
		if read.Type == tool.Type && read.Function.Name == tool.Function.Name &&
			read.Function.Description == tool.Function.Description && reflect.DeepEqual(read.Function.Parameters, tool.Function.Parameters) {
			return jinja.DecodeJSON(tool.Written())
		}
	}
	marshalled, err := json.Marshal(tool)
	if err != nil {
		return nil, err
	}
	return jinja.DecodeJSON(marshalled)
}

// templateToolCall is an earlier tool call as a template is handed it: a
// mapping in the order a request writes one, with the call's arguments, a
// JSON text in a request, as the mapping that text holds. That is what
// transformers' documentation tells a caller to pass and what the models'
// templates read: they walk the arguments' items. Arguments that are not a
// JSON object are handed over as the text they are.
func templateToolCall(call modelapi.ChatToolCall) (any, error) {
	if err := modelapi.ValidateChatToolCall(call); err != nil {
		return nil, err
	}
	decoded, err := jinja.DecodeJSON([]byte(call.Function.Arguments))
	if err != nil {
		return nil, err
	}
	function := jinja.NewDict()
	function.Set("name", call.Function.Name)
	arguments := any(call.Function.Arguments)
	if _, mapping := decoded.(*jinja.Dict); mapping {
		arguments = decoded
	}
	function.Set("arguments", arguments)
	described := jinja.NewDict()
	if call.ID != "" {
		described.Set("id", call.ID)
	}
	described.Set("type", string(call.Type))
	described.Set("function", function)
	return described, nil
}

func formatChatML(messages []modelapi.ChatMessage) (string, error) {
	if len(messages) == 0 {
		return "", errors.New("inference: chat message list is empty")
	}
	var result strings.Builder
	for index, message := range messages {
		if !message.Role.Valid() {
			return "", fmt.Errorf("inference: chat message %d has unsupported role %q", index, message.Role)
		}
		if strings.Contains(message.Content, chatMLStart) ||
			strings.Contains(message.Content, chatMLEnd) {
			return "", fmt.Errorf("inference: chat message %d contains a ChatML boundary token", index)
		}
		result.WriteString(chatMLStart)
		result.WriteString(string(message.Role))
		result.WriteByte('\n')
		result.WriteString(message.Content)
		result.WriteString(chatMLEnd)
		result.WriteByte('\n')
	}
	result.WriteString(chatMLStart)
	result.WriteString(string(modelapi.ChatRoleAssistant))
	result.WriteByte('\n')
	return result.String(), nil
}

func formatGemmaChat(messages []modelapi.ChatMessage) (string, error) {
	if len(messages) == 0 {
		return "", errors.New("inference: chat message list is empty")
	}
	firstUserPrefix := ""
	first := 0
	if messages[0].Role == modelapi.ChatRoleSystem {
		if err := rejectChatBoundary(messages[0].Content, 0, gemmaTurnStart, gemmaTurnEnd); err != nil {
			return "", err
		}
		firstUserPrefix = messages[0].Content + "\n\n"
		first = 1
	}
	var result strings.Builder
	for index := first; index < len(messages); index++ {
		message := messages[index]
		wantRole := modelapi.ChatRoleUser
		renderedRole := "user"
		if (index-first)%2 == 1 {
			wantRole = modelapi.ChatRoleAssistant
			renderedRole = "model"
		}
		if message.Role != wantRole {
			return "", fmt.Errorf(
				"inference: Gemma chat message %d role %q; want %q",
				index,
				message.Role,
				wantRole,
			)
		}
		if err := rejectChatBoundary(message.Content, index, gemmaTurnStart, gemmaTurnEnd); err != nil {
			return "", err
		}
		result.WriteString(gemmaTurnStart)
		result.WriteString(renderedRole)
		result.WriteByte('\n')
		if index == first {
			result.WriteString(firstUserPrefix)
		}
		result.WriteString(strings.TrimSpace(message.Content))
		result.WriteString(gemmaTurnEnd)
		result.WriteByte('\n')
	}
	result.WriteString(gemmaTurnStart)
	result.WriteString("model\n")
	return result.String(), nil
}

func formatLlama3Chat(messages []modelapi.ChatMessage) (string, error) {
	if len(messages) == 0 {
		return "", errors.New("inference: chat message list is empty")
	}
	var result strings.Builder
	nextRole := modelapi.ChatRoleUser
	for index, message := range messages {
		if index == 0 && message.Role == modelapi.ChatRoleSystem {
			nextRole = modelapi.ChatRoleUser
		} else {
			if message.Role != nextRole {
				return "", fmt.Errorf(
					"inference: Llama 3 chat message %d role %q; want %q",
					index,
					message.Role,
					nextRole,
				)
			}
			if nextRole == modelapi.ChatRoleUser {
				nextRole = modelapi.ChatRoleAssistant
			} else {
				nextRole = modelapi.ChatRoleUser
			}
		}
		if err := rejectChatBoundary(
			message.Content,
			index,
			llama3BeginText,
			llama3HeaderStart,
			llama3HeaderEnd,
			llama3EndTurn,
		); err != nil {
			return "", err
		}
		result.WriteString(llama3HeaderStart)
		result.WriteString(string(message.Role))
		result.WriteString(llama3HeaderEnd)
		result.WriteString("\n\n")
		result.WriteString(strings.TrimSpace(message.Content))
		result.WriteString(llama3EndTurn)
	}
	result.WriteString(llama3HeaderStart)
	result.WriteString(string(modelapi.ChatRoleAssistant))
	result.WriteString(llama3HeaderEnd)
	result.WriteString("\n\n")
	return result.String(), nil
}

func rejectChatBoundary(content string, index int, boundaries ...string) error {
	for _, boundary := range boundaries {
		if strings.Contains(content, boundary) {
			return fmt.Errorf(
				"inference: chat message %d contains a chat boundary token",
				index,
			)
		}
	}
	return nil
}
