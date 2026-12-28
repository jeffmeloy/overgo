package modelapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"

	"overgo/internal/binaryschema"
	"overgo/internal/strictjson"
)

const (
	toolCallOpen     = "<tool_call>"
	toolCallClose    = "</tool_call>"
	functionPrefix   = "<function="
	functionClose    = "</function>"
	parameterPrefix  = "<parameter="
	parameterClosing = "</parameter>"
)

// declaresHermes recognizes the call structure in template examples regardless of the
// placeholder used for the function name. Older templates can declare just the example.
func declaresHermes(template string) bool {
	if strings.Contains(template, "<function=example_function_name>") {
		return true
	}
	for {
		_, rest, ok := strings.Cut(template, toolCallOpen)
		if !ok {
			return false
		}
		call, _, closed := strings.Cut(rest, toolCallClose)
		if !closed {
			return false
		}
		call = strings.TrimSpace(call)
		call = strings.TrimSpace(strings.TrimPrefix(call, `\n`))
		if strings.HasPrefix(call, functionPrefix) && strings.Contains(call, functionClose) {
			return true
		}
		template = rest
	}
}

// IncompleteToolCall retains only the text before an unfinished batch.
// The caller must know that generation hit its token limit to use it.
type IncompleteToolCall struct{ Prefix ChatMessage }

func (*IncompleteToolCall) Error() string {
	return "inference: tool-call output has an unterminated block"
}

// ParseChatOutput separates generated output into reasoning, visible content and tool calls by the syntax the chat
// template declares.
func ParseChatOutput(
	template, output string,
	tools []ChatTool,
) (ChatMessage, error) {
	markers, err := chatReasoningMarkers(template)
	if err != nil {
		return ChatMessage{}, err
	}
	if markers.open == selfHeader {
		stream := NewChatOutputStream(template, tools)
		if _, err := stream.Accept(output); err != nil {
			return ChatMessage{}, err
		}
		return stream.Finish()
	}
	reasoning, body, _, closed, err := markers.split(output, true)
	if err != nil {
		return ChatMessage{}, err
	}
	message, err := finishToolOutput(template, body, tools, reasoning, closed)
	if len(message.ToolCalls) != 0 {
		message.Content = strings.TrimSpace(message.Content)
	}
	return message, err
}

func finishToolOutput(template, body string, tools []ChatTool, reasoning string, closed bool) (ChatMessage, error) {
	message, err := parseChatToolOutput(template, body, tools)
	if cut, ok := err.(*IncompleteToolCall); ok {
		cut.Prefix.ReasoningContent, cut.Prefix.ReasoningClosed = reasoning, closed
	}
	if err != nil {
		return ChatMessage{}, err
	}
	message.ReasoningContent = reasoning
	message.ReasoningClosed = closed
	return message, nil
}

func parseChatToolOutput(template, body string, tools []ChatTool) (ChatMessage, error) {
	message := ChatMessage{Role: ChatRoleAssistant}
	firstCall := strings.Index(body, toolCallOpen)
	if firstCall < 0 {
		if strings.Contains(body, toolCallClose) {
			return ChatMessage{}, errors.New(
				"inference: tool-call output has an unmatched closing tag",
			)
		}
		message.Content = body
		return message, nil
	}
	message.Content = body[:firstCall]
	remainder := body[firstCall:]
	hermes := declaresHermes(template)
	for len(remainder) != 0 {
		remainder = strings.TrimLeft(remainder, " \t\r\n")
		if remainder == "" {
			break
		}
		if !strings.HasPrefix(remainder, toolCallOpen) {
			return ChatMessage{}, errors.New(
				"inference: text after a tool call is not supported",
			)
		}
		end := strings.Index(remainder, toolCallClose)
		if end < 0 {
			message.ToolCalls = nil
			return ChatMessage{}, &IncompleteToolCall{Prefix: message}
		}
		payload := strings.TrimSpace(remainder[len(toolCallOpen):end])
		var call ChatToolCall
		var err error
		if hermes {
			call, err = parseHermesToolCall(payload, tools)
		} else {
			call, err = parseJSONToolCall(payload, tools)
		}
		if err != nil {
			return ChatMessage{}, fmt.Errorf(
				"inference: parse tool call %d: %w",
				len(message.ToolCalls),
				err,
			)
		}
		message.ToolCalls = append(message.ToolCalls, call)
		remainder = remainder[end+len(toolCallClose):]
	}
	return message, nil
}

type reasoningMarkers struct {
	open, close string
}

// These are wire syntaxes, selected by markers in the loaded template rather
// than a model name. Thought channels are advertised by the retained Gemma
// templates; content channels follow pinned Colibri's Inkling wire contract.
// The legacy think syntax remains the fallback for existing callers.
func chatReasoningMarkers(template string) (reasoningMarkers, error) {
	legacy := reasoningMarkers{"<think>", "</think>"}
	formats := [...]reasoningMarkers{
		legacy,
		{selfHeader, messageEnd},
		{"<|channel>thought", "<channel|>"},
		{"<|content_thinking|>", "<|content_text|>"},
	}
	selected := legacy
	found := false
	for _, format := range formats {
		if !strings.Contains(template, format.open) || !strings.Contains(template, format.close) {
			continue
		}
		if found {
			return reasoningMarkers{}, errors.New("inference: chat template advertises ambiguous reasoning markers")
		}
		selected, found = format, true
	}
	return selected, nil
}

// ErrReasoningUnterminated is complete output whose reasoning block opened and never closed: a thought the generation
// ended inside.
var ErrReasoningUnterminated = errors.New("inference: reasoning output has an unterminated block")

// split withholds an explicitly opened reasoning block until its closing marker
// arrives. Only the following content is exposed to the tool scanner.
func (markers reasoningMarkers) split(output string, complete bool) (reasoning, content string, ready, closed bool, err error) {
	open, close := markers.open, markers.close
	openIndex := strings.Index(output, open)
	closeIndex := strings.Index(output, close)
	switch {
	case openIndex >= 0:
		if closeIndex < 0 && !complete {
			return "", "", false, false, nil
		}
		if closeIndex < openIndex {
			return "", "", false, false, ErrReasoningUnterminated
		}
		prefix := output[:openIndex]
		if strings.TrimSpace(prefix) != "" {
			return "", "", false, false, errors.New(
				"inference: text before a reasoning block is not supported",
			)
		}
		reasoning = strings.Trim(output[openIndex+len(open):closeIndex], "\r\n")
		content = strings.TrimLeft(output[closeIndex+len(close):], "\r\n")
	case closeIndex >= 0:
		// Some templates put opening tag in generation prompt;
		// decoder output therefore starts inside reasoning block
		reasoning = strings.Trim(output[:closeIndex], "\r\n")
		content = strings.TrimLeft(output[closeIndex+len(close):], "\r\n")
	default:
		content = output
	}
	if strings.Contains(content, open) || strings.Contains(content, close) {
		return "", "", false, false, errors.New(
			"inference: reasoning output contains unmatched markers",
		)
	}
	return reasoning, content, true, closeIndex >= 0, nil
}

func parseJSONToolCall(
	payload string,
	tools []ChatTool,
) (ChatToolCall, error) {
	var wire struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := strictjson.Decode(strings.NewReader(payload), &wire); err != nil {
		return ChatToolCall{}, err
	}
	if wire.Name == "" {
		return ChatToolCall{}, errors.New("function name is required")
	}
	if len(tools) != 0 && !chatToolExists(tools, wire.Name) {
		return ChatToolCall{}, fmt.Errorf(
			"function %q is not present in tools",
			wire.Name,
		)
	}
	if len(wire.Arguments) == 0 {
		return ChatToolCall{}, errors.New("function arguments are required")
	}
	arguments, err := compactToolArguments(wire.Arguments)
	if err != nil {
		return ChatToolCall{}, err
	}
	var parsedArguments any
	if err := json.Unmarshal(wire.Arguments, &parsedArguments); err != nil {
		return ChatToolCall{}, err
	}
	if err := validateParsedToolArguments(
		wire.Name,
		parsedArguments,
		tools,
	); err != nil {
		return ChatToolCall{}, err
	}
	return ChatToolCall{
		Type: ChatToolTypeFunction,
		Function: ChatToolFunction{
			Name:      wire.Name,
			Arguments: arguments,
		},
	}, nil
}

func parseHermesToolCall(
	payload string,
	tools []ChatTool,
) (ChatToolCall, error) {
	if !strings.HasPrefix(payload, functionPrefix) {
		return ChatToolCall{}, errors.New("function opening tag is required")
	}
	nameEnd := strings.IndexByte(payload[len(functionPrefix):], '>')
	if nameEnd < 0 {
		return ChatToolCall{}, errors.New("function opening tag is unterminated")
	}
	nameEnd += len(functionPrefix)
	name := payload[len(functionPrefix):nameEnd]
	if name == "" || strings.ContainsAny(name, "<>\r\n") {
		return ChatToolCall{}, errors.New("function name is invalid")
	}
	if len(tools) != 0 && !chatToolExists(tools, name) {
		return ChatToolCall{}, fmt.Errorf(
			"function %q is not present in tools",
			name,
		)
	}
	bodyStart := nameEnd + 1
	functionEnd := strings.LastIndex(payload, functionClose)
	if functionEnd < bodyStart ||
		strings.TrimSpace(payload[functionEnd+len(functionClose):]) != "" {
		return ChatToolCall{}, errors.New("function closing tag is required")
	}
	parameters, err := parseHermesParameters(
		name,
		payload[bodyStart:functionEnd],
		tools,
	)
	if err != nil {
		return ChatToolCall{}, err
	}
	return parameterCall(name, parameters, tools)
}

func parameterCall(name string, parameters map[string]any, tools []ChatTool) (ChatToolCall, error) {
	if err := validateParsedToolArguments(name, parameters, tools); err != nil {
		return ChatToolCall{}, err
	}
	arguments, err := json.Marshal(parameters)
	if err != nil {
		return ChatToolCall{}, err
	}
	return ChatToolCall{
		Type: ChatToolTypeFunction,
		Function: ChatToolFunction{
			Name:      name,
			Arguments: string(arguments),
		},
	}, nil
}

func chatToolExists(tools []ChatTool, name string) bool {
	for _, tool := range tools {
		if tool.Function.Name == name {
			return true
		}
	}
	return false
}

func validateParsedToolArguments(
	toolName string,
	arguments any,
	tools []ChatTool,
) error {
	if len(tools) == 0 {
		return nil
	}
	var definition *ChatToolDefinition
	for index := range tools {
		if tools[index].Function.Name == toolName {
			definition = &tools[index].Function
			break
		}
	}
	if definition == nil {
		return fmt.Errorf("function %q is not present in tools", toolName)
	}
	kind, _ := definition.Parameters["type"].(string)
	if kind != "" && kind != "object" {
		return nil
	}
	object, ok := arguments.(map[string]any)
	if !ok {
		return errors.New("function arguments must be an object")
	}
	properties, _ := definition.Parameters["properties"].(map[string]any)
	if additional, exists := definition.Parameters["additionalProperties"]; exists {
		if allowed, ok := additional.(bool); ok && !allowed {
			for name := range object {
				if _, known := properties[name]; !known {
					return fmt.Errorf("unknown function argument %q", name)
				}
			}
		}
	}
	for _, required := range schemaRequiredNames(
		definition.Parameters["required"],
	) {
		if _, exists := object[required]; !exists {
			return fmt.Errorf(
				"required function argument %q is missing",
				required,
			)
		}
	}
	for name, value := range object {
		property, _ := properties[name].(map[string]any)
		expected, _ := property["type"].(string)
		if !toolArgumentTypeMatches(expected, value) {
			return fmt.Errorf(
				"function argument %q does not match type %q",
				name,
				expected,
			)
		}
	}
	return nil
}

func schemaRequiredNames(value any) []string {
	switch typed := value.(type) {
	case []string:
		return typed
	case []any:
		result := make([]string, 0, len(typed))
		for _, item := range typed {
			if name, ok := item.(string); ok {
				result = append(result, name)
			}
		}
		return result
	default:
		return nil
	}
}

func toolArgumentTypeMatches(expected string, value any) bool {
	switch expected {
	case "", "null":
		return expected == "" || value == nil
	case "string":
		_, ok := value.(string)
		return ok
	case "integer":
		switch number := value.(type) {
		case int, int8, int16, int32, int64,
			uint, uint8, uint16, uint32, uint64:
			return true
		case float64:
			return number == float64(int64(number))
		default:
			return false
		}
	case "number":
		switch value.(type) {
		case int, int8, int16, int32, int64,
			uint, uint8, uint16, uint32, uint64,
			float32, float64:
			return true
		default:
			return false
		}
	case "boolean":
		_, ok := value.(bool)
		return ok
	case "object":
		_, ok := value.(map[string]any)
		return ok
	case "array":
		_, ok := value.([]any)
		return ok
	default:
		return true
	}
}

func parseHermesParameters(
	toolName, body string,
	tools []ChatTool,
) (map[string]any, error) {
	parameters := make(map[string]any)
	remainder := strings.TrimSpace(body)
	for remainder != "" {
		if !strings.HasPrefix(remainder, parameterPrefix) {
			return nil, errors.New("parameter opening tag is required")
		}
		nameEnd := strings.IndexByte(remainder[len(parameterPrefix):], '>')
		if nameEnd < 0 {
			return nil, errors.New("parameter opening tag is unterminated")
		}
		nameEnd += len(parameterPrefix)
		name := remainder[len(parameterPrefix):nameEnd]
		if name == "" || strings.ContainsAny(name, "<>\r\n") {
			return nil, errors.New("parameter name is invalid")
		}
		if _, duplicate := parameters[name]; duplicate {
			return nil, fmt.Errorf("parameter %q is duplicated", name)
		}
		end := strings.Index(remainder[nameEnd+1:], parameterClosing)
		if end < 0 {
			return nil, fmt.Errorf("parameter %q is unterminated", name)
		}
		end += nameEnd + 1
		value := strings.Trim(remainder[nameEnd+1:end], "\r\n")
		parameters[name] = coerceToolParameter(toolName, name, value, tools)
		remainder = strings.TrimSpace(
			remainder[end+len(parameterClosing):],
		)
	}
	return parameters, nil
}

func coerceToolParameter(
	toolName, parameter, value string,
	tools []ChatTool,
) any {
	for _, tool := range tools {
		if tool.Function.Name != toolName {
			continue
		}
		properties, _ := tool.Function.Parameters["properties"].(map[string]any)
		property, _ := properties[parameter].(map[string]any)
		kind, _ := property["type"].(string)
		switch kind {
		case "integer":
			// A value that is no number of the kind stays the text the model wrote.
			parsed, err := strconv.ParseInt(value, binaryschema.DecimalRadix, binaryschema.Width64Bits)
			if !errors.Is(err, strconv.ErrSyntax) && !errors.Is(err, strconv.ErrRange) {
				return parsed
			}
		case "number":
			parsed, err := strconv.ParseFloat(value, binaryschema.Width64Bits)
			if !errors.Is(err, strconv.ErrSyntax) && !errors.Is(err, strconv.ErrRange) {
				return parsed
			}
		case "boolean":
			parsed, err := strconv.ParseBool(value)
			if !errors.Is(err, strconv.ErrSyntax) {
				return parsed
			}
		case "array", "object":
			// Text that is no JSON stays the text the model wrote.
			var parsed any
			var syntax *json.SyntaxError
			if err := json.Unmarshal([]byte(value), &parsed); !errors.As(err, &syntax) && !errors.Is(err, io.ErrUnexpectedEOF) {
				return parsed
			}
		}
		break
	}
	return value
}

func compactToolArguments(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || !json.Valid(raw) {
		return "", errors.New("function arguments must be valid JSON")
	}
	var output bytes.Buffer
	if err := json.Compact(&output, raw); err != nil {
		return "", err
	}
	return output.String(), nil
}
