package modelapi

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/strictjson"
)

// ChatRole is the speaker of a chat message.
type ChatRole string

const (
	// ChatRoleSystem speaks the system prompt.
	ChatRoleSystem ChatRole = "system"
	// ChatRoleUser speaks the user's turns.
	ChatRoleUser ChatRole = "user"
	// ChatRoleAssistant speaks the model's turns.
	ChatRoleAssistant ChatRole = "assistant"
	// ChatRoleTool carries a tool call's result.
	ChatRoleTool ChatRole = "tool"
)

// Valid reports a role a chat message may have.
func (role ChatRole) Valid() bool {
	return role == ChatRoleSystem || role == ChatRoleUser || role == ChatRoleAssistant || role == ChatRoleTool
}

// ChatMessage is one turn of a chat: its role, text, media, reasoning and tool calls, or a tool's result.
type ChatMessage struct {
	// ReasoningClosed reports a closing marker parsed from generated output.
	ReasoningClosed  bool            `json:"-"`
	Role             ChatRole        `json:"role"`
	Content          string          `json:"content"`
	Media            []ChatMediaPart `json:"-"`
	ReasoningContent string          `json:"reasoning_content,omitzero"`
	Name             string          `json:"name,omitzero"`
	ToolCallID       string          `json:"tool_call_id,omitzero"`
	ToolResultError  bool            `json:"is_error,omitzero"`
	ToolCalls        []ChatToolCall  `json:"tool_calls,omitempty"`
}

// ChatMediaType is the kind of a chat message's media part.
type ChatMediaType string

const (
	// ChatMediaImage is a picture.
	ChatMediaImage ChatMediaType = "image"
	// ChatMediaAudio is a sound.
	ChatMediaAudio ChatMediaType = "audio"
	// ChatMediaVideo is a clip.
	ChatMediaVideo ChatMediaType = "video"
)

// ChatMediaPart is one media input of a chat message: its kind, its encoded data and format, the offset in the text it
// sits at, and a clip's frame rate.
type ChatMediaPart struct {
	Type       ChatMediaType
	Data       string
	Format     string
	TextOffset int
	FPS        float64
}

// ChatToolType is the kind of a tool a chat declares or calls.
type ChatToolType string

// ChatToolTypeFunction is a function tool, the one kind a chat carries.
const ChatToolTypeFunction ChatToolType = "function"

// ChatToolCall is a tool call an assistant turn makes: its id, kind and function.
type ChatToolCall struct {
	ID       string           `json:"id,omitzero"`
	Type     ChatToolType     `json:"type"`
	Function ChatToolFunction `json:"function"`
}

// ChatToolFunction is the function a tool call names and its arguments, as JSON text.
type ChatToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ChatTool is a tool a chat declares to the model, kept as its request wrote it (Written).
type ChatTool struct {
	Type     ChatToolType       `json:"type"`
	Function ChatToolDefinition `json:"function"`
	// written is the tool as a request wrote it. A model's template writes a
	// tool out as it finds it, so the order of the request's keys is part of
	// what the model reads, and the fields above, a Go map among them, do not
	// keep it.
	written json.RawMessage
}

// Written is the tool as a request wrote it, nil for a tool built here (FunctionTool): a template hands a model the
// tool in the order its request wrote it.
func (t ChatTool) Written() json.RawMessage { return t.written }

// UnmarshalJSON reads a tool's fields and keeps the tool as the request wrote
// it beside them.
func (t *ChatTool) UnmarshalJSON(data []byte) error {
	var fields struct {
		Type     ChatToolType       `json:"type"`
		Function ChatToolDefinition `json:"function"`
	}
	if err := strictjson.DecodeBytes(data, &fields); err != nil {
		return err
	}
	t.Type, t.Function, t.written = fields.Type, fields.Function, slices.Clone(data)
	return nil
}

// FunctionTool makes a function tool from its name, its description and its
// parameters as a request wrote them, for the protocols that write a tool in
// another shape than chat completions does. The parameters keep the order the
// request gave their keys, which a struct of their fields would lose.
func FunctionTool(name, description string, parameters json.RawMessage) (ChatTool, error) {
	function := struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitzero"`
		Parameters  json.RawMessage `json:"parameters"`
	}{name, description, parameters}
	written, err := json.Marshal(struct {
		Type     ChatToolType `json:"type"`
		Function any          `json:"function"`
	}{ChatToolTypeFunction, function})
	if err != nil {
		return ChatTool{}, err
	}
	var tool ChatTool
	if err := tool.UnmarshalJSON(written); err != nil {
		return ChatTool{}, err
	}
	return tool, nil
}

// ChatToolDefinition is a declared tool's function: its name, description and the JSON schema of its parameters.
type ChatToolDefinition struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Parameters  map[string]any `json:"parameters"`
	// Strict is OpenAI's request that arguments follow the schema exactly; it is accepted and not enforced, as the
	// Responses protocol does, so clients that mark every tool strict reach the model.
	Strict *bool `json:"strict,omitzero"`
}

// ChatFormatOptions are how a chat template renders a conversation: its tools, the generation prompt, thinking and the
// template's other variables.
type ChatFormatOptions struct {
	Tools               []ChatTool
	AddGenerationPrompt bool
	EnableThinking      bool
	// TemplateKwargs carries declared chat-template variables beyond the
	// typed options — preserve_thinking, reasoning_effort — consumed by
	// templates that read them and inert otherwise. Reserved context keys
	// cannot be overridden.
	TemplateKwargs map[string]any
}

// MarshalJSON writes the message as the chat API reads it, its content null where it only calls tools.
func (m ChatMessage) MarshalJSON() ([]byte, error) {
	content := any(m.Content)
	if len(m.ToolCalls) != 0 && m.Content == "" {
		content = nil
	}
	return json.Marshal(struct {
		Role             ChatRole       `json:"role"`
		Content          any            `json:"content"`
		ReasoningContent string         `json:"reasoning_content,omitzero"`
		Name             string         `json:"name,omitzero"`
		ToolCallID       string         `json:"tool_call_id,omitzero"`
		ToolResultError  bool           `json:"is_error,omitzero"`
		ToolCalls        []ChatToolCall `json:"tool_calls,omitempty"`
	}{
		Role:             m.Role,
		Content:          content,
		ReasoningContent: m.ReasoningContent,
		Name:             m.Name,
		ToolCallID:       m.ToolCallID,
		ToolResultError:  m.ToolResultError,
		ToolCalls:        m.ToolCalls,
	})
}

// UnmarshalJSON reads a message whose content is a string, null or the supported OpenAI parts.
func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	var wire struct {
		Role             ChatRole        `json:"role"`
		Content          json.RawMessage `json:"content"`
		ReasoningContent string          `json:"reasoning_content"`
		Name             string          `json:"name"`
		ToolCallID       string          `json:"tool_call_id"`
		ToolResultError  bool            `json:"is_error"`
		ToolCalls        json.RawMessage `json:"tool_calls"`
	}
	if err := strictjson.DecodeBytes(data, &wire); err != nil {
		return err
	}
	if len(wire.Content) == 0 && len(wire.ToolCalls) == 0 {
		return errors.New("inference: chat message content or tool_calls is required")
	}
	var content string
	var media []ChatMediaPart
	if strictjson.HasValue(wire.Content) {
		if err := json.Unmarshal(wire.Content, &content); err != nil {
			var rawParts []json.RawMessage
			if err := json.Unmarshal(wire.Content, &rawParts); err != nil {
				return errors.New("inference: chat message content must be a string, null, or content-part array")
			}
			var joined strings.Builder
			for index, raw := range rawParts {
				var kind struct {
					Type string `json:"type"`
				}
				if err := json.Unmarshal(raw, &kind); err != nil {
					return fmt.Errorf("inference: chat content part %d: %w", index, err)
				}
				switch kind.Type {
				case "text", "input_text", "output_text":
					var part struct {
						Type string `json:"type"`
						Text string `json:"text"`
					}
					if err := strictjson.DecodeBytes(raw, &part); err != nil {
						return fmt.Errorf("inference: chat content part %d: %w", index, err)
					}
					joined.WriteString(part.Text)
				case "image_url":
					var part struct {
						Type     string `json:"type"`
						ImageURL struct {
							URL    string `json:"url"`
							Detail string `json:"detail,omitzero"`
						} `json:"image_url"`
					}
					if err := strictjson.DecodeBytes(raw, &part); err != nil {
						return fmt.Errorf("inference: chat content part %d: %w", index, err)
					}
					if part.ImageURL.URL == "" {
						return fmt.Errorf("inference: chat content part %d image_url.url is required", index)
					}
					media = append(media, ChatMediaPart{
						Type: ChatMediaImage, Data: part.ImageURL.URL, TextOffset: joined.Len(),
					})
				case "input_audio":
					var part struct {
						Type       string `json:"type"`
						InputAudio struct {
							Data   string `json:"data"`
							URL    string `json:"url"`
							Format string `json:"format"`
						} `json:"input_audio"`
					}
					if err := strictjson.DecodeBytes(raw, &part); err != nil {
						return fmt.Errorf("inference: chat content part %d: %w", index, err)
					}
					if (part.InputAudio.Data == "") == (part.InputAudio.URL == "") {
						return fmt.Errorf("inference: chat content part %d input_audio requires exactly one of data or url", index)
					}
					if part.InputAudio.Data != "" && part.InputAudio.Format == "" {
						return fmt.Errorf("inference: chat content part %d input_audio data requires format", index)
					}
					source := part.InputAudio.Data
					if source == "" {
						source = part.InputAudio.URL
					}
					media = append(media, ChatMediaPart{
						Type: ChatMediaAudio, Data: source,
						Format: part.InputAudio.Format, TextOffset: joined.Len(),
					})
				case "input_video":
					var part struct {
						Type       string `json:"type"`
						InputVideo struct {
							Data string  `json:"data"`
							URL  string  `json:"url"`
							FPS  float64 `json:"fps,omitzero"`
						} `json:"input_video"`
					}
					if err := strictjson.DecodeBytes(raw, &part); err != nil {
						return fmt.Errorf("inference: chat content part %d: %w", index, err)
					}
					if (part.InputVideo.Data == "") == (part.InputVideo.URL == "") {
						return fmt.Errorf("inference: chat content part %d input_video requires exactly one of data or url", index)
					}
					source := part.InputVideo.Data
					if source == "" {
						source = part.InputVideo.URL
					}
					media = append(media, ChatMediaPart{
						Type: ChatMediaVideo, Data: source, FPS: part.InputVideo.FPS, TextOffset: joined.Len(),
					})
				default:
					return fmt.Errorf(
						"inference: chat content part %d has unsupported type %q",
						index,
						kind.Type,
					)
				}
			}
			content = joined.String()
		}
	}
	var toolCalls []ChatToolCall
	if strictjson.HasValue(wire.ToolCalls) {
		if err := json.Unmarshal(wire.ToolCalls, &toolCalls); err != nil {
			return fmt.Errorf("inference: invalid chat tool_calls: %w", err)
		}
		if len(toolCalls) == 0 {
			return errors.New("inference: chat tool_calls must not be empty")
		}
		for index := range toolCalls {
			if err := ValidateChatToolCall(toolCalls[index]); err != nil {
				return fmt.Errorf("inference: chat tool_call %d: %w", index, err)
			}
		}
	}
	m.ReasoningClosed = false
	m.Role = wire.Role
	m.Content = content
	m.Media = media
	m.ReasoningContent = wire.ReasoningContent
	m.Name = wire.Name
	m.ToolCallID = wire.ToolCallID
	m.ToolResultError = wire.ToolResultError
	m.ToolCalls = toolCalls
	return nil
}

// UnmarshalJSON reads a tool call's function, its arguments a JSON string or a JSON value kept as text.
func (f *ChatToolFunction) UnmarshalJSON(data []byte) error {
	var wire struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	}
	if err := strictjson.DecodeBytes(data, &wire); err != nil {
		return err
	}
	if wire.Name == "" {
		return errors.New("function name is required")
	}
	if len(wire.Arguments) == 0 {
		return errors.New("function arguments are required")
	}
	var arguments string
	if err := json.Unmarshal(wire.Arguments, &arguments); err != nil {
		if !json.Valid(wire.Arguments) {
			return errors.New("function arguments must be a JSON string or value")
		}
		arguments = string(wire.Arguments)
	}
	f.Name = wire.Name
	f.Arguments = arguments
	return nil
}

// ValidateChatToolCall refuses a tool call that is not a function's or lacks its name or arguments.
func ValidateChatToolCall(call ChatToolCall) error {
	if call.Type != ChatToolTypeFunction {
		return fmt.Errorf("unsupported type %q", call.Type)
	}
	if call.Function.Name == "" {
		return errors.New("function name is required")
	}
	if call.Function.Arguments == "" {
		return errors.New("function arguments are required")
	}
	return nil
}

// ValidateChatTool refuses a declared tool that is not a function or lacks its name or parameters.
func ValidateChatTool(tool ChatTool) error {
	if tool.Type != ChatToolTypeFunction {
		return fmt.Errorf("unsupported type %q", tool.Type)
	}
	if tool.Function.Name == "" {
		return errors.New("function name is required")
	}
	if tool.Function.Parameters == nil {
		return errors.New("function parameters are required")
	}
	return nil
}

// ChatFormatter renders plain turns, including on relays without template options.
type ChatFormatter interface {
	FormatChat([]ChatMessage) (string, error)
}

type ChatOutputParser interface {
	ParseChatOutput(string, []ChatTool) (ChatMessage, error)
}

type ChatToolGrammarProvider interface {
	ChatToolGrammar(tools []ChatTool, required, enableThinking, parallelToolCalls bool) (source, root string, triggerPatterns []string, err error)
}

// ChatTemplate renders a conversation through a model's chat template: a loaded runner, or a reader of the template
// its file carries.
type ChatTemplate interface {
	FormatChatWithOptions([]ChatMessage, ChatFormatOptions) (string, error)
}

// FormatUserTurn renders prompt as one user turn with the model's turn opened, thinking switched on or off where the
// template offers the switch.
func FormatUserTurn(template ChatTemplate, prompt string, thinking bool) (string, error) {
	return template.FormatChatWithOptions(
		[]ChatMessage{{Role: ChatRoleUser, Content: prompt}},
		ChatFormatOptions{AddGenerationPrompt: true, EnableThinking: thinking},
	)
}
