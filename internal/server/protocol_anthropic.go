package server

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"overgo/internal/modelapi"
	"overgo/internal/strictjson"
)

type anthropicTokenCountRequest struct {
	Model         string          `json:"model"`
	System        json.RawMessage `json:"system"`
	Messages      json.RawMessage `json:"messages"`
	MaxTokens     *int            `json:"max_tokens"`
	Temperature   *float32        `json:"temperature"`
	TopP          *float32        `json:"top_p"`
	TopK          *int            `json:"top_k"`
	StopSequences []string        `json:"stop_sequences"`
	Stream        bool            `json:"stream"`
	Tools         json.RawMessage `json:"tools"`
	ToolChoice    json.RawMessage `json:"tool_choice"`
	Thinking      json.RawMessage `json:"thinking"`
	Metadata      json.RawMessage `json:"metadata"`
}

type anthropicContentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitzero"`
	Thinking  string          `json:"thinking,omitzero"`
	Signature string          `json:"signature,omitzero"`
	ID        string          `json:"id,omitzero"`
	Name      string          `json:"name,omitzero"`
	Input     json.RawMessage `json:"input,omitempty"`
}

type anthropicUsage struct {
	CacheReadInputTokens int `json:"cache_read_input_tokens"`
	InputTokens          int `json:"input_tokens"`
	OutputTokens         int `json:"output_tokens"`
}

type anthropicResponse struct {
	ID           string                  `json:"id"`
	Type         string                  `json:"type"`
	Role         modelapi.ChatRole       `json:"role"`
	Content      []anthropicContentBlock `json:"content"`
	Model        string                  `json:"model"`
	StopReason   string                  `json:"stop_reason"`
	StopSequence *string                 `json:"stop_sequence"`
	Usage        anthropicUsage          `json:"usage"`
}

func (h *Handler) anthropicMessages(response http.ResponseWriter, request *http.Request) {
	if !h.requireChatFormatter(response) {
		return
	}
	var body struct {
		anthropicTokenCountRequest
		requestOptions
	}
	if !h.decodeProtocolJSON(response, request, &body, func() string { return body.Model }) {
		return
	}
	maxTokens, err := boundedProtocolTokens(
		body.MaxTokens, 0, h.config.MaxTokens, "max_tokens", true,
	)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	turn, ok := h.anthropicChatTurn(response, request, body.anthropicTokenCountRequest)
	if !ok {
		return
	}
	thinkingEnabled, toolSelection := turn.budget > 0, turn.tools
	parserFeature := ""
	if thinkingEnabled {
		parserFeature = "thinking"
	} else if len(toolSelection.active) != 0 {
		parserFeature = "tool-call"
	}
	var parser chatOutputParse
	if parserFeature != "" {
		parser, ok = h.requireChatOutputParser(response, parserFeature)
		if !ok {
			return
		}
	}
	normalized, err := h.normalizeChatPrompt(
		request.Context(), turn.chat, toolSelection.prompt, true,
	)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	samplingParams := samplingParameters{requestOptions: body.requestOptions,
		Temperature: body.Temperature,
		TopP:        body.TopP,
		TopK:        body.TopK,
	}
	if !h.configureChatToolGrammar(
		response,
		&samplingParams,
		toolSelection.active,
		toolSelection.required,
		false,
		toolSelection.parallel,
		normalized,
	) {
		return
	}
	plan, ok := h.prepareProtocolGenerationPlan(
		response, request, normalized, samplingParams, maxTokens, body.StopSequences,
	)
	if !ok {
		return
	}
	defer plan.release()
	if thinkingEnabled {
		generator, ok := plan.session.Model().Generator.(interface {
			ValidateReasoningBudget(modelapi.GenerateOptions) error
		})
		if !ok {
			writeInvalidRequestMessage(response, "this generator cannot enforce a thinking budget")
			return
		}
		plan.reasoningBudget = turn.budget
		if err := generator.ValidateReasoningBudget(plan.generationOptions(plan.sampler)); err != nil {
			writeInvalidRequest(response, err)
			return
		}
	}
	messageID := "msg_" + strconv.FormatUint(h.nextID.Add(1), identifierRadix)
	if body.Stream {
		h.streamAnthropicMessages(
			response,
			request,
			plan,
			messageID,
			toolSelection.active,
			thinkingEnabled,
			parser,
		)
		return
	}
	result, err := plan.run(nil)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	pump := result.pump
	message := modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, Content: pump.text()}
	if len(toolSelection.active) != 0 || thinkingEnabled {
		message, err = parser(
			pump.text(),
			toolSelection.active,
		)
		message, err = result.parsed(plan.maxTokens, message, err)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		if thinkingEnabled && message.ReasoningContent == "" {
			writeGenerationError(response, errors.New("model output omitted required thinking content"))
			return
		}
	}
	h.issueToolCalls(message.ToolCalls, anthropicCallIdentity(messageID))
	content, err := h.anthropicBlocks(message, "")
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	stopReason, stopSequence := anthropicStop(result.end(maxTokens, message), pump)
	writeJSON(response, http.StatusOK, anthropicResponse{
		ID:           messageID,
		Type:         "message",
		Role:         modelapi.ChatRoleAssistant,
		Content:      content,
		Model:        h.config.ModelID,
		StopReason:   stopReason,
		StopSequence: stopSequence,
		Usage: anthropicUsage{
			InputTokens:          result.promptTokens() - result.cachedTokens(),
			CacheReadInputTokens: result.cachedTokens(),
			OutputTokens:         result.completionTokens(),
		},
	})
}

// anthropicStop names a turn's end as a message's stop reason, with the
// matched sequence when a requested stop sequence ended it.
func anthropicStop(end turnEnd, pump *generationPump) (string, *string) {
	switch end {
	case turnCalledTools:
		return "tool_use", nil
	case turnStopped:
		sequence := pump.stoppingWord()
		return "stop_sequence", &sequence
	case turnLimited:
		return "max_tokens", nil
	}
	return "end_turn", nil
}

func (h *Handler) streamAnthropicMessages(
	response http.ResponseWriter,
	request *http.Request,
	plan *protocolGenerationPlan,
	messageID string,
	tools []modelapi.ChatTool,
	thinkingEnabled bool,
	parser chatOutputParse,
) {
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSSEEmitter(request.Context(), response, flusher)
	writeEvent := stream.named
	messageStarted := false
	startMessage := func() {
		if messageStarted {
			return
		}
		messageStarted = true
		writeEvent("message_start", anthropicStreamEvent{
			Type: "message_start",
			Message: anthropicMessageStart{
				ID: messageID, Type: "message", Role: modelapi.ChatRoleAssistant, Content: []any{},
				Model: h.config.ModelID, StopReason: nil, StopSequence: nil,
				Usage: anthropicUsage{
					InputTokens:          len(plan.prompt.TokenIDs) - plan.evaluation.Cached,
					CacheReadInputTokens: plan.evaluation.Cached,
				},
			},
		})
	}
	textStarted := false
	textStopped := false
	toolStream, streamErr := newToolDeltaStream(h.host, tools)
	if streamErr != nil {
		emitNamedGenerationError(writeEvent, "error", streamErr)
		return
	}
	emitText := func(piece string) error {
		if piece == "" {
			return stream.stopped()
		}
		if !textStarted {
			writeEvent("content_block_start", anthropicStreamEvent{
				Type: "content_block_start", Index: new(firstEventIndex),
				ContentBlock: anthropicContentBlockStart{Type: "text", Text: new("")},
			})
			textStarted = true
		}
		writeEvent("content_block_delta", anthropicStreamEvent{
			Type: "content_block_delta", Index: new(firstEventIndex),
			Delta: anthropicContentDelta{Type: "text_delta", Text: new(piece)},
		})
		return stream.stopped()
	}
	emitToolPiece := func(piece string) error {
		identity := anthropicCallIdentity(messageID)
		return toolStream.route(piece, toolDeltaSink{
			Content: emitText,
			Tool: func(delta modelapi.ChatToolCallDelta) error {
				if delta.Started && textStarted && !textStopped {
					writeEvent("content_block_stop", anthropicStreamEvent{
						Type: "content_block_stop", Index: new(firstEventIndex),
					})
					textStopped = true
				}
				blockIndex := delta.Index
				if textStarted {
					blockIndex++
				}
				if delta.Started {
					writeEvent("content_block_start", anthropicStreamEvent{
						Type: "content_block_start", Index: new(blockIndex),
						ContentBlock: anthropicContentBlockStart{
							Type: "tool_use", ID: identity(delta.Index),
							Name: delta.Name, Input: new(map[string]any{}),
						},
					})
				}
				if delta.Arguments != "" {
					writeEvent("content_block_delta", anthropicStreamEvent{
						Type: "content_block_delta", Index: new(blockIndex),
						Delta: anthropicContentDelta{
							Type: "input_json_delta", PartialJSON: new(delta.Arguments),
						},
					})
				}
				return stream.stopped()
			},
		})
	}
	emitCompletedBlock := func(index int, block anthropicContentBlock) error {
		switch block.Type {
		case "thinking":
			writeEvent("content_block_start", anthropicStreamEvent{
				Type: "content_block_start", Index: new(index),
				ContentBlock: anthropicContentBlockStart{
					Type: "thinking", Thinking: new(""), Signature: new(""),
				},
			})
			if block.Thinking != "" {
				writeEvent("content_block_delta", anthropicStreamEvent{
					Type: "content_block_delta", Index: new(index),
					Delta: anthropicContentDelta{Type: "thinking_delta", Thinking: new(block.Thinking)},
				})
			}
			writeEvent("content_block_delta", anthropicStreamEvent{
				Type: "content_block_delta", Index: new(index),
				Delta: anthropicContentDelta{Type: "signature_delta", Signature: new(block.Signature)},
			})
		case "text":
			writeEvent("content_block_start", anthropicStreamEvent{
				Type: "content_block_start", Index: new(index),
				ContentBlock: anthropicContentBlockStart{Type: "text", Text: new("")},
			})
			if block.Text != "" {
				writeEvent("content_block_delta", anthropicStreamEvent{
					Type: "content_block_delta", Index: new(index),
					Delta: anthropicContentDelta{Type: "text_delta", Text: new(block.Text)},
				})
			}
		default:
			return fmt.Errorf("unsupported completed Anthropic block %q", block.Type)
		}
		writeEvent("content_block_stop", anthropicStreamEvent{
			Type: "content_block_stop", Index: new(index),
		})
		return nil
	}
	result, err := plan.run(
		func(piece string) error {
			startMessage()
			if thinkingEnabled {
				return cmp.Or(request.Context().Err(), stream.stopped())
			}
			if len(tools) != 0 {
				if streamErr := emitToolPiece(piece); streamErr != nil {
					return streamErr
				}
				return cmp.Or(request.Context().Err(), stream.stopped())
			}
			return emitText(piece)
		},
	)
	if err != nil {
		emitNamedGenerationError(writeEvent, "error", err)
		return
	}
	startMessage()
	pump := result.pump
	// finished: the parsed turn, whose tool calls end it as calls.
	var finished modelapi.ChatMessage
	if thinkingEnabled {
		message, parseErr := parser(pump.text(), nil)
		if parseErr != nil || message.ReasoningContent == "" {
			if parseErr == nil {
				parseErr = errors.New("model output omitted required thinking content")
			}
			emitNamedGenerationError(writeEvent, "error", parseErr)
			return
		}
		blocks, blockErr := h.anthropicBlocks(message, "")
		if blockErr != nil {
			emitNamedGenerationError(writeEvent, "error", blockErr)
			return
		}
		for index, block := range blocks {
			if blockErr := emitCompletedBlock(index, block); blockErr != nil {
				emitNamedGenerationError(writeEvent, "error", blockErr)
				return
			}
		}
		textStarted = true
		textStopped = true
	} else if len(tools) != 0 {
		message, parseErr := toolStream.parse(parser, tools)
		message, parseErr = result.parsed(plan.maxTokens, message, parseErr)
		if parseErr != nil {
			emitNamedGenerationError(writeEvent, "error", parseErr)
			return
		}
		h.issueToolCalls(message.ToolCalls, anthropicCallIdentity(messageID))
		blocks, blockErr := h.anthropicBlocks(message, "")
		if blockErr != nil {
			emitNamedGenerationError(writeEvent, "error", blockErr)
			return
		}
		// A truncated call already opened a block, but was never issued.
		if toolStream.started {
			for i := range toolStream.names {
				if !toolStream.streamed(i) {
					continue
				}
				index := i
				if textStarted {
					index++
				}
				writeEvent("content_block_stop", anthropicStreamEvent{Type: "content_block_stop", Index: new(index)})
			}
			blocks = nil
		}
		for index, block := range blocks {
			startBlock := anthropicContentBlockStart{Type: block.Type}
			if block.Type == "text" {
				startBlock.Text = new("")
			} else {
				startBlock.ID = block.ID
				startBlock.Name = block.Name
				startBlock.Input = new(map[string]any{})
			}
			writeEvent("content_block_start", anthropicStreamEvent{
				Type: "content_block_start", Index: new(index), ContentBlock: startBlock,
			})
			var delta anthropicContentDelta
			if block.Type == "text" {
				delta = anthropicContentDelta{Type: "text_delta", Text: new(block.Text)}
			} else {
				delta = anthropicContentDelta{
					Type: "input_json_delta", PartialJSON: new(string(block.Input)),
				}
			}
			writeEvent("content_block_delta", anthropicStreamEvent{
				Type: "content_block_delta", Index: new(index), Delta: delta,
			})
			writeEvent("content_block_stop", anthropicStreamEvent{
				Type: "content_block_stop", Index: new(index),
			})
		}
		finished = message
	} else if textStarted && !textStopped {
		writeEvent("content_block_stop", anthropicStreamEvent{
			Type: "content_block_stop", Index: new(firstEventIndex),
		})
	}
	stopReason, sequence := anthropicStop(result.end(plan.maxTokens, finished), pump)
	var stopSequence any
	if sequence != nil {
		stopSequence = *sequence
	}
	writeEvent("message_delta", anthropicStreamEvent{
		Type:  "message_delta",
		Delta: anthropicMessageDelta{StopReason: stopReason, StopSequence: stopSequence},
		Usage: anthropicOutputUsage{OutputTokens: result.completionTokens()},
	})
	writeEvent("message_stop", anthropicStreamEvent{Type: "message_stop"})
}

func (h *Handler) anthropicInputTokens(response http.ResponseWriter, request *http.Request) {
	countTurn(h, response, request, false, h.anthropicChatTurn)
}

// model is the model the body asks for.
func (body anthropicTokenCountRequest) model() string { return body.Model }

// anthropicThinkingWithTools refuses a turn that asks for signed thinking and tools together.
const anthropicThinkingWithTools = "local Anthropic thinking cannot be combined with tools; interleaved signed thinking is unavailable"

// anthropicTurn is the chat turn an Anthropic body asks for: its thinking,
// its tools and its messages as a chat request.
type anthropicTurn struct {
	countedTurn
	budget int
}

// anthropicChatTurn builds the turn a messages body and its token count
// share, so a count measures the prompt its turn generates from; a refusal
// is written and answers false.
func (h *Handler) anthropicChatTurn(response http.ResponseWriter, request *http.Request, body anthropicTokenCountRequest) (anthropicTurn, bool) {
	budget, err := validateAnthropicThinking(body.Thinking, body.MaxTokens)
	if err != nil {
		writeInvalidRequest(response, err)
		return anthropicTurn{}, false
	}
	tools, err := selectAnthropicTools(body.Tools, body.ToolChoice)
	if err != nil {
		writeInvalidRequest(response, err)
		return anthropicTurn{}, false
	}
	if budget > 0 && len(tools.active) != 0 {
		writeInvalidRequestMessage(response, anthropicThinkingWithTools)
		return anthropicTurn{}, false
	}
	messages, err := h.parseAnthropicMessages(request.Context(), body.System, body.Messages)
	if err != nil {
		writeInvalidRequest(response, err)
		return anthropicTurn{}, false
	}
	chat := chatCompletionRequest{
		Messages: messages, Tools: tools.active,
		TemplateKwargs: map[string]any{templateThinkingKwarg: budget > 0},
	}
	return anthropicTurn{countedTurn: countedTurn{chat: chat, tools: tools}, budget: budget}, true
}

func (h *Handler) parseAnthropicMessages(
	ctx context.Context,
	rawSystem, rawMessages json.RawMessage,
) ([]modelapi.ChatMessage, error) {
	var messages []modelapi.ChatMessage
	if strictjson.HasValue(rawSystem) {
		system, err := parseAnthropicContent(rawSystem, "system")
		if err != nil {
			return nil, err
		}
		messages = append(messages, modelapi.ChatMessage{Role: modelapi.ChatRoleSystem, Content: system})
	}
	if len(rawMessages) == 0 {
		return nil, errors.New("messages is required")
	}
	var items []json.RawMessage
	if err := json.Unmarshal(rawMessages, &items); err != nil {
		return nil, errors.New("messages must be an array")
	}
	if len(items) == 0 {
		return nil, errors.New("messages must not be empty")
	}
	if len(items) > 1024 {
		return nil, errors.New("message count exceeds 1024")
	}
	for index, raw := range items {
		var item struct {
			Role    modelapi.ChatRole `json:"role"`
			Content json.RawMessage   `json:"content"`
		}
		if err := strictjson.DecodeBytes(raw, &item); err != nil {
			return nil, fmt.Errorf("message %d: %w", index, err)
		}
		if item.Role != modelapi.ChatRoleUser && item.Role != modelapi.ChatRoleAssistant {
			return nil, fmt.Errorf("message %d has unsupported role %q", index, item.Role)
		}
		parsed, err := h.parseAnthropicMessage(
			ctx,
			item.Role,
			item.Content,
			fmt.Sprintf("message %d", index),
		)
		if err != nil {
			return nil, err
		}
		messages = append(messages, parsed...)
	}
	return messages, nil
}

func parseAnthropicContent(raw json.RawMessage, label string) (string, error) {
	text, isText, err := strictjson.String(raw)
	if err != nil {
		return "", fmt.Errorf("%s content: %w", label, err)
	}
	if isText {
		return text, nil
	}
	var blocks []json.RawMessage
	if err := json.Unmarshal(raw, &blocks); err != nil {
		return "", fmt.Errorf("%s content must be a string or text-block array", label)
	}
	var result strings.Builder
	for index, rawBlock := range blocks {
		var block struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if err := strictjson.DecodeBytes(rawBlock, &block); err != nil {
			return "", fmt.Errorf("%s block %d: %w", label, index, err)
		}
		if block.Type != "text" {
			return "", fmt.Errorf("%s block %d has unsupported type %q", label, index, block.Type)
		}
		result.WriteString(block.Text)
	}
	return result.String(), nil
}

// anthropicCallIdentity names a message's unnamed tool uses by the message and the call's position.
func anthropicCallIdentity(messageID string) func(int) string {
	prefix := "toolu_" + strings.TrimPrefix(messageID, "msg_")
	return func(index int) string { return fmt.Sprintf("%s_%d", prefix, index) }
}
