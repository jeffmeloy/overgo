package server

import (
	"cmp"
	"context"
	"slices"

	"encoding/json"

	"errors"

	"fmt"

	"overgo/internal/media"
	"overgo/internal/modelapi"
	"overgo/internal/strictjson"

	"net/http"

	"strconv"

	"strings"

	"time"
)

type chatCompletionRequest struct {
	Model          string                 `json:"model"`
	Messages       []modelapi.ChatMessage `json:"messages"`
	Tools          []modelapi.ChatTool    `json:"tools"`
	ToolChoice     json.RawMessage        `json:"tool_choice"`
	ParallelTools  *bool                  `json:"parallel_tool_calls"`
	AddPrompt      *bool                  `json:"add_generation_prompt"`
	TemplateKwargs map[string]any         `json:"chat_template_kwargs"`
	MaxTokens      *int                   `json:"max_tokens"`
	// MaxCompletionTokens is OpenAI's newer name for max_tokens; a request may give either, or both when they agree.
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	UseRemainingContext bool            `json:"use_remaining_context"`
	Stop                json.RawMessage `json:"stop"`
	N                   int             `json:"n"`
	JSONSchema          json.RawMessage `json:"json_schema"`
	ResponseFormat      json.RawMessage `json:"response_format"`
	samplingParameters
	Stream        bool               `json:"stream"`
	StreamOptions *chatStreamOptions `json:"stream_options"`
	Logprobs      bool               `json:"logprobs"`
	TopLogprobs   *int               `json:"top_logprobs"`
}

type chatStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

func chatMediaCount(messages []modelapi.ChatMessage) int {
	count := 0
	for index := range messages {
		count += len(messages[index].Media)
	}
	return count
}

func (h *Handler) parseChatSingleMultimodalPrompt(
	ctx context.Context,
	body chatCompletionRequest,
) (nativePrompt, error) {
	if body.N > 1 { // zero is the default single choice
		return nativePrompt{}, errors.New("multimodal chat requires n=1")
	}
	if len(body.Messages) != 1 ||
		body.Messages[0].Role != modelapi.ChatRoleUser ||
		len(body.Messages[0].Media) == 0 || len(body.Messages[0].Media) > media.MaxPromptItems {
		return nativePrompt{}, fmt.Errorf("multimodal chat requires one user message with 1 to %d media items", media.MaxPromptItems)
	}
	if len(body.Tools) != 0 || strictjson.HasValue(body.ToolChoice) || body.ParallelTools != nil {
		return nativePrompt{}, errors.New("multimodal chat cannot use tools")
	}
	if body.AddPrompt != nil && !*body.AddPrompt {
		return nativePrompt{}, errors.New("multimodal chat requires add_generation_prompt")
	}
	// The mode is attached where every chat prompt is normalized (normalizeChatPrompt); this path takes no other
	// template options.
	if _, extras, err := chatTemplateKwargs(body.TemplateKwargs); err != nil {
		return nativePrompt{}, err
	} else if len(extras) != 0 {
		return nativePrompt{}, errors.New("chat_template_kwargs beyond enable_thinking are unsupported for this request")
	}
	message := body.Messages[0]
	if message.Name != "" || message.ReasoningContent != "" ||
		message.ToolCallID != "" || message.ToolResultError ||
		len(message.ToolCalls) != 0 {
		return nativePrompt{}, errors.New("multimodal chat user message contains unsupported fields")
	}
	segments := make([]string, len(message.Media)+1)
	cursor := 0
	for index, media := range message.Media {
		if media.TextOffset < cursor || media.TextOffset > len(message.Content) {
			return nativePrompt{}, errors.New("multimodal chat media offsets are invalid")
		}
		segments[index] = message.Content[cursor:media.TextOffset]
		cursor = media.TextOffset
	}
	segments[len(segments)-1] = message.Content[cursor:]
	prompt := nativePrompt{
		Text:        message.Content,
		Response:    message.Content,
		BeforeMedia: segments[0],
		AfterMedia:  segments[1],
		MediaText:   segments,
	}
	if len(message.Media) > 1 {
		prompt.Images = make([][]byte, len(message.Media))
		for index, media := range message.Media {
			if media.Type != modelapi.ChatMediaImage {
				return nativePrompt{}, errors.New("multiple media items must all be images")
			}
			if h.config.ImageProjector == nil {
				return nativePrompt{}, errors.New("multiple images require a multi-image projector")
			}
			decoded, err := h.resolveImageData(ctx, media.Data)
			if err != nil {
				return nativePrompt{}, err
			}
			prompt.Images[index] = decoded
		}
		if err := validateMultimodalImages(prompt.Images); err != nil {
			return nativePrompt{}, err
		}
		prompt.Image = prompt.Images[0]
		return prompt, nil
	}
	media := message.Media[0]
	switch media.Type {
	case modelapi.ChatMediaImage:
		if h.config.ImageProjector == nil && h.config.Qwen3VLProjector == nil {
			return nativePrompt{}, errors.New("image data provided, but the server has no image projector")
		}
		decoded, err := h.resolveImageData(ctx, media.Data)
		if err != nil {
			return nativePrompt{}, err
		}
		prompt.Image = decoded
		prompt.Images = [][]byte{decoded}
		if err := validateMultimodalImages(prompt.Images); err != nil {
			return nativePrompt{}, err
		}
	case modelapi.ChatMediaAudio:
		if h.config.AudioProjector == nil {
			return nativePrompt{}, errors.New("audio data provided, but the server has no audio projector")
		}
		decoded, _, err := h.resolveAudioData(ctx, media.Data, media.Format)
		if err != nil {
			return nativePrompt{}, err
		}
		prompt.Audio = decoded
	case modelapi.ChatMediaVideo:
		if h.config.ImageProjector == nil || !h.config.ImageProjector.Capabilities().Video {
			return nativePrompt{}, errors.New("video data provided, but the server has no video projector")
		}
		decoded, err := h.resolveVideoData(ctx, media.Data)
		if err != nil {
			return nativePrompt{}, err
		}
		prompt.Video = decoded
		prompt.VideoFPS = media.FPS
	default:
		return nativePrompt{}, fmt.Errorf("unsupported multimodal chat media type %q", media.Type)
	}
	return prompt, nil
}

const chatMediaMarkerPrefix = "<__overgo_media_"

// templateThinkingKwarg is the chat template switch every protocol sets to
// turn the model's thinking on or off.
const templateThinkingKwarg = "enable_thinking"

func (h *Handler) parseChatMultimodalPrompt(
	ctx context.Context,
	body chatCompletionRequest,
	promptTools []modelapi.ChatTool,
) (nativePrompt, error) {
	hasToolConfig := len(body.Tools) != 0 || strictjson.HasValue(body.ToolChoice) || body.ParallelTools != nil
	if len(body.Messages) == 1 && chatSingleMediaCompatible(body.Messages[0].Media) &&
		!hasToolConfig && len(promptTools) == 0 {
		return h.parseChatSingleMultimodalPrompt(ctx, body)
	}
	if body.N > 1 { // zero is the default single choice
		return nativePrompt{}, errors.New("multimodal chat requires n=1")
	}
	mediaCount := chatMediaCount(body.Messages)
	if len(body.Messages) == 0 || mediaCount == 0 || mediaCount > media.MaxPromptItems {
		return nativePrompt{}, fmt.Errorf("multimodal chat requires 1 to %d media items", media.MaxPromptItems)
	}
	if body.AddPrompt != nil && !*body.AddPrompt {
		return nativePrompt{}, errors.New("multimodal chat requires add_generation_prompt")
	}
	messages := slices.Clone(body.Messages)
	markers := make([]string, 0, mediaCount)
	images := make([][]byte, 0, mediaCount)
	mediaInputs := make([]nativeMedia, 0, mediaCount)
	hasAudio := false
	totalMediaBytes := 0
	for messageIndex := range messages {
		message := &messages[messageIndex]
		if strings.Contains(message.Content, chatMediaMarkerPrefix) {
			return nativePrompt{}, errors.New("multimodal chat content contains a reserved media marker")
		}
		if len(message.Media) == 0 {
			continue
		}
		if message.Role != modelapi.ChatRoleUser {
			return nativePrompt{}, errors.New("multimodal chat media is only supported in user messages")
		}
		if message.Name != "" || message.ReasoningContent != "" ||
			message.ToolCallID != "" || message.ToolResultError || len(message.ToolCalls) != 0 {
			return nativePrompt{}, errors.New("multimodal chat user message contains unsupported fields")
		}
		var content strings.Builder
		cursor := 0
		for _, media := range message.Media {
			if media.TextOffset < cursor || media.TextOffset > len(message.Content) {
				return nativePrompt{}, errors.New("multimodal chat media offsets are invalid")
			}
			content.WriteString(message.Content[cursor:media.TextOffset])
			marker := fmt.Sprintf("%s%08d__>", chatMediaMarkerPrefix, len(markers))
			content.WriteString(marker)
			markers = append(markers, marker)
			switch media.Type {
			case modelapi.ChatMediaImage:
				if h.config.ImageProjector == nil && h.config.Qwen3VLProjector == nil {
					return nativePrompt{}, errors.New("image data provided, but the server has no image projector")
				}
				decoded, err := h.resolveImageData(ctx, media.Data)
				if err != nil {
					return nativePrompt{}, err
				}
				images = append(images, decoded)
				mediaInputs = append(mediaInputs, nativeMedia{Kind: modelapi.MediaImage, Image: decoded})
				totalMediaBytes += len(decoded)
			case modelapi.ChatMediaAudio:
				if h.config.AudioProjector == nil {
					return nativePrompt{}, errors.New("audio data provided, but the server has no audio projector")
				}
				decoded, mediaBytes, err := h.resolveAudioData(ctx, media.Data, media.Format)
				if err != nil {
					return nativePrompt{}, err
				}
				hasAudio = true
				mediaInputs = append(mediaInputs, nativeMedia{Kind: modelapi.MediaAudio, Audio: decoded})
				totalMediaBytes += mediaBytes
			default:
				return nativePrompt{}, fmt.Errorf("unsupported multimodal chat media type %q", media.Type)
			}
			if totalMediaBytes > maxMediaBytes {
				return nativePrompt{}, errors.New("multimodal media exceeds aggregate byte limit")
			}
			cursor = media.TextOffset
		}
		content.WriteString(message.Content[cursor:])
		message.Content = content.String()
		message.Media = nil
	}
	if err := validateMultimodalImages(images); err != nil {
		return nativePrompt{}, err
	}
	formatted, err := h.host.formatChatRequest(
		messages,
		promptTools,
		body.AddPrompt,
		body.TemplateKwargs,
	)
	if err != nil {
		return nativePrompt{}, err
	}
	segments := make([]string, len(markers)+1)
	remainder := formatted
	for index, marker := range markers {
		before, after, found := strings.Cut(remainder, marker)
		if !found {
			return nativePrompt{}, fmt.Errorf("multimodal chat template dropped media marker %d", index)
		}
		segments[index] = before
		remainder = after
	}
	segments[len(segments)-1] = remainder
	prompt := nativePrompt{
		Text: formatted, Response: formatted, Images: images,
		MediaText: segments, BeforeMedia: segments[0], AfterMedia: segments[1],
		MediaHistory: true,
	}
	if len(images) != 0 {
		prompt.Image = images[0]
	}
	if hasAudio {
		prompt.Image = nil
		prompt.Images = nil
		prompt.Media = mediaInputs
	}
	return prompt, nil
}

func chatSingleMediaCompatible(media []modelapi.ChatMediaPart) bool {
	if len(media) == 1 {
		return true
	}
	for _, item := range media {
		if item.Type != modelapi.ChatMediaImage {
			return false
		}
	}
	return true
}

func (h *Handler) normalizeChatPrompt(
	ctx context.Context,
	body chatCompletionRequest,
	promptTools []modelapi.ChatTool,
	executeTools bool,
) (nativePrompt, error) {
	if executeTools {
		messages, err := h.executePendingTools(ctx, body.Messages)
		if err != nil {
			return nativePrompt{}, err
		}
		body.Messages = messages
	}
	// The prompt carries its mode, so its sampling is the model's for that mode, whatever media its history holds: the
	// media history's prompt carried none and was sampled as thinking (SQA-383).
	thinking, _, err := chatTemplateKwargs(body.TemplateKwargs)
	if err != nil {
		return nativePrompt{}, err
	}
	var prompt nativePrompt
	if chatMediaCount(body.Messages) != 0 {
		prompt, err = h.parseChatMultimodalPrompt(ctx, body, promptTools)
	} else {
		var text string
		text, err = h.host.formatChatRequest(body.Messages, promptTools, body.AddPrompt, body.TemplateKwargs)
		prompt = nativePrompt{Text: text, Response: text}
	}
	if err != nil {
		return nativePrompt{}, err
	}
	prompt.Thinking = &thinking
	return prompt, nil
}

// chatTemplateKwargs admits the declared template variables: the typed
// enable_thinking plus the pass-through keys thinking-family templates
// consume — preserve_thinking and reasoning_effort. Unknown keys refuse.
func chatTemplateKwargs(kwargs map[string]any) (bool, map[string]any, error) {
	enabled := true
	extras := make(map[string]any, len(kwargs))
	for key, value := range kwargs {
		switch key {
		case templateThinkingKwarg:
			var ok bool
			if enabled, ok = value.(bool); !ok {
				return false, nil, errors.New("chat_template_kwargs.enable_thinking must be a boolean")
			}
		case "preserve_thinking":
			preserved, ok := value.(bool)
			if !ok {
				return false, nil, errors.New("chat_template_kwargs.preserve_thinking must be a boolean")
			}
			extras[key] = preserved
		case "reasoning_effort":
			effort, ok := value.(string)
			if !ok || effort != "xhigh" && effort != "high" && effort != "medium" && effort != "low" {
				return false, nil, errors.New("chat_template_kwargs.reasoning_effort must be xhigh, high, medium, or low")
			}
			extras[key] = effort
		default:
			return false, nil, fmt.Errorf(
				"unsupported chat_template_kwargs key %q",
				key,
			)
		}
	}
	return enabled, extras, nil
}

func (h *Handler) chatInputTokens(response http.ResponseWriter, request *http.Request) {
	countTurn(h, response, request, true, h.chatTurn)
}

// chatTurn is the turn a chat completions body asks for: one choice where it names none, and the tools it selects.
func (h *Handler) chatTurn(response http.ResponseWriter, _ *http.Request, body chatCompletionRequest) (countedTurn, bool) {
	if body.N == 0 {
		body.N = 1
	}
	toolSelection, err := selectChatTools(body)
	if err != nil {
		writeInvalidRequest(response, err)
		return countedTurn{}, false
	}
	return countedTurn{chat: body, tools: toolSelection}, true
}

// model is the model the body asks for.
func (body chatCompletionRequest) model() string { return body.Model }

func (h *Handler) chatCompletions(response http.ResponseWriter, request *http.Request) {
	if !h.requireChatFormatter(response) {
		return
	}
	var body chatCompletionRequest
	if !h.decodeProtocolJSON(response, request, &body, func() string { return body.Model }) {
		return
	}
	h.generateChat(response, request, body, true)
}

// Agent calls are executed only through the coordinator. They must
// neither consume pending client tools nor grant a client replay rights.
func (h *Handler) generateChat(response http.ResponseWriter, request *http.Request, body chatCompletionRequest, clientTools bool) {
	logprobs, ok := h.resolveLogprobs(response, body.Logprobs, body.TopLogprobs, maxTopLogprobs)
	if !ok {
		return
	}
	if body.N == 0 {
		body.N = 1
	}
	if body.StreamOptions != nil && !body.Stream {
		writeInvalidRequestMessage(response, "stream_options requires stream=true")
		return
	}
	if body.N < 1 || body.N > maxCompletionChoices {
		writeInvalidRequestMessage(response, fmt.Sprintf("n must be in [1,%d]", maxCompletionChoices))
		return
	}
	toolSelection, err := selectChatTools(body)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	normalizedPrompt, err := h.normalizeChatPrompt(request.Context(), body, toolSelection.prompt, clientTools)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	var parser chatOutputParse
	if len(toolSelection.active) != 0 {
		var ok bool
		parser, ok = h.requireChatOutputParser(response, "tool-call")
		if !ok {
			return
		}
	}
	requestedTokens, tokensField := body.MaxTokens, "max_tokens"
	if body.MaxCompletionTokens != nil {
		if body.MaxTokens != nil && *body.MaxTokens != *body.MaxCompletionTokens {
			writeInvalidRequest(response, errors.New("max_tokens and max_completion_tokens disagree"))
			return
		}
		requestedTokens, tokensField = body.MaxCompletionTokens, "max_completion_tokens"
	}
	if body.UseRemainingContext {
		if requestedTokens != nil {
			writeInvalidRequestMessage(response, "use_remaining_context cannot be combined with an explicit token count")
			return
		}
		normalizedPrompt.remainingContext = true
		requestedTokens = &h.config.MaxTokens
	}
	maxTokens, err := boundedProtocolTokens(
		requestedTokens, h.defaultOutputTokens, h.config.MaxTokens, tokensField, false,
	)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	stops, err := h.parseStopSequences(body.Stop)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	customGrammar := grammarOptionsConfigured(body.samplingParameters)
	if err := prepareStructuredOutput(
		&body.samplingParameters,
		body.JSONSchema,
		body.ResponseFormat,
	); err != nil {
		writeInvalidRequest(response, err)
		return
	}
	thinkingSchema := false
	if !customGrammar && body.Grammar != "" && len(toolSelection.active) == 0 &&
		body.TemplateKwargs[templateThinkingKwarg] == true && h.host.newPromptChatOutputStream != nil {
		output, err := h.host.newPromptChatOutputStream(normalizedPrompt.Text, normalizedPrompt.TokenIDs, nil)
		if err != nil {
			writeInvalidRequest(response, err)
			return
		}
		body.Grammar, body.GrammarRoot, thinkingSchema = modelapi.ChatSchemaGrammar(output, body.Grammar)
	}
	if len(toolSelection.active) != 0 {
		// The tool grammar needs the thinking switch alone; the prompt's formatting carried the other keys, a depth among
		// them, to the template.
		enableThinking, _, err := chatTemplateKwargs(body.TemplateKwargs)
		if err != nil {
			writeInvalidRequest(response, err)
			return
		}
		if !h.configureChatToolGrammar(
			response,
			&body.samplingParameters,
			toolSelection.active,
			toolSelection.required,
			enableThinking,
			!toolSelection.named &&
				(body.ParallelTools == nil || *body.ParallelTools),
			normalizedPrompt,
		) {
			return
		}
	}
	plan, ok := h.prepareProtocolGenerationPlan(
		response, request, normalizedPrompt, body.samplingParameters, maxTokens, stops,
	)
	if !ok {
		return
	}
	defer plan.release()
	plan.logprobs = logprobs
	plan.constrainedContent = !thinkingSchema && len(toolSelection.active) == 0 &&
		(len(body.GrammarChoices) != 0 || body.Grammar != "" && !body.GrammarLazy)
	id := "chatcmpl-" + strconv.FormatUint(h.nextID.Add(1), identifierRadix)
	if body.Stream {
		h.streamChatCompletion(
			response,
			request,
			plan,
			id,
			body.N,
			body.StreamOptions,
			toolSelection.active,
			parser,
		)
		return
	}
	h.completeChat(
		response,
		request,
		plan,
		id,
		body.N,
		toolSelection.active,
		parser,
		clientTools,
	)
}

type chatToolSelection struct {
	prompt   []modelapi.ChatTool
	active   []modelapi.ChatTool
	required bool
	named    bool
	parallel bool
}

func selectChatTools(
	body chatCompletionRequest,
) (chatToolSelection, error) {
	if len(body.Tools) == 0 {
		if strictjson.HasValue(body.ToolChoice) {
			var choice string
			if json.Unmarshal(body.ToolChoice, &choice) != nil ||
				choice != "auto" {
				return chatToolSelection{}, errors.New(
					"tool_choice requires at least one tool",
				)
			}
		}
		if body.ParallelTools != nil {
			return chatToolSelection{}, errors.New(
				"parallel_tool_calls requires at least one tool",
			)
		}
		return chatToolSelection{}, nil
	}
	if grammarOptionsConfigured(body.samplingParameters) {
		return chatToolSelection{}, errors.New(
			"custom grammar options cannot be combined with tools",
		)
	}
	if strictjson.HasValue(body.JSONSchema) ||
		strictjson.HasValue(body.ResponseFormat) {
		return chatToolSelection{}, errors.New(
			"response_format and json_schema cannot be combined with tools",
		)
	}
	selection := chatToolSelection{
		prompt: body.Tools,
		active: body.Tools,
	}
	if strictjson.HasValue(body.ToolChoice) {
		choice, isText, err := strictjson.String(body.ToolChoice)
		if err != nil {
			return chatToolSelection{}, fmt.Errorf("tool_choice: %w", err)
		}
		if isText {
			switch choice {
			case "auto":
			case "none":
				selection.prompt = nil
				selection.active = nil
			case "required":
				selection.required = true
			default:
				return chatToolSelection{}, fmt.Errorf(
					"unsupported tool_choice %q",
					choice,
				)
			}
		} else {
			var named struct {
				Type     string `json:"type"`
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			}
			if err := strictjson.DecodeBytes(body.ToolChoice, &named); err != nil {
				return chatToolSelection{}, errors.New(
					"tool_choice must be auto, none, required, or a named function",
				)
			}
			if named.Type != "function" ||
				named.Function.Name == "" {
				return chatToolSelection{}, errors.New(
					"named tool_choice requires a function name",
				)
			}
			var selected *modelapi.ChatTool
			for index := range body.Tools {
				if body.Tools[index].Function.Name == named.Function.Name {
					selected = &body.Tools[index]
					break
				}
			}
			if selected == nil {
				return chatToolSelection{}, fmt.Errorf(
					"tool_choice references unknown function %q",
					named.Function.Name,
				)
			}
			selection.prompt = []modelapi.ChatTool{*selected}
			selection.active = []modelapi.ChatTool{*selected}
			selection.required = true
			selection.named = true
		}
	}
	if body.ParallelTools != nil &&
		*body.ParallelTools &&
		len(selection.active) == 1 &&
		selection.required &&
		len(body.Tools) > 1 {
		return chatToolSelection{}, errors.New(
			"parallel_tool_calls cannot be used with a named tool_choice",
		)
	}
	if len(selection.active) == 0 && body.ParallelTools != nil {
		return chatToolSelection{}, errors.New(
			"parallel_tool_calls cannot be used with tool_choice none",
		)
	}
	return selection, nil
}

type chatChoice struct {
	Logprobs     *chatLogprobs        `json:"logprobs,omitempty"`
	Index        int                  `json:"index"`
	Message      modelapi.ChatMessage `json:"message"`
	FinishReason string               `json:"finish_reason"`
}

type chatResponse struct {
	ID           string          `json:"id"`
	Object       string          `json:"object"`
	Created      int64           `json:"created"`
	Model        string          `json:"model"`
	Verification string          `json:"verification,omitzero"`
	Choices      []chatChoice    `json:"choices"`
	Usage        completionUsage `json:"usage"`
}

// addChatChoice charges the shared prompt once and each answer once.
func (usage *completionUsage) addChatChoice(index int, result protocolGenerationResult) {
	if index == 0 {
		usage.PromptTokens = result.promptTokens()
		usage.PromptTokenDetails.CachedTokens = result.cachedTokens()
	}
	usage.CompletionTokens += result.completionTokens()
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
}

func (h *Handler) completeChat(
	response http.ResponseWriter,
	request *http.Request,
	plan *protocolGenerationPlan,
	id string,
	n int,
	tools []modelapi.ChatTool,
	parser chatOutputParse,
	clientTools bool,
) {
	choices := make([]chatChoice, 0, n)
	var usage completionUsage
	for choiceIndex := range n {
		channel, err := newPromptChatDeltaStream(plan, tools)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		result, err := plan.runChoice(choiceIndex, nil)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		usage.addChatChoice(choiceIndex, result)
		pump := result.pump
		message := modelapi.ChatMessage{
			Role:    modelapi.ChatRoleAssistant,
			Content: pump.text(),
		}
		if channel != nil || len(tools) != 0 {
			if channel != nil {
				_, err = channel.accept(pump.text())
				if err == nil {
					message, err = channel.parse(parser, tools)
				}
			} else {
				message, err = parser(pump.text(), tools)
			}
			message, err = result.parsed(plan.maxTokens, message, err)
			if err != nil {
				writeGenerationError(response, err)
				return
			}
		}
		probs, err := plan.logprobs.chat(message.Content)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
		if len(message.ToolCalls) != 0 {
			nameToolCalls(message.ToolCalls, chatCallIdentity(id, choiceIndex))
			if clientTools {
				h.issuedCalls.record(message.ToolCalls...)
			}
		}
		choices = append(choices, chatChoice{
			Logprobs:     probs,
			Index:        choiceIndex,
			Message:      message,
			FinishReason: chatFinish(result.end(plan.maxTokens, message)),
		})
	}
	writeJSON(response, http.StatusOK, chatResponse{
		ID:           id,
		Object:       "chat.completion",
		Created:      time.Now().Unix(),
		Model:        h.config.ModelID,
		Verification: string(h.modelState.Verification),
		Choices:      choices,
		Usage:        usage,
	})
}

type chatStreamChoice struct {
	Logprobs     *chatLogprobs   `json:"logprobs,omitempty"`
	Index        int             `json:"index"`
	Delta        chatStreamDelta `json:"delta"`
	FinishReason *string         `json:"finish_reason"`
}

type chatStreamDelta struct {
	Role             modelapi.ChatRole    `json:"role,omitempty"`
	Content          string               `json:"content,omitzero"`
	ReasoningContent string               `json:"reasoning_content,omitzero"`
	ToolCalls        []chatStreamToolCall `json:"tool_calls,omitempty"`
}

type chatStreamToolCall struct {
	Index    int                    `json:"index"`
	ID       string                 `json:"id,omitzero"`
	Type     modelapi.ChatToolType  `json:"type,omitempty"`
	Function chatStreamToolFunction `json:"function"`
}

type chatStreamToolFunction struct {
	Name      string `json:"name,omitzero"`
	Arguments string `json:"arguments,omitzero"`
}

type chatStreamResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []chatStreamChoice `json:"choices"`
	Usage   *completionUsage   `json:"usage,omitempty"`
	Timings *slotStatusTimings `json:"timings,omitempty"`
}

func (h *Handler) streamChatCompletion(
	response http.ResponseWriter,
	request *http.Request,
	plan *protocolGenerationPlan,
	id string,
	n int,
	options *chatStreamOptions,
	tools []modelapi.ChatTool,
	parser chatOutputParse,
) {
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSSEEmitter(request.Context(), response, flusher)
	created := time.Now().Unix()
	include := options != nil && options.IncludeUsage
	var total completionUsage
	var usage *completionUsage
	var timings *slotStatusTimings
	writeChunk := func(index int, delta chatStreamDelta, reason *string, probs *chatLogprobs) {
		chunk := chatStreamResponse{
			ID:      id,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   h.config.ModelID,
			Usage:   usage,
			Timings: timings,
			Choices: []chatStreamChoice{{
				Index:        index,
				Delta:        delta,
				Logprobs:     probs,
				FinishReason: reason,
			}},
		}
		if include {
			// Opted-in clients expect an explicit null until the final
			// summary. Older clients omit usage on intermediate deltas.
			stream.write(struct {
				chatStreamResponse
				Usage *completionUsage `json:"usage"`
			}{chatStreamResponse: chunk})
		} else {
			stream.write(chunk)
		}
	}
	// Each choice is generated while its client is there to read it.
	for choiceIndex := 0; choiceIndex < n && stream.open(); choiceIndex++ {
		usage = nil
		timings = nil
		writeChunk(choiceIndex, chatStreamDelta{Role: modelapi.ChatRoleAssistant}, nil, nil)
		toolStream, err := newPromptChatDeltaStream(plan, tools)
		if err == nil && toolStream == nil {
			toolStream, err = newToolDeltaStream(h.host, tools)
		}
		if err != nil {
			emitGenerationError(stream.write, err)
			break
		}
		emitContent := func(text string) error {
			probs, err := plan.logprobs.chat(text)
			if err != nil {
				return err
			}
			writeChunk(choiceIndex, chatStreamDelta{Content: text}, nil, probs)
			return stream.stopped()
		}
		emitToolPiece := func(piece string) error {
			return toolStream.route(piece, toolDeltaSink{
				Reasoning: func(text string) error {
					writeChunk(choiceIndex, chatStreamDelta{ReasoningContent: text}, nil, nil)
					return stream.stopped()
				},
				Content: emitContent,
				Tool: func(delta modelapi.ChatToolCallDelta) error {
					call := chatStreamToolCall{
						Index: delta.Index,
						Function: chatStreamToolFunction{
							Arguments: delta.Arguments,
						},
					}
					if delta.Started {
						call.ID = chatCallIdentity(id, choiceIndex)(delta.Index)
						call.Type = modelapi.ChatToolTypeFunction
						call.Function.Name = delta.Name
					}
					writeChunk(choiceIndex, chatStreamDelta{
						ToolCalls: []chatStreamToolCall{call},
					}, nil, nil)
					return stream.stopped()
				},
			})
		}
		result, err := plan.runChoice(
			choiceIndex,
			func(piece string) error {
				if err := request.Context().Err(); err != nil {
					return err
				}
				if piece != "" {
					if toolStream.promptAware || len(tools) != 0 {
						if streamErr := emitToolPiece(piece); streamErr != nil {
							return streamErr
						}
					} else {
						return emitContent(piece)
					}
				}
				return cmp.Or(request.Context().Err(), stream.stopped())
			},
		)
		if err != nil {
			emitGenerationError(stream.write, err)
			break
		}
		// finished: the parsed turn, whose tool calls end it as calls.
		var finished modelapi.ChatMessage
		if toolStream.promptAware || len(tools) != 0 {
			message, parseErr := toolStream.parse(parser, tools)
			message, parseErr = result.parsed(plan.maxTokens, message, parseErr)
			if parseErr != nil {
				emitGenerationError(stream.write, parseErr)
				break
			}
			message, parseErr = toolStream.remaining(message)
			if parseErr != nil {
				emitGenerationError(stream.write, parseErr)
				break
			}
			if message.ReasoningContent != "" {
				writeChunk(choiceIndex, chatStreamDelta{ReasoningContent: message.ReasoningContent}, nil, nil)
			}
			if message.Content != "" {
				if err := emitContent(message.Content); err != nil {
					emitGenerationError(stream.write, err)
					break
				}
			}
			for callIndex, call := range message.ToolCalls {
				if toolStream.started {
					break
				}
				callID := call.ID
				if callID == "" {
					callID = chatCallIdentity(id, choiceIndex)(callIndex)
				}
				writeChunk(choiceIndex, chatStreamDelta{
					ToolCalls: []chatStreamToolCall{{
						Index: callIndex,
						ID:    callID,
						Type:  call.Type,
						Function: chatStreamToolFunction{
							Name:      call.Function.Name,
							Arguments: call.Function.Arguments,
						},
					}},
				}, nil, nil)
			}
			// Issue every parsed call under the same identity rule the
			// stream used, whether it went out incrementally or here.
			h.issueToolCalls(slices.Clone(message.ToolCalls), chatCallIdentity(id, choiceIndex))
			finished = message
		}
		reason := chatFinish(result.end(plan.maxTokens, finished))
		if options == nil {
			// The embedded client reads per-choice usage with timings.
			usage = new(completionUsage)
			usage.addChatChoice(0, result)
		} else if include {
			total.addChatChoice(choiceIndex, result)
		}
		terminalTimings := h.slotStats[plan.session.ID].metrics(true).Timings
		timings = &terminalTimings
		writeChunk(choiceIndex, chatStreamDelta{}, &reason, nil)
		if include && choiceIndex == n-1 && stream.open() {
			stream.write(chatStreamResponse{
				ID: id, Object: "chat.completion.chunk", Created: created, Model: h.config.ModelID,
				Choices: []chatStreamChoice{}, Usage: &total,
			})
		}
	}
	stream.done()
}

// chatCallIdentity names a chat turn's unnamed calls by the completion, the
// choice and the call's position.
func chatCallIdentity(completion string, choice int) func(int) string {
	suffix := strings.TrimPrefix(completion, "chatcmpl-")
	return func(index int) string { return fmt.Sprintf("call_%s_%d_%d", suffix, choice, index) }
}
