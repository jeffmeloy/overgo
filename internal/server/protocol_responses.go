package server

import (
	"context"
	"encoding/json"
	"errors"

	"fmt"

	"overgo/internal/modelapi"

	"net/http"

	"strconv"

	"slices"
	"strings"

	"time"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/sampling"
)

type responsesRequest struct {
	TopLogprobs        *int                      `json:"top_logprobs"`
	Include            []string                  `json:"include"`
	Model              string                    `json:"model"`
	Instructions       string                    `json:"instructions"`
	Input              json.RawMessage           `json:"input"`
	PreviousResponseID string                    `json:"previous_response_id"`
	MaxOutputTokens    *int                      `json:"max_output_tokens"`
	Stop               json.RawMessage           `json:"stop"`
	Stream             bool                      `json:"stream"`
	Tools              json.RawMessage           `json:"tools"`
	ToolChoice         json.RawMessage           `json:"tool_choice"`
	ParallelTools      *bool                     `json:"parallel_tool_calls"`
	Store              *bool                     `json:"store"`
	Reasoning          *responsesReasoningConfig `json:"reasoning"`
	// Continue resumes the stopped turn previous_response_id names.
	Continue bool `json:"continue"`
	samplingParameters
}

type responsesReasoningConfig struct {
	Effort          string `json:"effort,omitzero"`
	Summary         string `json:"summary,omitzero"`
	GenerateSummary string `json:"generate_summary,omitzero"`
}

type responseReasoningSummary struct {
	Text string `json:"text"`
	Type string `json:"type"`
}

type responseOutputText struct {
	Type        string          `json:"type"`
	Annotations []any           `json:"annotations"`
	Logprobs    []outputLogprob `json:"logprobs"`
	Text        string          `json:"text"`
}

type responseOutputItem struct {
	Arguments string                     `json:"arguments,omitzero"`
	CallID    string                     `json:"call_id,omitzero"`
	Content   []responseOutputText       `json:"content,omitempty"`
	ID        string                     `json:"id"`
	Name      string                     `json:"name,omitzero"`
	Role      modelapi.ChatRole          `json:"role,omitempty"`
	Status    string                     `json:"status,omitzero"`
	Summary   []responseReasoningSummary `json:"summary,omitempty"`
	Type      string                     `json:"type"`
}

type responseInputTokenDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type responseUsage struct {
	InputTokens       int                       `json:"input_tokens"`
	OutputTokens      int                       `json:"output_tokens"`
	TotalTokens       int                       `json:"total_tokens"`
	InputTokenDetails responseInputTokenDetails `json:"input_tokens_details"`
}

type responsesResponse struct {
	CompletedAt       *int64                     `json:"completed_at"`
	CreatedAt         int64                      `json:"created_at"`
	ID                string                     `json:"id"`
	Model             string                     `json:"model"`
	Object            string                     `json:"object"`
	Output            []responseOutputItem       `json:"output"`
	Status            string                     `json:"status"`
	Usage             responseUsage              `json:"usage"`
	Timings           *slotStatusTimings         `json:"timings,omitempty"`
	Sampling          *responseSampling          `json:"sampling,omitempty"`
	IncompleteDetails *responseIncompleteDetails `json:"incomplete_details,omitempty"`
}

type responseIncompleteDetails struct {
	Reason string `json:"reason"`
}

func responseLimitDetails(reason runrecord.InteractionTerminalReason) *responseIncompleteDetails {
	if reason == runrecord.InteractionOutputLimit {
		return &responseIncompleteDetails{Reason: "max_output_tokens"}
	}
	return nil
}

// responseCompletion names a turn's end as a response's status: only the
// output limit leaves it incomplete.
func responseCompletion(end turnEnd) (string, runrecord.InteractionTerminalReason) {
	if end == turnLimited {
		return "incomplete", runrecord.InteractionOutputLimit
	}
	return "completed", ""
}

// responseSampling is the chain and scalars the turn actually sampled with,
// after the recipe's declared defaults filled what the request omitted.
type responseSampling struct {
	Samplers    []sampling.SamplerStage `json:"samplers"`
	Temperature float32                 `json:"temperature"`
	TopK        int                     `json:"top_k"`
	TopP        float32                 `json:"top_p"`
}

// resolvedSampling reads the sampler the turn ran with.
func resolvedSampling(sampler *sampling.Sampler) *responseSampling {
	config := sampler.Config()
	return &responseSampling{Samplers: config.Samplers, Temperature: config.Temperature, TopK: config.TopK, TopP: config.TopP}
}

func (h *Handler) responses(response http.ResponseWriter, request *http.Request) {
	if !h.requireChatFormatter(response) {
		return
	}
	var body responsesRequest
	if !h.decodeProtocolJSON(response, request, &body, func() string { return body.Model }) {
		return
	}
	request, leave := h.voices.join(response, request, true)
	if leave == nil {
		return
	}
	defer leave()
	for _, field := range body.Include {
		if field != "message.output_text.logprobs" {
			writeInvalidRequestMessage(response, fmt.Sprintf("unsupported include field %q", field))
			return
		}
	}
	logprobs, ok := h.resolveLogprobs(response, body.TopLogprobs != nil || len(body.Include) != 0, body.TopLogprobs, maxTopLogprobs)
	if !ok {
		return
	}
	if body.Continue {
		h.continueResponses(response, request, body, logprobs)
		return
	}
	built, ok := h.responsesChatTurn(response, request, body)
	if !ok {
		return
	}
	parent, reasoningSummary, toolSelection := built.parent, built.summary, built.tools
	if reasoningSummary && len(toolSelection.active) != 0 {
		writeInvalidRequestMessage(response, "reasoning summaries cannot be combined with tools")
		return
	}
	parserFeature := ""
	if len(toolSelection.active) != 0 {
		parserFeature = "tool-call"
	} else if reasoningSummary {
		parserFeature = "reasoning"
	}
	var parser chatOutputParse
	if parserFeature != "" {
		parser, ok = h.requireChatOutputParser(response, parserFeature)
		if !ok {
			return
		}
	}
	turn := cloneResponseMessages(built.current)
	normalizedPrompt, err := h.normalizeChatPrompt(
		request.Context(),
		built.chat,
		toolSelection.prompt,
		true,
	)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	maxTokens, err := boundedProtocolTokens(
		body.MaxOutputTokens, h.defaultOutputTokens, h.config.MaxTokens, "max_output_tokens", false,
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
	samplingParams := body.samplingParameters
	if !h.configureChatToolGrammar(
		response,
		&samplingParams,
		toolSelection.active,
		toolSelection.required,
		normalizedPrompt.Thinking != nil && *normalizedPrompt.Thinking,
		!toolSelection.named &&
			(body.ParallelTools == nil || *body.ParallelTools),
		normalizedPrompt,
	) {
		return
	}
	plan, ok := h.prepareProtocolGenerationPlan(
		response, request, normalizedPrompt, samplingParams, maxTokens, stops,
	)
	if !ok {
		return
	}
	defer plan.release()
	plan.logprobs = logprobs
	// A plain-text turn keeps its token context when it can be continued.
	session := turnSession{
		parameters: continuationParameters{Sampling: samplingParams, Stop: stops},
		keep:       len(toolSelection.active) == 0 && !reasoningSummary,
	}
	h.runResponseTurn(response, request, body, plan, toolSelection.active, turn, parent, reasoningSummary, parser, session)
}

// continueResponses resumes a stopped turn from its token context with the
// sampling and stops it ran with; the output is the continued text alone.
func (h *Handler) continueResponses(response http.ResponseWriter, request *http.Request, body responsesRequest, logprobs *sampledLogprobs) {
	continued, ok := h.continuedResponse(response, request, body)
	if !ok {
		return
	}
	if logprobs != nil && continued.session.held != "" {
		writeInvalidRequestMessage(response, "logprobs are unavailable for text held from a previous response")
		return
	}
	maxTokens, err := boundedProtocolTokens(
		body.MaxOutputTokens, h.defaultOutputTokens, h.config.MaxTokens, "max_output_tokens", false,
	)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	parameters := continued.session.parameters
	plan, ok := h.prepareProtocolGenerationPlan(response, request, continued.prompt, parameters.Sampling, maxTokens, parameters.Stop)
	if !ok {
		return
	}
	defer plan.release()
	// The sampler resumes from the stopped turn's state, or the turn is refused.
	if err := plan.sampler.LoadState(parameters.State); err != nil {
		sessionRefusal(response, fmt.Sprintf("response %s cannot resume its sampler: %v", body.PreviousResponseID, err))
		return
	}
	plan.held = continued.session.held
	plan.logprobs = logprobs
	h.runResponseTurn(response, request, body, plan, nil, continued.turn, continued.parent, false, nil, continued.session)
}

// runResponseTurn generates, streams or answers, and stores one response turn.
func (h *Handler) runResponseTurn(
	response http.ResponseWriter,
	request *http.Request,
	body responsesRequest,
	plan *protocolGenerationPlan,
	tools []modelapi.ChatTool,
	turn []modelapi.ChatMessage,
	parent artifact.ID,
	reasoningSummary bool,
	parser chatOutputParse,
	session turnSession,
) {
	channel, err := newPromptChatDeltaStream(plan, tools)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	idNumber := h.nextID.Add(1)
	responseID := "resp_" + strconv.FormatUint(idNumber, identifierRadix)
	messageID := "msg_" + strconv.FormatUint(idNumber, identifierRadix)
	if body.Stream {
		h.streamResponses(
			response,
			request,
			plan,
			responseID,
			messageID,
			tools,
			turn,
			parent,
			body.Store == nil || *body.Store,
			reasoningSummary,
			parser,
			channel,
			session,
		)
		return
	}

	result, err := plan.run(nil)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	now := time.Now().Unix()
	message := modelapi.ChatMessage{
		Role:    modelapi.ChatRoleAssistant,
		Content: result.pump.text(),
	}
	if channel != nil || len(tools) != 0 || reasoningSummary {
		if channel != nil {
			_, err = channel.accept(result.pump.text())
			if err == nil {
				message, err = channel.parse(parser, tools)
			}
		} else {
			message, err = parser(result.pump.text(), tools)
		}
		message, err = result.parsed(plan.maxTokens, message, err)
		if err != nil {
			writeGenerationError(response, err)
			return
		}
	}
	probs, err := plan.logprobs.take(message.Content)
	if err != nil {
		writeGenerationError(response, err)
		return
	}
	idSuffix := strings.TrimPrefix(responseID, "resp_")
	h.issueToolCalls(message.ToolCalls, responseCallIdentity(idSuffix))
	status, reason := responseCompletion(result.end(plan.maxTokens, message))
	outputItems := responseItems(message, messageID, idSuffix, reasoningSummary, status, probs)
	promptTokens := result.promptTokens()
	if body.Store == nil || *body.Store {
		stored := message
		stored.Content = session.prefix + message.Content
		if err := h.publishTurn(context.WithoutCancel(request.Context()), responseID, parent, append(turn, stored), runrecord.OutcomeSucceeded, reason,
			session, plan.sampler, result.ids, result.pump.held(), reason == runrecord.InteractionOutputLimit); err != nil {
			writeError(response, http.StatusInternalServerError, "response_not_durable", err.Error())
			return
		}
	}
	final := responsesResponse{
		CompletedAt:       new(now),
		CreatedAt:         now,
		ID:                responseID,
		Model:             h.config.ModelID,
		Object:            "response",
		Output:            outputItems,
		Status:            status,
		IncompleteDetails: responseLimitDetails(reason),
		Usage: responseUsage{
			InputTokens:       promptTokens,
			OutputTokens:      result.completionTokens(),
			TotalTokens:       promptTokens + result.completionTokens(),
			InputTokenDetails: responseInputTokenDetails{CachedTokens: result.cachedTokens()},
		},
		Sampling: resolvedSampling(plan.sampler),
	}
	if status == "incomplete" {
		final.CompletedAt = nil
	}
	writeJSON(response, http.StatusOK, final)
}

func (h *Handler) streamResponses(
	response http.ResponseWriter,
	request *http.Request,
	plan *protocolGenerationPlan,
	responseID, messageID string,
	tools []modelapi.ChatTool,
	turn []modelapi.ChatMessage,
	parent artifact.ID,
	store bool,
	reasoningSummary bool,
	parser chatOutputParse,
	channel *toolDeltaStream,
	session turnSession,
) {
	var output strings.Builder
	var turnBuffer *inflightTurn
	var storeContext context.Context
	finished := false
	completionStatus := "completed"
	var writeEvent func(string, any)
	// generated: the run's ids and pump once it returns, for a stopped turn's context.
	var generated protocolGenerationResult
	fail := func(err error) {
		status, outcome := "failed", runrecord.OutcomeFailed
		// The execution context owns explicit Stop even when an executor has
		// transported its error as text and lost context.Canceled's identity.
		if errors.Is(err, context.Canceled) || errors.Is(plan.context().Err(), context.Canceled) {
			status, outcome = "cancelled", runrecord.OutcomeCancelled
		}
		if turnBuffer != nil {
			partial := modelapi.ChatMessage{Role: modelapi.ChatRoleAssistant, Content: session.prefix + output.String()}
			held := ""
			if generated.pump != nil && session.keep {
				// The pump's text holds every released token, one whose send the
				// stop interrupted included, so the message matches its context.
				partial.Content, held = session.prefix+generated.pump.text(), generated.pump.held()
				if channel != nil {
					partial.Content = session.prefix + output.String()
					parsed, parseErr := channel.parse(parser, tools)
					if parseErr != nil {
						err = errors.Join(err, parseErr)
						status, outcome, session.keep = "failed", runrecord.OutcomeFailed, false
					} else {
						partial = parsed
						partial.Content = session.prefix + parsed.Content
					}
				}
			}
			if publishErr := h.publishTurn(storeContext, responseID, parent, append(turn, partial), outcome, "",
				session, plan.sampler, generated.ids, held, outcome == runrecord.OutcomeCancelled); publishErr != nil {
				err = errors.Join(err, publishErr)
				status = "failed"
			}
			turnBuffer.finish(responsesResponse{ID: responseID, Object: "response", Model: h.config.ModelID, Status: status}, err.Error())
		}
		finished = true
		if writeEvent != nil {
			writeEvent("response."+status, responsesStreamEvent{
				Type: "response." + status, Response: responsesProgress{ID: responseID, Object: "response", Status: status}, Delta: err.Error(),
			})
		}
	}
	if store {
		// Stored turns survive a disconnect. Stop cancels generation, while the
		// reservation and terminal record share the same durable context.
		storeContext = context.WithoutCancel(request.Context())
		execution := storeContext
		if request.Header.Get(voiceHeader) != "" {
			// Only an explicitly spoken response ends with its listener.
			execution = request.Context()
		}
		ctx, cancel := context.WithCancel(execution)
		defer cancel()
		plan.request = request.WithContext(ctx)
		turnBuffer = h.inflight.begin(responseID, h.config.MaxStoredResponses, cancel)
		if turnBuffer == nil {
			writeError(response, http.StatusServiceUnavailable, "busy", "stored response capacity is unavailable")
			return
		}
		defer turnBuffer.stop()
		// A continued turn's text begins with the stopped turn's partial, as
		// its stored message does, so a page that follows it replays the
		// whole reply.
		turnBuffer.append(session.prefix)
		// Reserve the response identity and prompt before the client can observe
		// it. A restart leaves an inconclusive record, never a reused ID.
		if err := h.publishResponseInteraction(storeContext, responseID, parent, turn, runrecord.OutcomeInconclusive, "", turnRecord{continues: session.continues}); err != nil {
			turnBuffer.finish(responsesResponse{ID: responseID, Object: "response", Status: "failed"}, err.Error())
			writeError(response, http.StatusInternalServerError, "response_not_durable", err.Error())
			return
		}
		defer func() {
			if !finished {
				fail(errors.New("response ended without a confirmed terminal state"))
			}
		}()
	}
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	if store {
		defer interruptResponseWrite(plan.context(), response)()
	}
	stream := newSSEEmitter(request.Context(), response, flusher)
	writeEvent = stream.named
	// stopped is what the generation's producer returns: a stored response is generated whether or not its client is
	// there to read it, and any other stops once its stream closes.
	stopped := func() error {
		if store {
			return nil
		}
		return stream.stopped()
	}
	inProgress := responsesProgress{ID: responseID, Object: "response", Status: "in_progress"}
	writeEvent("response.created", responsesStreamEvent{
		Type: "response.created", Response: inProgress,
	})
	writeEvent("response.in_progress", responsesStreamEvent{
		Type: "response.in_progress", Response: inProgress,
	})
	// A response whose client is gone before its turn begins is given no generation.
	if err := stopped(); err != nil {
		fail(err)
		return
	}

	textStarted := false
	var reasoningOutput *responseOutputItem
	toolStream := channel
	var streamErr error
	if toolStream == nil {
		toolStream, streamErr = newToolDeltaStream(h.host, tools)
	}
	if streamErr != nil {
		fail(streamErr)
		return
	}
	allProbs := []outputLogprob{}
	emitText := func(piece string) error {
		if piece == "" {
			return stopped()
		}
		var probs []outputLogprob
		if plan.logprobs != nil {
			var err error
			probs, err = plan.logprobs.take(piece)
			if err != nil {
				return err
			}
			allProbs = append(allProbs, probs...)
		}
		if !textStarted {
			writeEvent("response.output_item.added", responsesStreamEvent{
				Type: "response.output_item.added",
				Item: responsesMessageStart{
					Content: []any{}, ID: messageID, Role: modelapi.ChatRoleAssistant, Status: "in_progress", Type: "message",
				},
			})
			writeEvent("response.content_part.added", responsesStreamEvent{
				Type: "response.content_part.added", ItemID: messageID,
				Part: responsesTextStart{Type: "output_text", Text: ""},
			})
			textStarted = true
		}
		output.WriteString(piece)
		if turnBuffer != nil {
			turnBuffer.append(piece)
		}
		writeEvent("response.output_text.delta", responsesStreamEvent{
			Type: "response.output_text.delta", ItemID: messageID, Delta: piece, Logprobs: probs,
		})
		return stopped()
	}
	emitToolPiece := func(piece string) error {
		idSuffix := strings.TrimPrefix(responseID, "resp_")
		return toolStream.route(piece, toolDeltaSink{
			Content: emitText,
			Tool: func(delta modelapi.ChatToolCallDelta) error {
				outputIndex := delta.Index
				if textStarted {
					outputIndex++
				}
				itemID := fmt.Sprintf("fc_%s_%d", idSuffix, delta.Index)
				callID := responseCallIdentity(idSuffix)(delta.Index)
				if delta.Started {
					writeEvent(
						"response.output_item.added",
						responsesStreamEvent{
							Type: "response.output_item.added", ResponseID: responseID,
							OutputIndex: new(outputIndex),
							Item: responseOutputItem{
								Arguments: "",
								CallID:    callID,
								ID:        itemID,
								Name:      delta.Name,
								Status:    "in_progress",
								Type:      "function_call",
							},
						},
					)
				}
				if delta.Arguments != "" {
					writeEvent(
						"response.function_call_arguments.delta",
						responsesStreamEvent{
							Type: "response.function_call_arguments.delta", ResponseID: responseID,
							ItemID: itemID, OutputIndex: new(outputIndex), Delta: delta.Arguments,
						},
					)
				}
				return stopped()
			},
		})
	}
	emitReasoning := func(text string) {
		if text == "" {
			return
		}
		idSuffix := strings.TrimPrefix(responseID, "resp_")
		itemID := "rs_" + idSuffix
		part := responseReasoningSummary{Type: "summary_text", Text: text}
		added := responseOutputItem{ID: itemID, Status: "in_progress", Type: "reasoning"}
		writeEvent("response.output_item.added", responsesStreamEvent{
			Type: "response.output_item.added", ResponseID: responseID,
			OutputIndex: new(firstEventIndex), Item: added,
		})
		writeEvent("response.reasoning_summary_part.added", responsesStreamEvent{
			Type: "response.reasoning_summary_part.added", ItemID: itemID,
			OutputIndex: new(firstEventIndex), SummaryIndex: new(firstEventIndex),
			Part: responseReasoningSummary{Type: "summary_text", Text: ""},
		})
		writeEvent("response.reasoning_summary_text.delta", responsesStreamEvent{
			Type: "response.reasoning_summary_text.delta", ItemID: itemID,
			OutputIndex: new(firstEventIndex), SummaryIndex: new(firstEventIndex), Delta: text,
		})
		writeEvent("response.reasoning_summary_text.done", responsesStreamEvent{
			Type: "response.reasoning_summary_text.done", ItemID: itemID,
			OutputIndex: new(firstEventIndex), SummaryIndex: new(firstEventIndex), Text: new(text),
		})
		writeEvent("response.reasoning_summary_part.done", responsesStreamEvent{
			Type: "response.reasoning_summary_part.done", ItemID: itemID,
			OutputIndex: new(firstEventIndex), SummaryIndex: new(firstEventIndex), Part: part,
		})
		completed := responseOutputItem{
			ID: itemID, Status: completionStatus, Summary: []responseReasoningSummary{part}, Type: "reasoning",
		}
		writeEvent("response.output_item.done", responsesStreamEvent{
			Type: "response.output_item.done", ResponseID: responseID,
			OutputIndex: new(firstEventIndex), Item: completed,
		})
		reasoningOutput = &completed
	}
	result, err := plan.run(
		func(piece string) error {
			if reasoningSummary {
				if _, err := toolStream.accept(piece); err != nil {
					return err
				}
				return plan.context().Err()
			}
			if channel != nil || len(tools) != 0 {
				if streamErr := emitToolPiece(piece); streamErr != nil {
					return streamErr
				}
				return plan.context().Err()
			}
			if err := plan.context().Err(); err != nil {
				return err
			}
			return emitText(piece)
		},
	)
	generated = result
	if err != nil {
		fail(err)
		return
	}
	completionStatus, reason := responseCompletion(result.end(plan.maxTokens, modelapi.ChatMessage{}))
	var parsedMessage modelapi.ChatMessage
	if channel != nil || len(tools) != 0 || reasoningSummary {
		parsedMessage, err = toolStream.parse(parser, tools)
		parsedMessage, err = result.parsed(plan.maxTokens, parsedMessage, err)
		if err != nil {
			fail(err)
			return
		}
		completionStatus, reason = responseCompletion(result.end(plan.maxTokens, parsedMessage))
		remaining, err := toolStream.remaining(parsedMessage)
		if err != nil {
			fail(err)
			return
		}
		if reasoningSummary {
			emitReasoning(remaining.ReasoningContent)
		}
		if err := emitText(remaining.Content); err != nil {
			fail(err)
			return
		}
	} else {
		parsedMessage = modelapi.ChatMessage{
			Role:    modelapi.ChatRoleAssistant,
			Content: output.String(),
		}
	}
	text := output.String()
	outputItems := []responseOutputItem{}
	if reasoningOutput != nil {
		outputItems = append(outputItems, *reasoningOutput)
	}
	if textStarted {
		part := responseOutputText{
			Type:        "output_text",
			Annotations: []any{},
			Logprobs:    allProbs,
			Text:        text,
		}
		item := responseOutputItem{
			Content: []responseOutputText{part},
			ID:      messageID,
			Role:    modelapi.ChatRoleAssistant,
			Status:  completionStatus,
			Type:    "message",
		}
		writeEvent("response.output_text.done", responsesStreamEvent{
			Type: "response.output_text.done", ItemID: messageID, Text: new(text), Logprobs: allProbs,
		})
		writeEvent("response.content_part.done", responsesStreamEvent{
			Type: "response.content_part.done", ItemID: messageID, Part: part,
		})
		writeEvent("response.output_item.done", responsesStreamEvent{
			Type: "response.output_item.done", Item: item,
		})
		outputItems = append(outputItems, item)
	}
	idSuffix := strings.TrimPrefix(responseID, "resp_")
	h.issueToolCalls(parsedMessage.ToolCalls, responseCallIdentity(idSuffix))
	callItems := responseItems(
		modelapi.ChatMessage{
			Role:      modelapi.ChatRoleAssistant,
			ToolCalls: parsedMessage.ToolCalls,
		},
		messageID,
		idSuffix,
		false,
		completionStatus,
		nil,
	)
	// Close every item already started on the wire. An incomplete
	// batch cannot authorize a call or enter the stored tool history.
	if completionStatus == "incomplete" && !reasoningSummary {
		for i, name := range toolStream.names {
			if !toolStream.streamed(i) {
				continue
			}
			callItems = append(callItems, responseOutputItem{
				ID: fmt.Sprintf("fc_%s_%d", idSuffix, i), CallID: responseCallIdentity(idSuffix)(i),
				Type: "function_call", Name: name, Status: completionStatus,
				Arguments: toolStream.argumentText(i),
			})
		}
	}
	for _, item := range callItems {
		outputIndex := len(outputItems)
		callIndex := outputIndex
		if textStarted {
			callIndex--
		}
		streamed := toolStream.streamed(callIndex)
		if streamed {
			item.Arguments = toolStream.argumentText(callIndex)
		}
		added := item
		added.Arguments = ""
		added.Status = "in_progress"
		if !streamed {
			writeEvent("response.output_item.added", responsesStreamEvent{
				Type: "response.output_item.added", ResponseID: responseID,
				OutputIndex: new(outputIndex), Item: added,
			})
			writeEvent(
				"response.function_call_arguments.delta",
				responsesStreamEvent{
					Type: "response.function_call_arguments.delta", ResponseID: responseID,
					ItemID: item.ID, OutputIndex: new(outputIndex), Delta: item.Arguments,
				},
			)
		}
		writeEvent(
			"response.function_call_arguments.done",
			responsesStreamEvent{
				Type: "response.function_call_arguments.done", ResponseID: responseID,
				ItemID: item.ID, OutputIndex: new(outputIndex), Arguments: new(item.Arguments),
			},
		)
		writeEvent("response.output_item.done", responsesStreamEvent{
			Type: "response.output_item.done", ResponseID: responseID,
			OutputIndex: new(outputIndex), Item: item,
		})
		outputItems = append(outputItems, item)
	}
	now := time.Now().Unix()
	promptTokens := result.promptTokens()
	final := responsesResponse{
		CompletedAt:       new(now),
		CreatedAt:         now,
		ID:                responseID,
		Model:             h.config.ModelID,
		Object:            "response",
		Output:            outputItems,
		Status:            completionStatus,
		IncompleteDetails: responseLimitDetails(reason),
		Usage: responseUsage{
			InputTokens:       promptTokens,
			OutputTokens:      result.completionTokens(),
			TotalTokens:       promptTokens + result.completionTokens(),
			InputTokenDetails: responseInputTokenDetails{CachedTokens: result.cachedTokens()},
		},
	}
	if completionStatus == "incomplete" {
		final.CompletedAt = nil
	}
	timings := h.slotStats[plan.session.ID].metrics(true).Timings
	final.Timings = &timings
	final.Sampling = resolvedSampling(plan.sampler)
	if err := plan.context().Err(); err != nil {
		fail(err)
		return
	}
	if store {
		stored := parsedMessage
		stored.Content = session.prefix + parsedMessage.Content
		if err := h.publishTurn(storeContext, responseID, parent, append(turn, stored), runrecord.OutcomeSucceeded, reason,
			session, plan.sampler, result.ids, result.pump.held(), reason == runrecord.InteractionOutputLimit); err != nil {
			fail(err)
			return
		}
		turnBuffer.finish(final, "")
		// The finished turn joins the recent turns the runtime snapshot profiles.
		h.events.sessionsMoved()
	}
	finished = true
	writeEvent("response."+final.Status, responsesStreamEvent{
		Type: "response." + final.Status, Response: final,
	})
}

// The count takes the same request the turn will stream, so a page counts
// with the exact body it sends; generation-only fields are ignored here.
func (h *Handler) responsesInputTokens(response http.ResponseWriter, request *http.Request) {
	countTurn(h, response, request, true, h.responsesChatTurn)
}

// model is the model the body asks for.
func (body responsesRequest) model() string { return body.Model }

// responsesTurn is the chat turn a Responses body asks for: the stored
// history it continues and its new input as a chat request, its tools and
// its reasoning.
type responsesTurn struct {
	countedTurn
	current []modelapi.ChatMessage
	parent  artifact.ID
	summary bool
}

// responsesChatTurn builds the turn a Responses body and its token count
// share, so a count measures the prompt its turn generates from; a refusal
// is written and answers false.
func (h *Handler) responsesChatTurn(response http.ResponseWriter, request *http.Request, body responsesRequest) (responsesTurn, bool) {
	previous, parent, ok := h.previousResponseMessages(response, request.Context(), body.PreviousResponseID)
	if !ok {
		return responsesTurn{}, false
	}
	summary, thinking, err := validateResponsesReasoning(body.Reasoning)
	if err != nil {
		writeInvalidRequest(response, err)
		return responsesTurn{}, false
	}
	tools, err := selectResponsesTools(body.Tools, body.ToolChoice, body.ParallelTools)
	if err != nil {
		writeInvalidRequest(response, err)
		return responsesTurn{}, false
	}
	current, err := h.parseResponsesMessages(request.Context(), body.Input, "")
	if err != nil {
		writeInvalidRequest(response, err)
		return responsesTurn{}, false
	}
	messages := responseRequestMessages(previous, current, body.Instructions)
	chat := chatCompletionRequest{Messages: messages}
	if len(tools.prompt) != 0 || body.Reasoning != nil {
		chat.TemplateKwargs = map[string]any{templateThinkingKwarg: thinking}
	}
	// A level the template admits reaches it as reasoning_effort.
	if body.Reasoning != nil && slices.Contains(reasoningEfforts, body.Reasoning.Effort) {
		chat.TemplateKwargs["reasoning_effort"] = body.Reasoning.Effort
	}
	if chatMediaCount(messages) != 0 {
		chat.Tools = tools.active
	}
	return responsesTurn{countedTurn: countedTurn{chat: chat, tools: tools}, current: current, parent: parent, summary: summary}, true
}

func (h *Handler) previousResponseMessages(
	response http.ResponseWriter,
	ctx context.Context,
	id string,
) ([]modelapi.ChatMessage, artifact.ID, bool) {
	if id == "" {
		return nil, artifact.ID{}, true
	}
	if turn, found := h.inflight.lookup(id); found {
		_, done, _, _, _ := turn.snapshot()
		if !done {
			writeError(response, http.StatusConflict, "response_in_progress", "resume or stop the previous response before continuing")
			return nil, artifact.ID{}, false
		}
	}
	messages, parent, ok, err := h.loadResponseInteraction(ctx, id)
	if err != nil {
		writeError(response, http.StatusInternalServerError, "server_error", err.Error())
		return nil, artifact.ID{}, false
	}
	if !ok {
		writeError(response, http.StatusNotFound, "not_found_error", "previous response not found")
		return nil, artifact.ID{}, false
	}
	return messages, parent.ID, true
}

func responseRequestMessages(
	previous, current []modelapi.ChatMessage,
	instructions string,
) []modelapi.ChatMessage {
	capacity := len(previous) + len(current)
	if instructions != "" {
		capacity++
	}
	messages := make([]modelapi.ChatMessage, 0, capacity)
	if instructions != "" {
		messages = append(messages, modelapi.ChatMessage{Role: modelapi.ChatRoleSystem, Content: instructions})
	}
	messages = append(messages, previous...)
	messages = append(messages, current...)
	return messages
}

func validateResponsesReasoning(
	config *responsesReasoningConfig,
) (summary, thinking bool, err error) {
	if config == nil {
		return false, true, nil
	}
	switch config.Effort {
	case "", "minimal", "low", "medium", "high", "xhigh", "max":
		thinking = true
	case "none":
		thinking = false
	default:
		return false, false, fmt.Errorf("reasoning.effort %q is unsupported", config.Effort)
	}
	selected := config.Summary
	if selected == "" {
		selected = config.GenerateSummary
	} else if config.GenerateSummary != "" && config.GenerateSummary != selected {
		return false, false, errors.New("reasoning.summary conflicts with reasoning.generate_summary")
	}
	switch selected {
	case "":
		return false, thinking, nil
	case "auto", "concise", "detailed":
		return true, thinking, nil
	default:
		return false, false, fmt.Errorf("reasoning.summary %q is unsupported", selected)
	}
}
