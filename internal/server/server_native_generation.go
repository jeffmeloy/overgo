package server

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"net/http"
	"sort"
	"strings"
	"time"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/tokenizer"
)

type nativeCompletionPlan struct {
	handler         *Handler
	request         *http.Request
	body            nativeCompletionRequest
	prompts         []nativePrompt
	sampler         *sampling.Sampler
	maxTokens       int
	stops           []string
	settings        map[string]any
	session         *requestSession
	options         resolvedRequestOptions
	projectedInputs *modelapi.ProjectedInputs
}

func (plan *nativeCompletionPlan) run(
	prompt nativePrompt,
	index int,
	returnTokens bool,
	onChunk func(nativeCompletionChunk) error,
	onPromptProgress func(nativePromptProgress) error,
) (nativeCompletionResponse, error) {
	sampler, err := samplerForChoice(plan.sampler, index)
	if err != nil {
		return nativeCompletionResponse{}, err
	}
	return plan.handler.runNativeCompletion(
		plan, prompt, sampler, index, returnTokens, onChunk, onPromptProgress,
	)
}

func (h *Handler) runNativeCompletion(
	plan *nativeCompletionPlan,
	prompt nativePrompt,
	sampler *sampling.Sampler,
	index int,
	returnTokens bool,
	onChunk func(nativeCompletionChunk) error,
	onPromptProgress func(nativePromptProgress) error,
) (nativeCompletionResponse, error) {
	ctx := plan.request.Context()
	body := plan.body
	maxTokens := plan.maxTokens
	started := time.Now()
	generated := make([]tokenizer.TokenID, 0, maxTokens)
	var probabilities []nativeTokenProbability
	if body.NProbs > 0 {
		probabilities = make([]nativeTokenProbability, 0, maxTokens)
	}
	promptTokensEstimate := 0
	if prompt.TokenIDs != nil {
		promptTokensEstimate = len(prompt.TokenIDs)
	} else if api := h.host.tokenization; api != nil {
		promptIDs, err := api.tokenizeText(prompt.Text, true, false)
		if err != nil {
			return nativeCompletionResponse{}, fmt.Errorf("the prompt does not tokenize: %w", err)
		}
		promptTokensEstimate = len(promptIDs)
	}
	if onPromptProgress != nil {
		if err := onPromptProgress(nativePromptProgress{
			Total: promptTokensEstimate,
		}); err != nil {
			return nativeCompletionResponse{}, err
		}
	}
	var promptProgressErr error
	var predictionStarted time.Time
	timeLimitReached := false
	// token: the token whose piece the pump emits next, with its
	// probability; a piece the stop filter releases at the end has none.
	var token *modelapi.TokenEvent
	var probability *nativeTokenProbability
	var pump *generationPump
	pump = newGenerationPump(plan.stops, func(piece string) error {
		event, tokenProbability := token, probability
		token, probability = nil, nil
		if onChunk == nil || piece == "" {
			return ctx.Err()
		}
		chunk := nativeCompletionChunk{
			Index:           index,
			Content:         piece,
			Tokens:          []tokenizer.TokenID{},
			Stop:            false,
			IDSlot:          -1,
			TokensPredicted: len(generated),
			TokensEvaluated: promptTokensEstimate,
		}
		if event != nil {
			chunk.Tokens = []tokenizer.TokenID{event.ID}
			if body.TimingsPerToken {
				timings := measuredNativeTimings(
					promptTokensEstimate,
					len(generated),
					pump.evaluation,
					time.Since(started),
				)
				chunk.Timings = &timings
			}
			if tokenProbability != nil {
				chunk.CompletionProbabilities =
					[]nativeTokenProbability{*tokenProbability}
			}
		}
		return onChunk(chunk)
	})
	if body.NIndent > 0 {
		pump.limit = func(content string) (string, bool) {
			return enforceNativeIndentation(content, body.NIndent)
		}
	}
	options := modelapi.GenerateOptions{
		MaxNewTokens:    maxTokens,
		Sampler:         sampler,
		ContextShift:    h.config.ContextShift,
		KeepTokens:      body.NKeep,
		DiscardTokens:   body.NDiscard,
		PromptTokenIDs:  prompt.TokenIDs,
		CachePrompt:     body.CachePrompt != nil && *body.CachePrompt,
		MinCacheReuse:   body.NCacheReuse,
		ProjectedInputs: plan.projectedInputs,
		OnPromptEvaluated: func(evaluation modelapi.PromptEvaluation) {
			if onPromptProgress != nil {
				promptProgressErr = onPromptProgress(nativePromptProgress{
					Total:     evaluation.Tokens,
					Cache:     evaluation.Cached,
					Processed: evaluation.Tokens,
					TimeMS:    evaluation.Duration.Milliseconds(),
				})
			}
		},
		OnToken: func(event modelapi.TokenEvent) error {
			if promptProgressErr != nil {
				return promptProgressErr
			}
			generated = append(generated, event.ID)
			token = &event
			if body.NProbs > 0 {
				var item nativeTokenProbability
				var probabilityErr error
				if body.PostSamplingProbs {
					item, probabilityErr = h.sampledProbability(event, "")
				} else {
					item, probabilityErr = h.nativeTokenProbability(
						event.ID,
						event.Logits,
						body.NProbs,
					)
				}
				if probabilityErr != nil {
					return probabilityErr
				}
				probabilities = append(probabilities, item)
				probability = &probabilities[len(probabilities)-1]
			}
			return nil
		},
		ShouldStop: func(event modelapi.TokenEvent) bool {
			if pump.limited {
				return true
			}
			now := time.Now()
			if predictionStarted.IsZero() {
				predictionStarted = now
			}
			if body.TMaxPredictMS > 0 &&
				strings.Contains(event.Piece, "\n") &&
				now.Sub(predictionStarted) >
					time.Duration(body.TMaxPredictMS)*time.Millisecond {
				timeLimitReached = true
				return true
			}
			return false
		},
	}
	plan.options.apply(&options)
	requestProbabilities(&options, body.NProbs, body.PostSamplingProbs)
	ids, err := h.pumpGeneration(ctx, plan.session, prompt.Text, options, pump)
	if err != nil {
		return nativeCompletionResponse{}, err
	}
	if promptProgressErr != nil {
		return nativeCompletionResponse{}, promptProgressErr
	}
	// The pump's accounting: the provider's counts for a hosted turn, the
	// ids for a local runner.
	result := protocolGenerationResult{ids: ids, pump: pump, ended: h.endedTurn(ids)}
	promptTokens, predicted := result.promptTokens(), result.outputTokens()
	stopType := "eos"
	if pump.stopped() {
		stopType = "word"
	} else if pump.limited ||
		timeLimitReached ||
		pump.generated >= maxTokens {
		stopType = "limit"
	}
	timings := measuredNativeTimings(
		promptTokens,
		predicted,
		pump.evaluation,
		time.Since(started),
	)
	truncated := false
	contextLength := h.host.properties().ContextLength
	truncated = contextLength > 0 && len(ids) > int(contextLength)
	tokens := []tokenizer.TokenID{}
	if returnTokens || onChunk != nil {
		tokens = append(tokens, generated...)
	}
	content := pump.text()
	return nativeCompletionResponse{
		Index:                   index,
		Content:                 content,
		Tokens:                  tokens,
		IDSlot:                  plan.session.ID,
		Stop:                    true,
		Model:                   h.config.ModelID,
		TokensPredicted:         predicted,
		TokensEvaluated:         promptTokens,
		GenerationSettings:      plan.settings,
		Prompt:                  prompt.Response,
		HasNewLine:              strings.Contains(content, "\n"),
		Truncated:               truncated,
		StopType:                stopType,
		StoppingWord:            pump.stoppingWord(),
		TokensCached:            pump.evaluation.Cached,
		Timings:                 timings,
		CompletionProbabilities: probabilities,
	}, nil
}

func nativeTimings(promptTokens, generatedTokens int, elapsed time.Duration) nativeCompletionTimings {
	milliseconds := float64(elapsed) / float64(time.Millisecond)
	result := nativeCompletionTimings{
		PromptN:     promptTokens,
		PredictedN:  generatedTokens,
		PredictedMS: milliseconds,
	}
	if generatedTokens > 0 && milliseconds > 0 {
		result.PredictedPerTokenMS = milliseconds / float64(generatedTokens)
		result.PredictedPerSecond = float64(generatedTokens) * 1000 / milliseconds
	}
	return result
}

func enforceNativeIndentation(content string, minimum int) (string, bool) {
	if minimum <= 0 {
		return content, false
	}
	for searchFrom := 0; ; {
		newline := strings.IndexByte(content[searchFrom:], '\n')
		if newline < 0 {
			return content, false
		}
		lineStart := searchFrom + newline + 1
		position := lineStart
		for position < len(content) &&
			(content[position] == ' ' || content[position] == '\t') {
			position++
		}
		if position == len(content) {
			return content, false
		}
		if position-lineStart < minimum {
			return content[:position], true
		}
		searchFrom = position
	}
}

// Only requests that read probabilities need whole sampling rows. An
// uninstrumented request may still select on the device.
func requestProbabilities(options *modelapi.GenerateOptions, count int, postSampling bool) {
	options.DeviceGreedy, options.DeviceTopK = count == 0, count == 0
	if postSampling {
		options.PostSamplingProbabilities = count
	}
}

func tokenBytes(piece string) []int {
	values := make([]int, len(piece))
	for i := range len(piece) {
		values[i] = int(piece[i])
	}
	return values
}

func (h *Handler) nativeTokenProbability(
	selected tokenizer.TokenID,
	logits []float32,
	n int,
) (nativeTokenProbability, error) {
	if n <= 0 {
		return nativeTokenProbability{}, nil
	}
	if int(selected) < 0 || int(selected) >= len(logits) {
		return nativeTokenProbability{}, fmt.Errorf(
			"selected token %d is outside %d logits",
			selected,
			len(logits),
		)
	}
	pieces := h.host.tokenPiece
	if pieces == nil {
		return nativeTokenProbability{}, errors.New(
			"token probability text is unavailable",
		)
	}
	maximum := math.Inf(-1)
	for _, logit := range logits {
		if float64(logit) > maximum {
			maximum = float64(logit)
		}
	}
	total := 0.0
	for _, logit := range logits {
		total += math.Exp(float64(logit) - maximum)
	}
	if total <= 0 || math.IsNaN(total) || math.IsInf(total, 0) {
		return nativeTokenProbability{}, errors.New(
			"token probability softmax normalization is invalid",
		)
	}
	logNormalization := maximum + math.Log(total)
	// Full-vocabulary Shannon entropy of the model's next-token distribution,
	// in nats. This is a distribution-free functional of the empirical softmax
	// (H = sum p_i * -log p_i, with -log p_i = logNormalization - logit_i >= 0);
	// it assumes nothing about the shape of the logits.
	entropy := 0.0
	for _, logit := range logits {
		surprisal := logNormalization - float64(logit)
		entropy += math.Exp(-surprisal) * surprisal
	}
	indices := make([]int, len(logits))
	for index := range indices {
		indices[index] = index
	}
	sort.Slice(indices, func(left, right int) bool {
		leftLogit := logits[indices[left]]
		rightLogit := logits[indices[right]]
		if leftLogit == rightLogit {
			return indices[left] < indices[right]
		}
		return leftLogit > rightLogit
	})
	if n < len(indices) {
		indices = indices[:n]
	}
	itemFor := func(id tokenizer.TokenID) (nativeTokenLogProbability, error) {
		piece, err := pieces(id)
		if err != nil {
			return nativeTokenLogProbability{}, err
		}
		return nativeTokenLogProbability{
			ID:      id,
			Token:   piece,
			Bytes:   tokenBytes(piece),
			LogProb: float64(logits[int(id)]) - logNormalization,
		}, nil
	}
	selectedItem, err := itemFor(selected)
	if err != nil {
		return nativeTokenProbability{}, err
	}
	result := nativeTokenProbability{
		ID:          selectedItem.ID,
		Token:       selectedItem.Token,
		Bytes:       selectedItem.Bytes,
		TopLogProbs: make([]nativeTokenLogProbability, 0, len(indices)),
	}
	selectedLogProbability := selectedItem.LogProb
	result.LogProb = &selectedLogProbability
	result.Entropy = &entropy
	for _, index := range indices {
		item, itemErr := itemFor(tokenizer.TokenID(index))
		if itemErr != nil {
			return nativeTokenProbability{}, itemErr
		}
		result.TopLogProbs = append(result.TopLogProbs, item)
	}
	return result, nil
}

// sampledProbability renders the sampler's draw and ranked candidates. The
// native route uses vocabulary spellings, including controls. OpenAI uses
// the emitted piece for the draw, including when it is also a candidate.
func (h *Handler) sampledProbability(
	event modelapi.TokenEvent,
	selectedPiece string,
) (nativeTokenProbability, error) {
	pieces := h.host.tokenPiece
	if pieces == nil {
		return nativeTokenProbability{}, errors.New(
			"token probability text is unavailable",
		)
	}
	if !(event.SelectedProbability > 0 && event.SelectedProbability <= 1) {
		return nativeTokenProbability{}, errors.New("sampled token logprobs are unavailable")
	}
	if selectedPiece == "" {
		var err error
		selectedPiece, err = pieces(event.ID)
		if err != nil {
			return nativeTokenProbability{}, err
		}
	}
	selectedProbability := event.SelectedProbability
	result := nativeTokenProbability{
		ID:       event.ID,
		Token:    selectedPiece,
		Bytes:    tokenBytes(selectedPiece),
		Prob:     &selectedProbability,
		TopProbs: make([]nativeTokenProbabilityValue, 0, len(event.TopProbabilities)),
	}
	for _, item := range event.TopProbabilities {
		if !(item.Probability > 0 && item.Probability <= 1) {
			return nativeTokenProbability{}, errors.New("invalid sampled alternative probability")
		}
		itemPiece, itemBytes := result.Token, result.Bytes
		if tokenizer.TokenID(item.ID) != event.ID {
			var err error
			itemPiece, err = pieces(tokenizer.TokenID(item.ID))
			if err != nil {
				return nativeTokenProbability{}, err
			}
			itemBytes = tokenBytes(itemPiece)
		}
		result.TopProbs = append(result.TopProbs, nativeTokenProbabilityValue{
			ID:    tokenizer.TokenID(item.ID),
			Token: itemPiece,
			Bytes: itemBytes,
			Prob:  item.Probability,
		})
	}
	return result, nil
}

func measuredNativeTimings(
	promptTokens int,
	generatedTokens int,
	evaluation modelapi.PromptEvaluation,
	elapsed time.Duration,
) nativeCompletionTimings {
	result := nativeTimings(promptTokens, generatedTokens, elapsed)
	result.CacheN = evaluation.Cached
	result.PromptN = max(promptTokens-evaluation.Cached, 0)
	result.PromptMS = float64(evaluation.Duration) / float64(time.Millisecond)
	if result.PromptN > 0 && result.PromptMS > 0 {
		result.PromptPerTokenMS = result.PromptMS / float64(result.PromptN)
		result.PromptPerSecond = float64(result.PromptN) * 1000 / result.PromptMS
	}
	predictedDuration := max(elapsed-evaluation.Duration, 0)
	result.PredictedMS = float64(predictedDuration) / float64(time.Millisecond)
	if generatedTokens > 0 && result.PredictedMS > 0 {
		result.PredictedPerTokenMS = result.PredictedMS / float64(generatedTokens)
		result.PredictedPerSecond =
			float64(generatedTokens) * 1000 / result.PredictedMS
	}
	return result
}

func (h *Handler) streamNativeCompletion(
	response http.ResponseWriter,
	plan *nativeCompletionPlan,
) {
	flusher, ok := beginSSE(response)
	if !ok {
		return
	}
	stream := newSynchronizedSSE(response, flusher)
	stopHeartbeat := stream.startHeartbeat(
		plan.request.Context(),
		time.Duration(nativeSSEPingInterval(plan.body))*time.Second,
	)
	defer stopHeartbeat()
	resultIndex := 0
	for _, prompt := range plan.prompts {
		// Each result is generated while its client is there to read it.
		for completion := 0; completion < plan.body.NCmpl && stream.stopped() == nil; completion++ {
			result, err := plan.run(
				prompt,
				resultIndex,
				true,
				func(chunk nativeCompletionChunk) error {
					stream.write(chunk)
					return cmp.Or(plan.request.Context().Err(), stream.stopped())
				},
				func(progress nativePromptProgress) error {
					if !plan.body.ReturnProgress {
						return nil
					}
					stream.write(nativeCompletionChunk{
						Index:           resultIndex,
						Content:         "",
						Tokens:          []tokenizer.TokenID{},
						Stop:            false,
						IDSlot:          -1,
						TokensPredicted: 0,
						TokensEvaluated: progress.Processed,
						PromptProgress:  &progress,
					})
					return stream.stopped()
				},
			)
			if err != nil {
				emitGenerationError(stream.write, err)
				return
			}
			// native llama.cpp stream terminates with full metadata
			// envelope, but content and tokens in that final event are empty
			// because they were already delivered by partial events
			result.Content = ""
			result.Tokens = []tokenizer.TokenID{}
			var final any = result
			if len(plan.body.ResponseFields) > 0 {
				final = projectNativeResponse(result, plan.body.ResponseFields)
			}
			stream.write(final)
			resultIndex++
		}
	}
}
