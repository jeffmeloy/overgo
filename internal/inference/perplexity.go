package inference

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/gguf"
	"overgo/internal/sequencescore"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// TokenScore: negative log-likelihood assigned to one observed token
type TokenScore struct {
	Position       int               `json:"position"`
	TokenID        tokenizer.TokenID `json:"token_id"`
	NegativeLogLik float64           `json:"negative_log_likelihood"`
}

// PerplexityResult summarizes teacher-forced next-token scoring
type PerplexityResult struct {
	TokenCount            int          `json:"token_count"`
	EvaluatedTokens       int          `json:"evaluated_tokens"`
	NegativeLogLikelihood float64      `json:"negative_log_likelihood"`
	Perplexity            float64      `json:"perplexity"`
	Scores                []TokenScore `json:"scores,omitempty"`
}

// PerplexityOptions: selects scoring convention; ContextSize zero scores
// every next token in one continuous context; positive size uses llama.cpp's
// disjoint-window convention and scores latter half of each full window
type PerplexityOptions struct {
	ContextSize int
}

// Perplexity: tokenizes text with model-default BOS/EOS behavior and evaluates
// every token after first under teacher forcing
func (r *Runner) Perplexity(ctx context.Context, text string) (PerplexityResult, error) {
	return r.PerplexityWithOptions(ctx, text, PerplexityOptions{})
}

// PerplexityWithOptions: evaluates teacher-forced next-token likelihoods
func (r *Runner) PerplexityWithOptions(
	ctx context.Context,
	text string,
	options PerplexityOptions,
) (PerplexityResult, error) {
	if r == nil || r.vocab == nil {
		return PerplexityResult{}, errRunnerNil
	}
	if text == "" {
		return PerplexityResult{}, errors.New("inference: perplexity text is empty")
	}
	ids, err := r.vocab.Encode(text, tokenizer.EncodeOptions{AddSpecial: true})
	if err != nil {
		return PerplexityResult{}, err
	}
	if len(ids) < 2 {
		return PerplexityResult{}, errors.New(
			"inference: perplexity requires at least two tokens including special tokens",
		)
	}
	if options.ContextSize < 0 {
		return PerplexityResult{}, errors.New("inference: perplexity context size is negative")
	}
	if options.ContextSize > int(r.spec.ContextLength) {
		return PerplexityResult{}, fmt.Errorf(
			"inference: perplexity context size %d exceeds model context length %d",
			options.ContextSize,
			r.spec.ContextLength,
		)
	}
	if options.ContextSize > 0 && options.ContextSize < 4 {
		return PerplexityResult{}, errors.New(
			"inference: windowed perplexity context size must be at least 4",
		)
	}

	held, err := r.lockOpen()
	if err != nil {
		return PerplexityResult{}, err
	}
	defer r.mu.Unlock()
	return held.perplexityWithOptionsHeld(ctx, ids, options)
}

// perplexityWithOptionsHeld is PerplexityWithOptions with the runner held.
func (r heldRunner) perplexityWithOptionsHeld(
	ctx context.Context,
	ids []tokenizer.TokenID,
	options PerplexityOptions,
) (PerplexityResult, error) {
	outputTable := r.outputTensor()
	result := PerplexityResult{
		TokenCount: len(ids),
	}
	if options.ContextSize == 0 {
		scores, negativeLogLik, scoreErr := r.scoreTokenWindow(
			ctx,
			ids,
			1,
			0,
			outputTable,
		)
		if scoreErr != nil {
			return PerplexityResult{}, scoreErr
		}
		result.Scores = scores
		result.NegativeLogLikelihood = -negativeLogLik.LogProbability
	} else {
		contextSize := options.ContextSize
		if len(ids) < 2*contextSize {
			return PerplexityResult{}, fmt.Errorf(
				"inference: windowed perplexity needs at least %d tokens, got %d",
				2*contextSize,
				len(ids),
			)
		}
		windowCount := len(ids) / contextSize
		firstTarget := contextSize/2 + 1
		result.Scores = make(
			[]TokenScore,
			0,
			windowCount*(contextSize-firstTarget),
		)
		for window := range windowCount {
			offset := window * contextSize
			windowIDs := ids[offset : offset+contextSize]
			if r.vocab.AddBOS {
				windowIDs = slices.Clone(windowIDs)
				windowIDs[0] = r.vocab.BOS
			}
			scores, continuation, scoreErr := r.scoreTokenWindow(
				ctx,
				windowIDs,
				firstTarget,
				offset,
				outputTable,
			)
			if scoreErr != nil {
				return PerplexityResult{}, fmt.Errorf(
					"inference: perplexity window %d: %w",
					window,
					scoreErr,
				)
			}
			result.Scores = append(result.Scores, scores...)
			result.NegativeLogLikelihood -= continuation.LogProbability
		}
	}
	result.EvaluatedTokens = len(result.Scores)
	result.Perplexity = math.Exp(
		result.NegativeLogLikelihood / float64(result.EvaluatedTokens),
	)
	if math.IsNaN(result.Perplexity) || math.IsInf(result.Perplexity, 0) {
		return PerplexityResult{}, errors.New("inference: perplexity is not finite")
	}
	return result, nil
}

// TokenizerID hashes the GGUF tokenizer metadata including byte tokens,
// merge ranks and special-token settings, independent of tensor precision.
func (r *Runner) TokenizerID() (artifact.ID, error) {
	if r == nil || r.file == nil {
		return artifact.ID{}, errRunnerNil
	}
	var entries []gguf.Metadata
	for _, m := range r.file.Metadata {
		if strings.HasPrefix(m.Key, "tokenizer.") || m.Key == tokenizer.MetadataEOSTokenIDs {
			entries = append(entries, m)
		}
	}
	if len(entries) == 0 {
		return artifact.ID{}, errors.New("inference: no tokenizer metadata")
	}
	slices.SortFunc(entries, func(a, b gguf.Metadata) int { return strings.Compare(a.Key, b.Key) })
	h, err := artifact.NewHasher(artifact.KindTokenizer)
	if err != nil {
		return artifact.ID{}, err
	}
	if err := gguf.Write(h, entries, nil, gguf.WriteOptions{}); err != nil {
		return artifact.ID{}, err
	}
	id, _ := h.ID()
	return id, nil
}

// TeacherLogits reads the same next-token rows as continuous perplexity,
// including the full vocabulary for distribution comparisons.
func (r *Runner) TeacherLogits(ctx context.Context, ids []tokenizer.TokenID) ([]float32, error) {
	if r == nil || len(ids) < 2 || len(ids) > int(r.spec.ContextLength) {
		return nil, errors.New("inference: invalid teacher sequence length")
	}
	held, err := r.lockOpen()
	if err != nil {
		return nil, err
	}
	defer r.mu.Unlock()
	logits, err := held.teacherRows(ctx, ids, held.outputTensor())
	return logits.Data, err
}

func (r heldRunner) teacherRows(ctx context.Context, ids []tokenizer.TokenID, outputInfo gguf.TensorInfo) (reference.Value, error) {
	hidden, _, err := r.forwardCachedLocked(ctx, ids[:len(ids)-1], nil)
	if err != nil {
		return reference.Value{}, err
	}
	logits, err := r.logitsBatch(ctx, outputInfo, hidden)
	if err != nil {
		return reference.Value{}, err
	}
	vocabularySize := uint64(r.vocab.Len())
	if !tensor.IsMatrix(logits.Shape, vocabularySize, uint64(len(ids)-1)) {
		return reference.Value{}, fmt.Errorf(
			"inference: logits shape %v is incompatible",
			logits.Shape.Slice(),
		)
	}
	return logits, nil
}

func (r heldRunner) scoreTokenWindow(
	ctx context.Context,
	ids []tokenizer.TokenID,
	firstTarget int,
	globalOffset int,
	outputInfo gguf.TensorInfo,
) ([]TokenScore, sequencescore.Score, error) {
	if firstTarget < 1 || firstTarget >= len(ids) {
		return nil, sequencescore.Score{}, errors.New("invalid first target position")
	}
	logits, err := r.teacherRows(ctx, ids, outputInfo)
	if err != nil {
		return nil, sequencescore.Score{}, err
	}
	scores := make([]TokenScore, 0, len(ids)-firstTarget)
	var continuation sequencescore.Accumulator
	for targetPosition := firstTarget; targetPosition < len(ids); targetPosition++ {
		logitPosition := targetPosition - 1
		row := logits.RowView(uint64(logitPosition))
		value, scoreErr := negativeLogProbability(
			row.Data,
			int(ids[targetPosition]),
		)
		if scoreErr != nil {
			return nil, sequencescore.Score{}, fmt.Errorf(
				"score token at position %d: %w",
				globalOffset+targetPosition,
				scoreErr,
			)
		}
		if err := continuation.Observe(-value); err != nil {
			return nil, sequencescore.Score{}, err
		}
		scores = append(scores, TokenScore{
			Position:       globalOffset + targetPosition,
			TokenID:        ids[targetPosition],
			NegativeLogLik: value,
		})
	}
	result, err := continuation.Result()
	return scores, result, err
}

func (r heldRunner) logitsBatch(
	ctx context.Context,
	outputInfo gguf.TensorInfo,
	hidden reference.Value,
) (reference.Value, error) {
	rows, valid := r.spec.SequenceRows(hidden)
	if !valid {
		return reference.Value{}, errors.New("inference: batched logits require embedding-by-token hidden states")
	}
	tokenCount := int(rows)
	if !r.hasPreloadedWeights() {
		shape := tensor.MustShape(uint64(r.spec.VocabularySize), rows)
		capacity, valid := checked.MulInt(tokenCount, int(r.spec.VocabularySize))
		if !valid {
			return reference.Value{}, errors.New("inference: batched logits shape is too large")
		}
		result := make([]float32, 0, capacity)
		for token := range tokenCount {
			// Use the served host head, including any active output adapter.
			logits, err := r.logits(ctx, outputInfo, hidden.RowView(uint64(token)).Data)
			if err != nil {
				return reference.Value{}, err
			}
			result = append(result, logits...)
		}
		return reference.Value{Shape: shape, Data: result}, nil
	}
	runtime := r.newInferenceGraphRuntime(ctx)
	input := runtime.input("perplexity.logits.input", hidden)
	return r.graphLogitsBatch(runtime, outputInfo, input, rows)
}

func (r heldRunner) graphLogitsBatch(runtime *inferenceGraphRuntime, outputInfo gguf.TensorInfo, input *tensor.Tensor, rows uint64) (reference.Value, error) {
	shape := tensor.MustShape(uint64(r.spec.VocabularySize), rows)
	table, err := runtime.weight(outputInfo)
	if err != nil {
		return reference.Value{}, err
	}
	if r.spec.Loop != nil && outputInfo.Type == gguf.DTypeBF16 {
		input = runtime.builder.BF16Round(input)
	}
	output := runtime.builder.MulMat(table, input)
	if r.weights.OutputBias != nil {
		bias, biasErr := runtime.weight(*r.weights.OutputBias)
		if biasErr != nil {
			return reference.Value{}, biasErr
		}
		output = runtime.builder.Add(output, bias)
	}
	if scale := r.spec.OutputLogitMultiplier(); scale != 1 {
		output = runtime.builder.Scale(output, scale)
	}
	if err := runtime.builder.Err(); err != nil {
		return reference.Value{}, err
	}
	results, err := runtime.execute(output)
	if err != nil {
		return reference.Value{}, err
	}
	result := results[output]
	if _, unheld := reference.BorrowedValue(result.Shape, result.Data); !result.Shape.Equal(shape) || unheld != nil {
		return reference.Value{}, errors.Join(unheld, errors.New("inference: batched logits output is incompatible"))
	}
	result.Data = r.finalizeLogits(result.Data)
	return result, nil
}

func negativeLogProbability(logits []float32, target int) (float64, error) {
	normalizer, err := LogNormalizer(logits)
	if err != nil {
		return 0, err
	}
	return negativeLogProbabilityNormalized(logits, normalizer, target)
}

// LogNormalizer is the log of the softmax denominator over one logits
// row, the term every candidate scored from that row shares: a choice
// suite reads several candidates off the prompt's final row, and the
// full-vocabulary pass over the row is paid once for all of them.
func LogNormalizer(logits []float32) (float64, error) {
	if len(logits) == 0 {
		return 0, errors.New("invalid logits")
	}
	maximum := -math.MaxFloat64
	for _, value := range logits {
		converted := float64(value)
		if math.IsNaN(converted) {
			return 0, errors.New("logits contain NaN")
		}
		maximum = max(maximum, converted)
	}
	var exponentialSum float64
	for _, value := range logits {
		exponentialSum += math.Exp(float64(value) - maximum)
	}
	if !checked.PositiveFinite64(exponentialSum) {
		return 0, errors.New("logits have no finite probability mass")
	}
	return maximum + math.Log(exponentialSum), nil
}

// negativeLogProbabilityNormalized scores one target against a row whose
// log normalizer is already known.
func negativeLogProbabilityNormalized(logits []float32, normalizer float64, target int) (float64, error) {
	if len(logits) == 0 || target < 0 || target >= len(logits) {
		return 0, errors.New("invalid logits or target")
	}
	result := normalizer - float64(logits[target])
	if !checked.Finite64(result) {
		return 0, errors.New("negative log-likelihood is not finite")
	}
	return result, nil
}
