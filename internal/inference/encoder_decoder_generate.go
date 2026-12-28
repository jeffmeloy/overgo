package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// GenerateEncoderDecoder: source text to decoder tokens and resumable session.
func (r *Runner) GenerateEncoderDecoder(
	ctx context.Context,
	source string,
	options modelapi.GenerateOptions,
) ([]tokenizer.TokenID, string, *EncoderDecoderSession, error) {
	if r == nil || r.vocab == nil {
		return nil, "", nil, errRunnerNil
	}
	if r.forwardProgram().Session != model.ForwardSessionEncoderDecoder {
		return nil, "", nil, errors.New("inference: generation requires a compiled encoder-decoder program")
	}
	if err := normalizeGenerateOptions(&options, r.runtimePolicy.Serving.Limits.StopSequences); err != nil {
		return nil, "", nil, err
	}
	if options.ReasoningBudget != 0 {
		return nil, "", nil, errors.New("inference: encoder-decoder generation cannot enforce a reasoning budget")
	}
	if options.ProjectedInputs != nil {
		return nil, "", nil, errors.New("inference: encoder-decoder generation does not accept projected decoder inputs")
	}
	sourceIDs, err := r.promptTokenIDs(source, options)
	if err != nil {
		return nil, "", nil, err
	}
	startID := tokenizer.TokenID(r.spec.DecoderStartTokenID)
	if startID < 0 || int(startID) >= r.vocab.Len() {
		return nil, "", nil, errors.New("inference: decoder start token is out of range")
	}

	held, err := r.lockOpen()
	if err != nil {
		return nil, "", nil, err
	}
	defer r.mu.Unlock()
	return held.generateEncoderDecoderHeld(ctx, options, sourceIDs, startID)
}

// generateEncoderDecoderHeld is GenerateEncoderDecoder with the runner held.
func (r heldRunner) generateEncoderDecoderHeld(
	ctx context.Context,
	options modelapi.GenerateOptions,
	sourceIDs []tokenizer.TokenID,
	startID tokenizer.TokenID,
) (_ []tokenizer.TokenID, _ string, _ *EncoderDecoderSession, resultErr error) {
	restore, err := r.bindRequestState(ctx, options)
	if err != nil {
		return nil, "", nil, err
	}
	defer restore(&resultErr)

	promptStarted, err := processmeasure.Counter()
	if err != nil {
		return nil, "", nil, err
	}
	var encoder reference.Value
	cached := 0
	if options.CachePrompt {
		if selected, reused := r.selectEncoderSourceCache(sourceIDs, options.MinCacheReuse); selected != nil {
			encoder = selected.Hidden
			cached = reused
		}
	}
	if cached == 0 {
		encoder, err = r.forwardEncoderLocked(ctx, sourceIDs)
		if err != nil {
			return nil, "", nil, err
		}
		if options.CachePrompt {
			if err := r.storePromptCache(&cachedPrompt{
				Tokens:           slices.Clone(sourceIDs),
				Hidden:           encoder,
				AdapterSignature: r.currentAdapterSignature(),
			}); err != nil {
				return nil, "", nil, err
			}
		}
	}
	if options.OnPromptEvaluated != nil {
		finished, err := processmeasure.Counter()
		if err != nil {
			return nil, "", nil, err
		}
		options.OnPromptEvaluated(modelapi.PromptEvaluation{
			RequestState: r.requestStateID(),
			Tokens:       len(sourceIDs), Cached: cached, Duration: finished - promptStarted,
		})
	}
	session := &EncoderDecoderSession{Encoder: encoder}
	if options.MaxNewTokens == 0 {
		return []tokenizer.TokenID{}, "", session, nil
	}

	history := []tokenizer.TokenID{startID}
	pending := startID
	generated := make([]tokenizer.TokenID, 0, options.MaxNewTokens)
	var generatedText strings.Builder
	keepTokens := effectiveKeepTokens(options.KeepTokens, 1, r.spec.ContextLength)
	for generatedIndex := range options.MaxNewTokens {
		if session.Cache != nil {
			shifted, shiftErr := r.cacheForAppendKeeping(
				session.Cache, 1, options.ContextShift, keepTokens, options.DiscardTokens,
			)
			if shiftErr != nil {
				return nil, "", nil, shiftErr
			}
			session = &EncoderDecoderSession{Encoder: session.Encoder, Cache: shifted}
		}
		logitRows, nextSession, decodeErr := r.decodeEncoderDecoderLocked(
			ctx, session, []tokenizer.TokenID{pending},
		)
		if decodeErr != nil {
			return nil, "", nil, decodeErr
		}
		session = nextSession
		logits := logitRows.LastRowView().Data
		if len(logits) != r.vocab.Len() {
			return nil, "", nil, errors.New("inference: decoder logits shape is incompatible")
		}
		event, sampleErr := sampleGenerationToken(logits, history, options)
		if sampleErr != nil {
			return nil, "", nil, sampleErr
		}
		event.Index = generatedIndex
		generated = append(generated, event.ID)
		history = append(history, event.ID)
		pending = event.ID
		stop, deliverErr := r.deliverGenerationToken(&event, options, &generatedText)
		if deliverErr != nil {
			return nil, "", nil, deliverErr
		}
		if stop {
			break
		}
	}
	shifted, shiftErr := r.cacheForAppendKeeping(
		session.Cache, 1, options.ContextShift, keepTokens, options.DiscardTokens,
	)
	if shiftErr != nil {
		return nil, "", nil, shiftErr
	}
	session = &EncoderDecoderSession{Encoder: session.Encoder, Cache: shifted}
	_, session, err = r.decodeEncoderDecoderLocked(ctx, session, []tokenizer.TokenID{pending})
	if err != nil {
		return nil, "", nil, err
	}
	text, err := r.vocab.Decode(generated, false)
	if err != nil {
		return nil, "", nil, fmt.Errorf("inference: decode output: %w", err)
	}
	return generated, text, session, nil
}
