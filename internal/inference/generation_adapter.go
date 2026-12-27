package inference

import (
	"context"
	"encoding/hex"
	"errors"
	"slices"
	"strings"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tokenizer"
)

func normalizeGenerateOptions(options *modelapi.GenerateOptions, maxStopSequences int) error {
	if options.MaxNewTokens < 0 {
		return errors.New("inference: max new tokens is negative")
	}
	if options.MinCacheReuse < 0 {
		return errors.New("inference: minimum cache reuse is negative")
	}
	if options.KeepTokens < -1 {
		return errors.New("inference: keep token count must be at least -1")
	}
	if options.DiscardTokens < 0 {
		return errors.New("inference: discard token count is negative")
	}
	if options.PenaltiesFrom < 0 {
		return errors.New("inference: the penalties' first token is negative")
	}
	if options.PostSamplingProbabilities < 0 {
		return errors.New("inference: post-sampling probability count is negative")
	}
	if err := validateStopSequences(options.StopSequences, maxStopSequences); err != nil {
		return err
	}
	if options.Sampler != nil {
		return nil
	}
	sampler, err := sampling.New(sampling.Config{})
	options.Sampler = sampler
	return err
}

// bindRequestState validates both options before changing the held runner.
// Scales are indexed by adapter ID, so different option orders share a key.
func (r heldRunner) bindRequestState(ctx context.Context, options modelapi.GenerateOptions) (func(*error), error) {
	c := options.Control
	if c == nil && !options.LoRAConfigured {
		return func(*error) {}, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if c != nil && (!r.SupportsControlVectors() || !c.Fits(r.spec.Architecture, len(r.weights.Layers), int(r.spec.EmbeddingLength))) {
		return nil, errors.New("inference: request control does not fit this model")
	}
	previous := r.control
	var saved []float32
	if options.LoRAConfigured {
		scales, err := validatedLoRAScales(len(r.loraAdapters), options.LoRA)
		if err != nil {
			return nil, err
		}
		saved = scales
		for i := range r.loraAdapters {
			saved[i], r.loraAdapters[i].scale = r.loraAdapters[i].scale, saved[i]
		}
	}
	if c != nil {
		r.control = c
	}

	// A cancelled private request must leave the last saved prompt intact,
	// even in a one-entry pool. Keep its owner until generation returns.
	var held *cachedPrompt
	if options.CachePrompt && len(r.promptCaches) > 0 && r.promptCaches[0] != nil && r.promptCaches[0].AdapterSignature != r.currentAdapterSignature() {
		held = r.promptCaches[0]
		r.promptCaches = slices.Delete(r.promptCaches, 0, 1)
	}
	return func(result *error) {
		r.control = previous
		for i, scale := range saved {
			r.loraAdapters[i].scale = scale
		}
		if held != nil {
			if *result != nil || len(r.promptCaches) == 0 || r.promptCaches[0] == nil || r.promptCaches[0].AdapterSignature == held.AdapterSignature {
				r.promptCaches = slices.Insert(r.promptCaches, 0, held)
			} else {
				r.promptCaches = slices.Insert(r.promptCaches, 1, held)
			}
			if err := r.trimPromptPool(max(r.promptCacheCapacity, 1)); err != nil {
				*result = errors.Join(*result, err)
			}
		}
	}, nil
}

func (r *Runner) requestStateID() string {
	key := r.currentAdapterSignature()
	if key == ([32]byte{}) {
		return ""
	}
	return hex.EncodeToString(key[:])
}

func tokenHistory(ids []tokenizer.TokenID) []int { return dtype.ConvertSlice[int](ids) }

// penaltyHistory is the history a generation's sampler penalizes: its tokens from options.PenaltiesFrom on.
func penaltyHistory(ids []tokenizer.TokenID, options modelapi.GenerateOptions) []int {
	return tokenHistory(ids[min(options.PenaltiesFrom, len(ids)):])
}

// deviceTopK is the top K a request's sampled rows come down from the card as (DeviceTopK), zero for whole rows: its
// sampler's bounded top K, where the request reads no row's probabilities and its sampler cuts to the top K first.
func deviceTopK(options modelapi.GenerateOptions, vocabulary int) int {
	if !options.DeviceTopK || options.PostSamplingProbabilities != 0 || options.Sampler == nil {
		return 0
	}
	limit, ok := options.Sampler.BoundedTopK()
	if !ok || limit <= 0 || limit > vocabulary || limit > int(tensor.MaxTopKPairs) {
		return 0
	}
	return limit
}

// deviceSelects reports whether the card may choose this runner's tokens from its raw logits: a greedy step's or span's
// argmax, the top K a sampled request draws from, a continuous batch's steps and Strata's round. A runner that excludes
// output tokens (an image model's codebook, NonTextGenerationRanges) masks them over the whole row the host reads
// (finalizeLogits), which no selection on the card sees, so its every token is chosen from that row (SQA-784).
func (r *Runner) deviceSelects() bool {
	return len(r.outputExclusions) == 0
}

// deviceGreedyOn reports whether a request on a device cache is chosen by the card's argmax, only the winning id
// crossing PCIe: a raw-greedy sampler, or one raw greedy but for a lazy grammar awaiting its trigger, which masks no
// token until a token triggers it (a tool request's tool call) and is asked again after each token. Callbacks receive
// TokenEvent without Logits, so callback users opt in via options.DeviceGreedy.
func (r *Runner) deviceGreedyOn(options modelapi.GenerateOptions) bool {
	return r.deviceSelects() && options.PostSamplingProbabilities == 0 &&
		(options.Sampler.IsRawGreedy() || options.Sampler.GreedyUntilTrigger()) &&
		(options.DeviceGreedy || (options.OnToken == nil && options.ShouldStop == nil))
}

// sampledTopK is deviceTopK for one request on the runner, zero where the card may not select (deviceSelects).
func (r *Runner) sampledTopK(options modelapi.GenerateOptions) uint32 {
	if !r.deviceSelects() {
		return 0
	}
	return uint32(deviceTopK(options, int(r.spec.VocabularySize)))
}

// sampleGenerationRow draws a row as sampleGenerationToken does, from its top-K candidates where the card cut it to
// them, which give the draw the whole row gives.
func (r *Runner) sampleGenerationRow(
	logits []float32,
	candidates []LogitCandidate,
	ids []tokenizer.TokenID,
	options modelapi.GenerateOptions,
) (modelapi.TokenEvent, error) {
	if candidates == nil {
		return sampleGenerationToken(logits, ids, options)
	}
	topIDs, topLogits := make([]int, len(candidates)), make([]float32, len(candidates))
	for index, candidate := range candidates {
		topIDs[index], topLogits[index] = int(candidate.ID), candidate.Logit
	}
	next, err := options.Sampler.SampleTopK(topIDs, topLogits, int(r.spec.VocabularySize), penaltyHistory(ids, options))
	return modelapi.TokenEvent{ID: tokenizer.TokenID(next)}, err
}

func sampleGenerationToken(
	logits []float32,
	ids []tokenizer.TokenID,
	options modelapi.GenerateOptions,
) (modelapi.TokenEvent, error) {
	history := penaltyHistory(ids, options)
	if options.PostSamplingProbabilities > 0 {
		result, err := options.Sampler.SampleWithHistoryProbabilities(
			logits, history, options.PostSamplingProbabilities,
		)
		return modelapi.TokenEvent{
			ID: tokenizer.TokenID(result.Token), Logits: logits,
			SelectedProbability: result.SelectedProbability,
			TopProbabilities:    result.Top,
		}, err
	}
	next, err := options.Sampler.SampleWithHistory(logits, history)
	return modelapi.TokenEvent{ID: tokenizer.TokenID(next), Logits: logits}, err
}

func (r *Runner) deliverGenerationToken(
	event *modelapi.TokenEvent,
	options modelapi.GenerateOptions,
	generatedText *strings.Builder,
) (bool, error) {
	if options.OnToken != nil || options.ShouldStop != nil || len(options.StopSequences) > 0 {
		var piece string
		var err error
		if options.TokenEventDecoder != nil {
			piece, err = options.TokenEventDecoder(event.ID)
		} else {
			piece, err = r.vocab.DecodePiece(event.ID, false)
		}
		if err != nil {
			return false, err
		}
		event.Piece = piece
		if options.OnToken != nil {
			if err := options.OnToken(*event); err != nil {
				return false, err
			}
		}
	}
	generatedText.WriteString(event.Piece)
	return options.ShouldStop != nil && options.ShouldStop(*event) ||
		!options.ContinueAfterEOG && r.vocab.IsEOG(event.ID) ||
		matchesStopSequence(generatedText.String(), options.StopSequences), nil
}
