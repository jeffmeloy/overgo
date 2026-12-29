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
	"overgo/internal/runrecord"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// Generate: performs correctness-first token generation and optionally reports
// each new token synchronously through OnToken. A decode step that fails (a
// cancellation) returns the prompt and the ids decoded before it with the
// error; with CachePrompt the decoded state stays cached for a continuation.
func (r *Runner) Generate(
	ctx context.Context,
	prompt string,
	options modelapi.GenerateOptions,
) ([]tokenizer.TokenID, string, error) {
	return r.GenerateWithRoutes(ctx, prompt, options, nil)
}

// GenerateWithRoutes is Generate with an optional record of the input rows committed
// through Strata's round. A failed request or one that takes no round leaves it empty.
func (r *Runner) GenerateWithRoutes(
	ctx context.Context, prompt string, options modelapi.GenerateOptions, routes *runrecord.StrataRoutes,
) ([]tokenizer.TokenID, string, error) {
	return r.generate(ctx, prompt, options, routes, nil)
}

type cacheSelection struct {
	selector CacheSelector
	reason   string
}

// GenerateWithSelector selects the prompt cache once, before consuming the first generated token. It uses
// private, plain decoding because prompt reuse and draft verification address the unabridged token sequence.
func (r *Runner) GenerateWithSelector(
	ctx context.Context, prompt string, options modelapi.GenerateOptions, selector CacheSelector,
) ([]tokenizer.TokenID, string, string, error) {
	if err := r.checkSelector(selector); err != nil {
		return nil, "", "", err
	}
	if options.MaxNewTokens <= 0 || options.StrataRound || r.card.strataRound {
		return nil, "", "", errors.New("inference: cache selection requires plain generation of at least one token")
	}
	options.CachePrompt, options.PlainDecode = false, true
	selection := cacheSelection{selector: selector}
	ids, text, err := r.generate(ctx, prompt, options, nil, &selection)
	return ids, text, selection.reason, err
}

func (r *Runner) generate(
	ctx context.Context, prompt string, options modelapi.GenerateOptions, routes *runrecord.StrataRoutes, selection *cacheSelection,
) ([]tokenizer.TokenID, string, error) {
	var collected *runrecord.StrataRoutes
	if routes != nil {
		*routes = runrecord.StrataRoutes{}
		collected = &runrecord.StrataRoutes{}
	}
	if r == nil || r.vocab == nil {
		return nil, "", errRunnerNil
	}
	if r.spec.Loop == nil && (options.LoopCount != 0 || options.LoopCache != "") {
		_, _, err := r.LoopProfile().Resolve(options.LoopCount, options.LoopCache)
		return nil, "", err
	}
	if options.ReasoningBudget != 0 {
		if err := r.prepareReasoning(&options); err != nil {
			return nil, "", err
		}
	}
	if options.Control != nil && !r.SupportsControlVectors() {
		return nil, "", errors.New("inference: this runner cannot bind a request control")
	}
	if options.StateEdit != nil {
		if r.spec.Loop != nil || selection != nil || options.SpeculativeDecode ||
			r.forwardProgram().Session == model.ForwardSessionEncoderDecoder {
			return nil, "", errors.New("inference: a recurrent state edit requires plain decoding")
		}
		var layers []uint32
		for layer := range r.spec.BlockCount {
			if r.spec.IsRecurrentLayer(layer) {
				layers = append(layers, layer)
			}
		}
		if !options.StateEdit.Fits(r.ModelID(), r.spec.SSMStateSize, r.spec.SSMTimeStepRank, layers) {
			return nil, "", errors.New("inference: recurrent edit does not fit this model")
		}
		options.PlainDecode = true
	}
	if r.forwardProgram().Operation == model.ForwardOperationEncoder {
		return nil, "", errors.New("inference: encoder-only models do not generate tokens")
	}
	if r.forwardProgram().Session == model.ForwardSessionEncoderDecoder {
		generated, _, _, err := r.GenerateEncoderDecoder(ctx, prompt, options)
		if err != nil {
			return nil, "", err
		}
		sourceIDs, err := r.promptTokenIDs(prompt, options)
		if err != nil {
			return nil, "", err
		}
		ids := append(slices.Clone(sourceIDs), generated...)
		text, err := r.vocab.Decode(ids, false)
		return ids, text, err
	}
	if r.spec.NonCausalAttention {
		return nil, "", errors.New("inference: non-causal models require diffusion generation")
	}
	if err := normalizeGenerateOptions(&options, r.runtimePolicy.Serving.Limits.StopSequences); err != nil {
		return nil, "", err
	}
	held, err := r.lockOpen()
	if err != nil {
		return nil, "", err
	}
	defer r.mu.Unlock()
	if r.spec.Loop != nil {
		held, err = held.withLoops(options.LoopCount, options.LoopCache)
		if err != nil {
			return nil, "", err
		}
	}
	ids, text, err := held.generateHeld(ctx, prompt, options, collected, selection)
	if err == nil && routes != nil {
		*routes = *collected
	}
	return ids, text, err
}

// generateHeld is Generate with the runner held.
func (r heldRunner) generateHeld(
	ctx context.Context,
	prompt string,
	options modelapi.GenerateOptions,
	routes *runrecord.StrataRoutes,
	selection *cacheSelection,
) (_ []tokenizer.TokenID, _ string, resultErr error) {
	// A runner opened for Strata's round decodes every request it takes through it (strataRoundOn).
	if r.card.strataRound && !r.strataTestOvergo {
		options.StrataRound = true
	}
	if options.StateEdit != nil && (options.StrataRound || r.windowsPlainDecode()) {
		return nil, "", errors.New("inference: a recurrent state edit requires plain decoding")
	}
	r.edit = options.StateEdit
	// A request that decodes through Strata's round reads its prompt into a sequence sized as Strata's session is.
	r.qsaStreamed = options.StrataRound && r.strataRoundModel()
	defer func() { r.qsaStreamed = false }()
	// A draft the runner was opened with, and its model's own next-token layer, speculate its greedy decoding unless the
	// request decodes plainly.
	options.SpeculativeDecode = !options.PlainDecode && (options.SpeculativeDecode || r.hyperDraft != nil || r.ownDraftLayer())
	restore, err := r.bindRequestState(ctx, options)
	if err != nil {
		return nil, "", err
	}
	defer restore(&resultErr)
	ids, err := r.promptTokenIDs(prompt, options)
	if err != nil {
		return nil, "", err
	}
	aloraID, aloraStart, err := r.activeALoRA(ids)
	if err != nil {
		return nil, "", err
	}
	if options.ProjectedInputs != nil && aloraID >= 0 {
		return nil, "", errors.New("inference: projected inputs cannot use invocation-activated LoRA")
	}
	var aloraScale float32
	if aloraID >= 0 {
		aloraScale = r.loraAdapters[aloraID].scale
		defer func() { r.loraAdapters[aloraID].scale = aloraScale }()
		options.CachePrompt = false
		if aloraStart < 0 {
			r.loraAdapters[aloraID].scale = 0
		}
	}
	keepTokens := effectiveKeepTokens(
		options.KeepTokens,
		len(ids),
		r.spec.ContextLength,
	)
	var hidden reference.Value
	var cache *KVCache
	var deviceCache *deviceKVCache
	var selectedPromptCache *cachedPrompt
	// A retained boundary ends after the media or before the last text turn.
	var boundary *deviceKVCache
	var projectionSignature projectionKey
	projectedOnDevice := options.ProjectedInputs != nil && r.deviceProjectable(*options.ProjectedInputs, len(ids))
	useDeviceCache := (options.ProjectedInputs == nil || projectedOnDevice) && aloraID < 0 && r.persistentDeviceCache()
	if r.loops != nil && !useDeviceCache {
		return nil, "", errLoopDevice
	}
	// deviceGreedy (deviceGreedyOn) keeps the prompt cache: it starts from a cached prefix and keeps its last state.
	awaitsTrigger := options.Sampler.GreedyUntilTrigger()
	deviceGreedy := useDeviceCache && r.deviceGreedyOn(options)
	if options.Lookup != nil && (!r.card.lookupBursts || !deviceGreedy || !r.strataRoundDrafter(options, deviceGreedy)) {
		return nil, "", errors.New("inference: lookup trials require a prepared greedy Strata round")
	}
	defer func() {
		if boundary != nil && !r.ownsDevicePromptCache(boundary) {
			resultErr = errors.Join(resultErr, boundary.Release())
		}
		if deviceCache != nil &&
			!r.ownsDevicePromptCache(deviceCache) {
			_ = deviceCache.Release()
		}
	}()
	// A request Strata's round decodes reads its prompt but the last token, which the round's first window reads alone
	// (generate.cpp's first_window), so its first token is the round's, as Strata's is; a projected prompt, whose
	// inputs name every token, is read whole.
	read := ids
	if useDeviceCache && options.MaxNewTokens > 0 && len(ids) > 1 && options.ProjectedInputs == nil && r.strataRoundOn(options, deviceGreedy) {
		read = ids[:len(ids)-1]
	}
	// needLogits: the read selects the first token from the prompt's last row.
	needLogits := len(read) == len(ids)
	// promptEvaluated reports the prompt read; a round request's once its round is set up for the first window.
	var promptEvaluated func() error
	if options.MaxNewTokens > 0 {
		promptStarted, err := processmeasure.Counter()
		if err != nil {
			return nil, "", err
		}
		cached := 0
		if options.ProjectedInputs != nil && (options.CachePrompt || projectedOnDevice) {
			if err := ctx.Err(); err != nil {
				return nil, "", err
			}
			if _, err := r.compileProjectedRequestPlan(len(ids), false, *options.ProjectedInputs); err != nil {
				return nil, "", err
			}
		}
		if options.ProjectedInputs != nil && options.CachePrompt && useDeviceCache {
			// External drafts and live windows need state beyond the projected KV.
			options.CachePrompt = !(r.hyperDraft != nil && r.deviceSpeculationReady(options) || options.StrataRound || r.windowsPlainDecode())
		}
		if options.ProjectedInputs != nil && options.CachePrompt {
			projectionSignature = r.projectionKey(*options.ProjectedInputs, len(ids))
			selectedPromptCache, cached = r.selectProjectedPromptCache(read, projectionSignature, options.MinCacheReuse, useDeviceCache, deviceGreedy)
		}
		if useDeviceCache {
			if selectedPromptCache != nil {
				deviceCache = selectedPromptCache.Device
				if cached < len(read) {
					// Return the old suffix before extending its boundary, so the
					// append can reuse the same allocation even under pressure.
					if err := deviceCache.Release(); err != nil {
						return nil, "", err
					}
					deviceCache = selectedPromptCache.Boundaries[0]
					r.promptCaches = slices.Delete(r.promptCaches, 0, 1)
				}
			} else if options.CachePrompt && options.ProjectedInputs == nil {
				deviceCache, cached, err = r.devicePromptPrefix(read, options, deviceGreedy, needLogits)
				if err != nil {
					return nil, "", err
				}
			}
			if cached < len(read) {
				var nextDevice *deviceKVCache
				var projected *modelapi.ProjectedInputs
				if projectedOnDevice {
					projected = options.ProjectedInputs
				}
				plan, planErr := r.decodeStepPlan(deviceGreedy, r.sampledTopK(options))
				if planErr != nil {
					return nil, "", planErr
				}
				if deviceCache == nil && options.CachePrompt {
					if err := r.releaseEvictedPromptCaches(); err != nil {
						return nil, "", err
					}
				}
				// A request that drafts reads its prompt into the draft's history, as Strata's drafter does, greedy or sampled.
				if r.hyperDraft != nil && r.deviceSpeculationReady(options) {
					if err := r.beginHyperDraftPromptLocked(ctx, len(read), cached, options.MaxNewTokens); err != nil {
						return nil, "", err
					}
					defer func() { r.hyperDraft.prompt = nil }()
				}
				// A round request that drafts reads its prompt into the round's drafter (mtp.cpp's prefill).
				if r.strataRoundDrafter(options, deviceGreedy) {
					if err := r.beginStrataDraftPromptLocked(ctx, len(read), cached); err != nil {
						return nil, "", err
					}
					defer func() { r.strataPrompt = nil }()
				}
				nextDevice, boundary, err = r.readDevicePromptLocked(ctx, plan, read, cached, options.MaxNewTokens, deviceCache, projected, options.CachePrompt)
				if r.hyperDraft != nil {
					err = errors.Join(err, r.hyperDraft.prompt.releaseStreams())
				}
				if r.strataPrompt != nil && r.strataPrompt.streams != nil {
					err = errors.Join(err, r.strataPrompt.streams.Release())
					r.strataPrompt.streams = nil
				}
				// The read lends the card memory it borrowed to the experts, which fill it while the request decodes.
				err = errors.Join(err, r.cuda.ReleasePromptMemory(context.WithoutCancel(ctx)))
				if nextDevice != nil {
					if cached > 0 && projected != nil {
						boundary = deviceCache
					}
					deviceCache = nextDevice
				}
			}
		} else if aloraID >= 0 && aloraStart >= 0 {
			r.loraAdapters[aloraID].scale = 0
			if aloraStart > 0 {
				_, cache, err = r.forwardCachedLocked(ctx, ids[:aloraStart], nil)
			}
			r.loraAdapters[aloraID].scale = aloraScale
			if err == nil {
				hidden, cache, err = r.forwardCachedLocked(ctx, ids[aloraStart:], cache)
			}
		} else if options.ProjectedInputs != nil {
			inputs := *options.ProjectedInputs
			if selectedPromptCache != nil {
				hidden, cache = selectedPromptCache.Hidden, selectedPromptCache.Cache
				if cached < len(ids) {
					cache, err = r.trimHostPromptKV(cache, uint32(cached))
					if err == nil && inputs.MultiAxisPositions != nil {
						cache.Position, err = projectedPositionAfter(*inputs.Span(0, cached).MultiAxisPositions, 0, false)
					}
					inputs = *projectedTail(inputs, cached, len(ids))
				}
			}
			if err == nil && cached < len(ids) {
				hidden, cache, err = r.forwardCachedWithProjectedInputsLocked(ctx, ids[cached:], cache, inputs)
			}
		} else if options.CachePrompt {
			selectedPromptCache, cached = r.selectPromptCache(
				ids,
				options.MinCacheReuse,
				false,
			)
			if selectedPromptCache == nil {
				hidden, cache, err = r.forwardCachedLocked(ctx, ids, nil)
			} else {
				// A restored entry keeps no hidden row, so a prompt equal to its
				// tokens trims like a shorter one.
				trim := cached < len(selectedPromptCache.Tokens) ||
					(cached == len(ids) && len(selectedPromptCache.Hidden.Data) == 0)
				if cached > 0 && trim && r.hasRecurrentCache() {
					cached = 0
				}
				if cached > 0 {
					hidden = selectedPromptCache.Hidden
					cache = selectedPromptCache.Cache
					if trim && selectedPromptCache.Decoded {
						// A decoded entry keeps only its last hidden row: keep the
						// shared KV and recompute at least the final requested token.
						if cached == len(ids) {
							cached--
						}
						hidden, cache = reference.Value{}, nil
						if cached > 0 {
							cache, err = r.trimHostPromptKV(selectedPromptCache.Cache, uint32(cached))
						}
					} else if trim {
						hidden, cache, err = r.trimHostPromptCache(
							hidden,
							cache,
							uint32(cached),
						)
					}
					if err == nil && cached < len(ids) {
						hidden, cache, err = r.forwardCachedLocked(ctx, ids[cached:], cache)
					}
				} else {
					hidden, cache, err = r.forwardCachedLocked(ctx, ids, nil)
				}
			}
		} else if !useDeviceCache {
			hidden, cache, err = r.forwardCachedLocked(ctx, ids, nil)
		}
		if err != nil {
			return nil, "", err
		}
		if selection != nil {
			if useDeviceCache {
				var next *deviceKVCache
				next, selection.reason, err = r.selectDeviceCache(ctx, deviceCache, selection.selector)
				if err == nil && next != deviceCache {
					err = deviceCache.Release()
					deviceCache = next
				}
			} else {
				cache, selection.reason, err = r.SelectCache(ctx, cache, selection.selector)
			}
			if err != nil {
				return nil, "", err
			}
		}
		if options.CachePrompt && (options.ProjectedInputs == nil || cached < len(read)) {
			nextPromptCache := &cachedPrompt{
				Tokens:              slices.Clone(read),
				Hidden:              hidden,
				Cache:               cache,
				Device:              deviceCache,
				AdapterSignature:    r.currentAdapterSignature(),
				ProjectionSignature: projectionSignature,
				HasProjection:       options.ProjectedInputs != nil,
			}
			if boundary != nil {
				nextPromptCache.Boundaries = []*deviceKVCache{boundary}
				boundary = nil
			}
			if storeErr := r.storePromptCache(
				nextPromptCache,
			); storeErr != nil {
				return nil, "", storeErr
			}
		}
		// An edited continuation cannot be reused as an unedited prompt,
		// even if the next request asks for the same edit.
		if options.ProjectedInputs != nil || r.edit != nil {
			options.CachePrompt = false
		}
		promptEvaluated = func() error {
			if options.OnPromptEvaluated == nil {
				return nil
			}
			finished, err := processmeasure.Counter()
			if err != nil {
				return err
			}
			options.OnPromptEvaluated(modelapi.PromptEvaluation{
				RequestState: r.requestStateID(),
				Tokens:       len(ids),
				Cached:       cached,
				Duration:     finished - promptStarted,
			})
			return nil
		}
		// A round request's prompt time ends once its round is set up, as Strata's ends after its refill.
		if needLogits {
			if err := promptEvaluated(); err != nil {
				return nil, "", err
			}
			promptEvaluated = nil
		}
	}
	if !useDeviceCache {
		ids, hidden, cache, err = r.generateCachedHost(
			ctx, ids, hidden, cache, options, false, keepTokens, options.DiscardTokens,
		)
		if options.CachePrompt {
			err = errors.Join(err, r.retainDecodedPromptCache(ids, hidden, cache, nil))
		}
		if err != nil {
			return ids, "", err
		}
		text, decodeErr := r.vocab.Decode(ids, false)
		return ids, text, decodeErr
	}

	// start is the tokens decoded before the loop below: those a speculation or the round decoded until a grammar
	// triggered.
	start, promptTokens := 0, len(ids)
	// A runner opened for Strata's decode round decodes a request through it (strata_round_generate.go); a tool request
	// until a token triggers its grammar, which chooses the rest below.
	if deviceCache != nil && options.MaxNewTokens > 0 && r.strataRoundOn(options, deviceGreedy) {
		var triggered bool
		ids, deviceCache, triggered, err = r.generateStrataRound(ctx, ids, deviceCache, options, promptEvaluated, routes)
		if !triggered || err != nil {
			if options.CachePrompt && deviceCache != nil {
				err = errors.Join(err, r.retainDecodedPromptCache(ids[:deviceCache.Tokens+1], reference.Value{}, nil, deviceCache))
			}
			if err != nil {
				return ids, "", err
			}
			decoded, decodeErr := r.vocab.Decode(ids, false)
			return ids, decoded, decodeErr
		}
		// The grammar the token triggered chooses the rest: the ids the round's cache does not hold are read for its
		// logits.
		next, err := r.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, ids[deviceCache.Tokens:], deviceCache, nil)
		if err != nil {
			return ids, "", err
		}
		previous := deviceCache
		deviceCache, deviceGreedy, start = next, false, len(ids)-promptTokens
		if !r.ownsDevicePromptCache(previous) {
			if err := previous.Release(); err != nil {
				return ids, "", err
			}
		}
	}
	// A greedy request verifies its drafts by the window's selections, a sampled one by drawing the window's rows.
	if deviceCache != nil && r.deviceSpeculationReady(options) {
		if err := r.startSpeculatingLocked(); err != nil {
			return nil, "", err
		}
		var speculatedText string
		var sampled bool
		ids, deviceCache, sampled, speculatedText, err = r.generateDeviceSpeculative(
			ctx, ids, deviceCache, options, !deviceGreedy,
		)
		if err != nil {
			// A failed span ends the request with the ids decoded so far, as a failed step does.
			return ids, "", err
		}
		if !sampled {
			// The last boundary holds every id before its pending ones, which a continuation forwards again.
			if options.CachePrompt && deviceCache != nil && int(deviceCache.Tokens) < len(ids) {
				err = r.retainDecodedPromptCache(ids[:deviceCache.Tokens+1], reference.Value{}, nil, deviceCache)
			}
			return ids, speculatedText, err
		}
		// The grammar a token triggered chooses the rest: the ids the boundary does not hold are read for its logits.
		next, err := r.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, ids[deviceCache.Tokens:], deviceCache, nil)
		if err != nil {
			return ids, "", err
		}
		previous := deviceCache
		deviceCache, deviceGreedy, start = next, false, len(ids)-promptTokens
		if !r.ownsDevicePromptCache(previous) {
			if err := previous.Release(); err != nil {
				return ids, "", err
			}
		}
	}

	// A QSA runner decodes through Strata's verifier: its steps are one-token windows over its sequence's live state,
	// into which the prompt read's state moves first.
	if r.windowsPlainDecode() && deviceCache != nil && start < options.MaxNewTokens-1 {
		live, liveErr := r.liveDeviceCache(ctx, deviceCache)
		if liveErr != nil {
			return ids, "", liveErr
		}
		if live != deviceCache && !r.ownsDevicePromptCache(deviceCache) {
			if err := deviceCache.Release(); err != nil {
				return ids, "", errors.Join(err, live.Release())
			}
		}
		deviceCache = live
	}
	var generatedText strings.Builder
	// loopErr: a failed step ends the loop with the ids decoded so far.
	var loopErr error
	for generatedIndex := start; generatedIndex < options.MaxNewTokens; generatedIndex++ {
		if generatedIndex > start {
			if options.ContextShift {
				var shiftedDeviceCache *deviceKVCache
				shiftedDeviceCache, err = r.compactDeviceCacheForAppend(
					ctx,
					deviceCache,
					1,
					keepTokens,
					options.DiscardTokens,
					r.ownsDevicePromptCache(deviceCache),
				)
				if err != nil {
					loopErr = err
					break
				}
				if shiftedDeviceCache != deviceCache {
					oldDeviceCache := deviceCache
					deviceCache = shiftedDeviceCache
					if !r.ownsDevicePromptCache(oldDeviceCache) {
						if releaseErr := oldDeviceCache.Release(); releaseErr != nil {
							loopErr = releaseErr
							break
						}
					}
				}
			}
			var nextDeviceCache *deviceKVCache
			// A sampled request draws from the card's top K while its sampler cuts to it first: a tool request's until its
			// grammar triggers, the whole row after.
			plan, planErr := r.decodeStepPlan(deviceGreedy, r.sampledTopK(options))
			step := []tokenizer.TokenID{ids[len(ids)-1]}
			switch {
			case planErr != nil:
				err = planErr
			case r.windowsPlainDecode():
				nextDeviceCache, err = r.forwardDeviceWindowLocked(ctx, plan, step, deviceCache)
			default:
				var next []*deviceKVCache
				appended := deviceBatchAppend{Tokens: step, Past: deviceCache}
				if next, err = r.consuming(generatedIndex).forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{appended}, plan); err == nil {
					nextDeviceCache = next[0]
				}
			}
			if err == nil {
				oldDeviceCache := deviceCache
				deviceCache = nextDeviceCache
				if !r.ownsDevicePromptCache(oldDeviceCache) {
					err = oldDeviceCache.Release()
				}
			} else if nextDeviceCache != nil {
				err = errors.Join(err, nextDeviceCache.Release())
			}
			if err != nil {
				loopErr = err
				break
			}
		}
		var event modelapi.TokenEvent
		if forced, ok := options.ForcedReasoningToken(); ok {
			event = modelapi.TokenEvent{ID: forced, Logits: deviceCache.Logits}
		} else if deviceGreedy {
			// Logits are the card's rows only where a check reads them back (deviceOutputPlan.rows).
			event = modelapi.TokenEvent{ID: deviceCache.Selected, Logits: deviceCache.Logits}
			if awaitsTrigger {
				if loopErr = options.Sampler.AcceptToken(int(event.ID)); loopErr != nil {
					break
				}
				// The next step reads logits, which the grammar a token triggered masks.
				deviceGreedy = r.deviceGreedyOn(options)
			}
		} else {
			var sampleErr error
			event, sampleErr = r.sampleGenerationRow(deviceCache.Logits, deviceCache.Candidates, ids, options)
			if sampleErr != nil {
				loopErr = sampleErr
				break
			}
		}
		event.Index = generatedIndex
		ids = append(ids, event.ID)
		stop, deliverErr := r.deliverGenerationToken(&event, options, &generatedText)
		if deliverErr != nil {
			loopErr = deliverErr
			break
		}
		if stop {
			break
		}
	}
	if options.CachePrompt {
		// A stopped generation keeps its state too, so a continuation resumes it.
		loopErr = errors.Join(loopErr, r.retainDecodedPromptCache(ids, reference.Value{}, nil, deviceCache))
	}
	if loopErr != nil {
		return ids, "", loopErr
	}
	text, err := r.vocab.Decode(ids, false)
	if err != nil {
		return nil, "", err
	}
	return ids, text, nil
}

func reusablePromptPrefix(cached, requested []tokenizer.TokenID, minimum int) int {
	if len(cached) == 0 || len(requested) == 0 {
		return 0
	}
	common := min(len(cached), len(requested))
	for index := 0; index < common; index++ {
		if cached[index] != requested[index] {
			common = index
			break
		}
	}
	if common < minimum {
		return 0
	}
	return common
}

func (r *Runner) hasRecurrentCache() bool {
	if r == nil {
		return false
	}
	for _, layer := range r.weights.Layers {
		if layer.Recurrent {
			return true
		}
	}
	return false
}

func (r *Runner) promptTokenIDs(prompt string, options modelapi.GenerateOptions) ([]tokenizer.TokenID, error) {
	if options.PromptTokenIDs == nil {
		ids, err := r.vocab.Encode(prompt, tokenizer.EncodeOptions{
			AddSpecial:   true,
			ParseSpecial: options.ParseSpecial,
		})
		if err != nil {
			return nil, err
		}
		if len(ids) == 0 {
			return nil, errors.New("inference: prompt produced no tokens")
		}
		return ids, nil
	}
	if len(options.PromptTokenIDs) == 0 {
		return nil, errors.New("inference: exact prompt token list is empty")
	}
	ids := slices.Clone(options.PromptTokenIDs)
	for index, id := range ids {
		if _, ok := r.vocab.Token(id); !ok {
			return nil, fmt.Errorf(
				"inference: prompt token %d has out-of-range ID %d",
				index,
				id,
			)
		}
	}
	return ids, nil
}

func validateStopSequences(stops []string, limit int) error {
	if limit <= 0 {
		return errors.New("inference: stop sequence limit is unavailable")
	}
	if len(stops) > limit {
		return fmt.Errorf("inference: stop sequence count exceeds %d", limit)
	}
	if slices.Contains(stops, "") {
		return errors.New("inference: stop sequence is empty")
	}
	return nil
}

func matchesStopSequence(text string, stops []string) bool {
	for _, stop := range stops {
		if strings.Contains(text, stop) {
			return true
		}
	}
	return false
}
