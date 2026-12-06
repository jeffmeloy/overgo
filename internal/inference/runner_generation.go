package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/model"
	"overgo/internal/processmeasure"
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
	options GenerateOptions,
) ([]tokenizer.TokenID, string, error) {
	if r == nil || r.vocab == nil {
		return nil, "", errRunnerNil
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
	if err := r.lockOpen(); err != nil {
		return nil, "", err
	}
	defer r.mu.Unlock()
	// A runner opened for Strata's round decodes every request it takes through it (strataRoundOn).
	if r.strataDraft != nil && !r.strataTestOvergo {
		options.StrataRound = true
	}
	// A request that decodes through Strata's round reads its prompt into a sequence sized as Strata's session is.
	r.qsaStreamed = options.StrataRound && r.strataRoundModel()
	defer func() { r.qsaStreamed = false }()
	// A draft the runner was opened with, and its model's own next-token layer, speculate its greedy decoding unless the
	// request decodes plainly.
	options.SpeculativeDecode = !options.PlainDecode && (options.SpeculativeDecode || r.hyperDraft != nil || r.ownDraftLayer())
	restoreLoRA, err := r.applyGenerationLoRA(&options)
	if err != nil {
		return nil, "", err
	}
	defer restoreLoRA()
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
	// boundary is the cache before the prompt's last turn, which its entry keeps (nil where it keeps none).
	var boundary *deviceKVCache
	var projectionSignature [32]byte
	if options.ProjectedInputs != nil {
		projectionSignature = projectedInputsSignature(*options.ProjectedInputs)
	}
	// A projected prompt the device reads as the host does is read on the device, and its answer decoded there, as a
	// text prompt's is. No entry keeps its cache, since an entry is found by tokens an image's placeholders do not
	// tell apart.
	projectedOnDevice := options.ProjectedInputs != nil && r.deviceProjectable(*options.ProjectedInputs, len(ids))
	if projectedOnDevice {
		if _, err := r.compileProjectedRequestPlan(len(ids), false, *options.ProjectedInputs); err != nil {
			return nil, "", err
		}
	}
	useDeviceCache := (options.ProjectedInputs == nil || projectedOnDevice) && aloraID < 0 && r.persistentDeviceCache()
	options.CachePrompt = options.CachePrompt && !(useDeviceCache && projectedOnDevice)
	// deviceGreedy: raw-greedy decode selects on device; only the winning
	// token id crosses PCIe. Callbacks receive TokenEvent without Logits, so
	// callback users must opt in via options.DeviceGreedy.
	// It keeps the prompt cache: it starts from a cached prefix and keeps its last state.
	// A lazy grammar awaiting its trigger masks no token, so its request selects on the device until a token triggers
	// it (a tool request's tool call), and samples under it after: on device every token, Flash-Next's agent turns
	// decoded a token a forward at about a third of the chat's rate.
	awaitsTrigger := options.Sampler.GreedyUntilTrigger()
	deviceGreedy := useDeviceCache &&
		options.PostSamplingProbabilities == 0 && (options.Sampler.IsRawGreedy() || awaitsTrigger) &&
		(options.DeviceGreedy || (options.OnToken == nil && options.ShouldStop == nil))
	defer func() {
		if deviceCache != nil &&
			!r.ownsDevicePromptCache(deviceCache) {
			_ = deviceCache.Release(context.Background())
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
		if useDeviceCache {
			var retainedPrefix *deviceKVCache
			if options.CachePrompt {
				selectedPromptCache, cached = r.selectPromptCache(
					read,
					options.MinCacheReuse,
					true,
				)
			}
			if selectedPromptCache != nil {
				if cached > 0 &&
					cached < len(selectedPromptCache.Tokens) &&
					r.promptCacheCapacity > 1 {
					// device suffix view would mutate selected entry
					// Preserve independent multi-entry caches and evaluate
					// divergent prompt from scratch
					selectedPromptCache = nil
					cached = 0
				}
				// A recurrent state cannot step back a token: the prompt reads on from the entry's longest boundary
				// within it, or from its start.
				if cached > 0 &&
					cached < len(selectedPromptCache.Tokens) &&
					r.hasRecurrentCache() {
					if cached, err = r.readFromPromptBoundary(ctx, selectedPromptCache, cached); err != nil {
						return nil, "", err
					}
				}
				hasGreedySelection := deviceGreedy &&
					selectedPromptCache.Device != nil &&
					selectedPromptCache.Device.Selection.Pointer != 0 &&
					cached == len(selectedPromptCache.Tokens) &&
					!(r.hyperDraft != nil && r.deviceSpeculationReady(options))
				// Device greedy selects from the prompt's last token: reuse an exact entry that
				// already holds its device selection; otherwise a recurrent state cannot step
				// back a token and reads the prompt again.
				if deviceGreedy && needLogits && cached == len(read) && !hasGreedySelection {
					cached = 0
				}
				if cached > 0 {
					retainedPrefix = selectedPromptCache.Device
					if cached < len(selectedPromptCache.Tokens) {
						base := cached
						// retained logits describe old final token
						// For exact shorter prompt, reevaluate its final
						// token from preceding cache entry
						if needLogits && cached == len(read) {
							base--
						}
						if base == 0 {
							cached = 0
							retainedPrefix = nil
						} else if trimErr := trimDeviceCacheSuffix(
							retainedPrefix,
							uint32(base),
							r.program.Decode.Session, r.cacheType,
						); trimErr != nil {
							return nil, "", trimErr
						} else {
							selectedPromptCache.Tokens = slices.Clone(read[:base])
							cached = base
						}
					}
				}
			}
			hasGreedySelection := deviceGreedy &&
				retainedPrefix != nil &&
				retainedPrefix.Selection.Pointer != 0 &&
				!(r.hyperDraft != nil && r.deviceSpeculationReady(options))
			if needLogits && cached == len(read) &&
				retainedPrefix != nil &&
				!hasGreedySelection &&
				len(retainedPrefix.Logits) == 0 {
				if cached <= 1 {
					cached = 0
					retainedPrefix = nil
				} else if trimErr := trimDeviceCacheSuffix(
					retainedPrefix,
					uint32(cached-1),
					r.program.Decode.Session, r.cacheType,
				); trimErr != nil {
					return nil, "", trimErr
				} else {
					cached--
					selectedPromptCache.Tokens = slices.Clone(read[:cached])
				}
			}
			if cached == len(read) && (!needLogits || hasGreedySelection || (!deviceGreedy && len(retainedPrefix.Logits) > 0)) {
				deviceCache = retainedPrefix
			} else {
				deviceCache = retainedPrefix
				var nextDevice *deviceKVCache
				var projected *ProjectedInputs
				if projectedOnDevice {
					projected = options.ProjectedInputs
				}
				plan, planErr := r.decodeStepPlan(deviceGreedy, r.sampledTopK(options))
				if planErr != nil {
					return nil, "", planErr
				}
				if retainedPrefix == nil && options.CachePrompt {
					if err := r.releaseEvictedPromptCaches(ctx); err != nil {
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
				nextDevice, boundary, err = r.readDevicePromptLocked(ctx, plan, read, cached, options.MaxNewTokens, retainedPrefix, projected, options.CachePrompt)
				if r.hyperDraft != nil {
					err = errors.Join(err, r.hyperDraft.prompt.releaseStreams(context.WithoutCancel(ctx)))
				}
				if r.strataPrompt != nil && r.strataPrompt.streams != nil {
					err = errors.Join(err, r.strataPrompt.streams.Release(context.WithoutCancel(ctx)))
					r.strataPrompt.streams = nil
				}
				// The read lends the card memory it borrowed to the experts, which fill it while the request decodes.
				err = errors.Join(err, r.cuda.ReleasePromptMemory(context.WithoutCancel(ctx)))
				if err == nil {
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
			if options.CachePrompt {
				selectedPromptCache, cached = r.selectProjectedPromptCache(
					ids, projectionSignature, options.MinCacheReuse,
				)
			}
			if selectedPromptCache != nil {
				hidden = selectedPromptCache.Hidden
				cache = selectedPromptCache.Cache
			} else {
				inputs := *options.ProjectedInputs
				hidden, cache, err = r.forwardCachedWithProjectedInputsLocked(ctx, ids, nil, inputs)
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
		if options.CachePrompt {
			nextPromptCache := &cachedPrompt{
				Tokens:              slices.Clone(read),
				Hidden:              hidden,
				Cache:               cache,
				Device:              deviceCache,
				LoRASignature:       r.currentLoRASignature(),
				ProjectionSignature: projectionSignature,
				HasProjection:       options.ProjectedInputs != nil,
			}
			if boundary != nil {
				nextPromptCache.Boundaries = []*deviceKVCache{boundary}
			}
			if storeErr := r.storePromptCache(
				ctx,
				nextPromptCache,
			); storeErr != nil {
				return nil, "", storeErr
			}
			selectedPromptCache = nextPromptCache
		}
		promptEvaluated = func() error {
			if options.OnPromptEvaluated == nil {
				return nil
			}
			finished, err := processmeasure.Counter()
			if err != nil {
				return err
			}
			options.OnPromptEvaluated(PromptEvaluation{
				Tokens:   len(ids),
				Cached:   cached,
				Duration: finished - promptStarted,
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
		if options.CachePrompt && options.ProjectedInputs == nil {
			err = errors.Join(err, r.retainDecodedPromptCache(context.WithoutCancel(ctx), ids, hidden, cache, nil))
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
		ids, deviceCache, triggered, err = r.generateStrataRound(ctx, ids, deviceCache, options, promptEvaluated)
		if !triggered || err != nil {
			if options.CachePrompt && deviceCache != nil {
				err = errors.Join(err, r.retainDecodedPromptCache(context.WithoutCancel(ctx), ids[:deviceCache.Tokens+1], reference.Value{}, nil, deviceCache))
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
			if err := previous.Release(ctx); err != nil {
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
				err = r.retainDecodedPromptCache(context.WithoutCancel(ctx), ids[:deviceCache.Tokens+1], reference.Value{}, nil, deviceCache)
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
			if err := previous.Release(ctx); err != nil {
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
			if err := deviceCache.Release(ctx); err != nil {
				return ids, "", errors.Join(err, live.Release(context.Background()))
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
						if releaseErr := oldDeviceCache.Release(ctx); releaseErr != nil {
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
				if next, err = r.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{appended}, plan); err == nil {
					nextDeviceCache = next[0]
				}
			}
			if err == nil {
				oldDeviceCache := deviceCache
				deviceCache = nextDeviceCache
				if !r.ownsDevicePromptCache(oldDeviceCache) {
					err = oldDeviceCache.Release(ctx)
				}
			} else if nextDeviceCache != nil {
				_ = nextDeviceCache.Release(context.Background())
			}
			if err != nil {
				loopErr = err
				break
			}
		}
		var event TokenEvent
		if deviceGreedy {
			event = TokenEvent{ID: deviceCache.Selected}
			if awaitsTrigger {
				if loopErr = options.Sampler.AcceptToken(int(event.ID)); loopErr != nil {
					break
				}
				// The next step reads logits, which the grammar a token triggered masks.
				deviceGreedy = options.Sampler.GreedyUntilTrigger()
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
		loopErr = errors.Join(loopErr, r.retainDecodedPromptCache(context.WithoutCancel(ctx), ids, reference.Value{}, nil, deviceCache))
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

func (r *Runner) promptTokenIDs(prompt string, options GenerateOptions) ([]tokenizer.TokenID, error) {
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
