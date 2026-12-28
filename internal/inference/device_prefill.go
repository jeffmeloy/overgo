package inference

import (
	"context"
	"errors"
	"math"
	"slices"

	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tokenizer"
)

// prefillDeviceCachedLocked appends prompt chunks and retains final-position outputs.
// Only a memory refusal before execution reduces a chunk and retries it.
// The caller retains ownership of the supplied prefix on every exit.
func (r heldRunner) prefillDeviceCachedLocked(ctx context.Context, appendInput deviceBatchAppend, plan deviceOutputPlan, chunk int) (_ *deviceKVCache, err error) {
	if chunk <= 0 || len(appendInput.Tokens) == 0 || plan.span() {
		return nil, errors.New("inference: bounded prefill requires tokens, a positive chunk and final-position output")
	}
	past := appendInput.Past
	defer func() {
		if err != nil && past != appendInput.Past {
			err = errors.Join(err, past.Release())
		}
	}()
	// The prompt's cache is sized for the whole prompt at its first chunk: a later chunk that outgrew its page would
	// allocate a new storage beside the one it replaces, and near the context limit that pair outgrows the card at any
	// chunk size (Flash-Next at 129K tokens: 14.5 GB beside 7.3 GB, so the chunks fell to one token each).
	reserve := uint32(len(appendInput.Tokens))
	if past != nil {
		reserve += past.Tokens
	}
	reserve = max(reserve, appendInput.Reserve)
	for remaining := appendInput.Tokens; len(remaining) > 0; {
		chunk = min(chunk, len(remaining))
		// A chunk reads its own tokens: the past's feedback stands only for the token it picked (newGreedyFeedback).
		chunkInput := deviceBatchAppend{Tokens: remaining[:chunk], Past: past, Reserve: reserve}
		if appendInput.Projected != nil {
			chunkInput.Projected = appendInput.Projected.Span(len(appendInput.Tokens)-len(remaining), chunk)
		}
		next, runErr := r.forwardDeviceCachedBranchedBatchLocked(ctx, []deviceBatchAppend{chunkInput}, plan)
		var refused *executor.MemoryCapacityError
		if errors.As(runErr, &refused) {
			// The prompt cache yields before the chunk shrinks: an entry the prompt does not extend holds a whole
			// storage, which no chunk size frees (14 GiB beside a new 240,000-token prompt).
			yielded, yieldErr := r.yieldPromptCaches(past)
			if yieldErr != nil {
				return nil, errors.Join(runErr, yieldErr)
			}
			if yielded {
				continue
			}
		}
		// A prompt whose bidirectional blocks are read only whole (span) is not cut: its first part would be read and
		// the rest refused, so the memory refusal stands before any of it is read.
		whole := appendInput.Projected != nil && len(appendInput.Projected.BidirectionalAttentionBlocks) > 0
		if errors.As(runErr, &refused) && chunk > 1 && !whole {
			// Bisection reduces the candidate without assuming linear memory growth.
			chunk = (chunk + 1) / tensor.PairedExtent
			continue
		}
		if runErr != nil {
			return nil, runErr
		}
		previous := past
		past = next[0]
		if previous != appendInput.Past && plan.hidden {
			// The rows of a prompt read in parts are its parts' in order.
			past.SpanHidden.Data = append(previous.SpanHidden.Data, past.SpanHidden.Data...)
			past.SpanHidden.Shape.Dims[1] += previous.SpanHidden.Shape.Dims[1]
		}
		if previous != appendInput.Past {
			if err := previous.Release(); err != nil {
				return nil, err
			}
		}
		remaining = remaining[chunk:]
	}
	return past, nil
}

// devicePromptChunkTokens bounds the tokens a prompt's read appends a chunk, as Strata's prompt path reads at most
// 8,192 (--prefill auto): a chunk's activations take card memory the expert residency gives up, and after a
// 16K-token Flash-Next prompt read whole 36,566 of 47,937 experts stayed on the card, read in chunks of 8,192 40,581,
// the chats after it decoding about 6% faster and the prompt read as fast (a 237K-token one 3% slower).
// It minimizes the read's per-chunk overhead (the experts of few slots the CPU computes, about 165, 90, 50 and 76 ms
// a chunk of 2,048 to 16,384 tokens) plus the decode's misses on the experts a chunk's memory displaced (0.16 s over
// 300 tokens at 8,192 against 2,048, no more over 440): 1.32, 0.56, 0.26 and 0.50 s at a 16K read, 8,192 for every
// answer's length (the derive-tuning chunk record of 2026-10-24).
const devicePromptChunkTokens = 8192

func (r *Runner) groupedQ8Columns(tokens int) uint64 {
	if !executor.GroupedQ8Prefill(tokens) || r.card.projections.Products != NativeProducts || len(r.weights.Layers) == 0 {
		return 0
	}
	for i := range r.weights.Layers {
		layer := &r.weights.Layers[i]
		gate, up, down := layer.FeedForwardGateExperts, layer.FeedForwardUpExperts, layer.FeedForwardDownExperts
		if gate == nil || gate.Type != dtype.Q8_0 || up == nil || up.Type != dtype.Q8_0 || down == nil || down.Type != dtype.Q8_0 {
			return 0
		}
	}
	return uint64(tokens)
}

// promptReadPlan is the output plan for a prompt read of tokens tokens: a request that drafts over its prompt
// reads its rows' streams into the draft's history, and a read of more than one token by a runner whose experts are
// offloaded marks its routed nodes as a prompt's (tensor.Builder.SetPromptExperts), whose small groups then take the
// grouped products, the CPU computing the experts in host memory: a chat right after a 16K Flash-Next read ran its
// prompt through the decode products, which read the experts the long read had moved out over the link, its first
// token 0.78 s against 0.17. A runner holding every expert on the card has none to compute there, and its small groups
// keep the decode products and stage no copies (Unlimited-OCR's 6-token prompt reserved 138 MiB for them).
func (r heldRunner) promptReadPlan(plan deviceOutputPlan, tokens int) deviceOutputPlan {
	plan.streams = r.hyperDraft != nil && r.hyperDraft.prompt != nil || r.strataPrompt != nil
	plan.promptExperts = tokens > 1 && r.offloadsExperts()
	return plan
}

// offloadsExperts reports whether the runner's routed experts live partly in host memory, a file-backed residency.
func (r *Runner) offloadsExperts() bool {
	return r.realizedResidency == recipe.RealizedExpertOffloaded
}

// readDevicePromptLocked reads the prompt's tokens after cached onto past under the output plan, sizing the cache for
// the prompt and the output tokens it may decode after it, within the context, so that no part of the read nor a
// decode step outgrows the cache into a copy. A recurrent prompt its entry keeps (keep), with at least
// promptBoundaryTokens before its last turn, is read in two parts, the second its last turn, and the cache before that
// turn is answered too, nil otherwise: a recurrent state cannot step back a token, so a later request that keeps the
// turns before it reads on from there.
func (r heldRunner) readDevicePromptLocked(
	ctx context.Context,
	plan deviceOutputPlan,
	ids []tokenizer.TokenID,
	cached, output int,
	past *deviceKVCache,
	projected *modelapi.ProjectedInputs,
	keep bool,
) (*deviceKVCache, *deviceKVCache, error) {
	plan = r.promptReadPlan(plan, len(ids)-cached)
	reserve := uint64(len(ids)) + uint64(max(output, 0))
	if limit := uint64(r.spec.ContextLength); limit > 0 {
		reserve = min(reserve, max(limit, uint64(len(ids))))
	}
	read := func(start, end int, from *deviceKVCache) (*deviceKVCache, error) {
		tokens := ids[start:end]
		inputs := projected
		if projected != nil {
			if start > 0 {
				inputs = projectedTail(*projected, start, len(ids))
			} else if end < len(ids) {
				inputs = projected.Span(0, end)
			}
		}
		next, err := r.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{
			Tokens: tokens, Past: from, Projected: inputs, Reserve: uint32(min(reserve, math.MaxUint32)),
		}}, plan)
		if err != nil {
			return nil, err
		}
		return next[0], nil
	}
	turn := r.lastTurnStart(ids)
	if projected != nil {
		turn = mediaEnd(*projected, len(ids))
	} else if turn < r.promptBoundaryTokens || !r.hasRecurrentCache() {
		turn = 0
	}
	if !keep || turn <= cached {
		end, err := read(cached, len(ids), past)
		return end, nil, err
	}
	// The dense E4B cache can expose its media prefix after a single
	// read. A separate short suffix read can cost more than the whole
	// prompt. Fixed state and multi-axis positions still need the split.
	if projected != nil && projected.MultiAxisPositions == nil && r.program.Model.ProjectedInput().PerLayerEmbeddings &&
		!r.cellsRunner() && !r.hasRecurrentCache() && (r.cacheType == dtype.F32 || r.cacheType == dtype.BF16) {
		end, err := read(cached, len(ids), past)
		if err != nil {
			return nil, nil, err
		}
		boundary, err := r.forkDeviceCache(ctx, end)
		if err != nil {
			return nil, nil, errors.Join(err, end.Release())
		}
		// Trim only the fork's shapes. The complete prompt still owns
		// the last row's logits and its original page views.
		boundary.Keys = slices.Clone(end.Keys)
		boundary.Values = slices.Clone(end.Values)
		boundary.Pages = nil
		if err := trimDeviceCacheSuffix(boundary, uint32(turn), r.program.Decode.Session, r.cacheType); err != nil {
			return nil, nil, errors.Join(err, boundary.Release(), end.Release())
		}
		return end, boundary, nil
	}
	boundary, err := read(cached, turn, past)
	if err != nil {
		return nil, nil, err
	}
	// The turn's header is marked as the read is (promptReadPlan), unless one token, a decode step's append, which a
	// kept decode session replays (a 16K Flash-Next prompt's header of 7 tokens: 68 ms against 183).
	plan.promptExperts = len(ids)-turn > 1 && r.offloadsExperts()
	end, err := read(turn, len(ids), boundary)
	if err != nil {
		return nil, nil, errors.Join(err, boundary.Release())
	}
	return end, boundary, nil
}

// reusableDeviceCacheStorage admits an in-place append when every live
// reader ends at or before past. A branch can keep its prefix alive outside
// the prompt cache. Its first append proved the prefix fits, so the next
// decode need not fork the whole sequence to protect that shorter reader.
func (r heldRunner) reusableDeviceCacheStorage(past *deviceKVCache, plan deviceCacheTargetPlan) *deviceCacheStorage {
	if past == nil || !past.storage.aliases(past) || !deviceCacheStorageFits(past.storage, plan, r.cacheType) {
		return nil
	}
	entries := map[*deviceKVCache]struct{}{past: {}}
	for _, entry := range r.promptCaches {
		for _, cache := range entry.deviceCaches() {
			if cache.storage != past.storage {
				continue
			}
			if cache.Tokens > past.Tokens {
				return nil
			}
			entries[cache] = struct{}{}
		}
	}
	if holders := past.storage.holders(); holders < len(entries) || holders > len(entries) && !past.storage.readWithin(past.Tokens) {
		return nil
	}
	return past.storage
}

func (r heldRunner) checkDevicePrefillMemory(ctx context.Context, execution *executor.IndexedGraph, plan deviceCacheTargetPlan, past *deviceKVCache, graph *deviceBatchGraph) error {
	var slots []executor.OutputSlot
	add := func(value deviceCacheTargetValue) {
		if value.enabled {
			slots = append(slots, value.slot)
		}
	}
	for _, layer := range plan.layers {
		add(layer.key)
		add(layer.value)
		for _, state := range layer.states {
			add(state)
		}
	}
	buffers, err := r.prefillBuffers(plan, past, graph)
	if err != nil {
		return err
	}
	return r.cuda.CheckRetainedMemory(ctx, execution.Graph, execution.Inputs, slots, buffers)
}

// prefillBuffers counts each allocation once. The cell inputs are views
// supplied by prepareDeviceCacheTargets after admission, even on cache hits.
func (r heldRunner) prefillBuffers(plan deviceCacheTargetPlan, past *deviceKVCache, graph *deviceBatchGraph) (executor.RetainedBuffers, error) {
	var buffers executor.RetainedBuffers
	if r.reusableDeviceCacheStorage(past, plan) == nil {
		// Even when the target storage is new, newQSACells can take the
		// idle session and forkQSACells can keep a shared prefix in place.
		fresh := plan
		if session := r.matchingQSASession(plan.qsaCapacity); session != nil {
			if session.holders.Load() == 0 || (past != nil && past.Tokens > 0 && past.storage != nil &&
				past.storage.qsa == session && r.qsaSessionKeeps(session, past.Tokens, plan.qsaCapacity)) {
				fresh.qsaCapacity = 0
			}
		}
		var err error
		if buffers, err = r.newStorageBuffers(fresh); err != nil {
			return executor.RetainedBuffers{}, err
		}
	}
	switch {
	case plan.qsaCapacity > 0:
		buffers.Inputs = graph.qsaInputs
		if r.qsaRope == nil {
			buffers.Fixed = append(buffers.Fixed, qsaRopeBytes(r.qsaRopeRows()))
		}
		if capacity := graph.qsaStageCapacity; capacity != 0 && (r.qsaStage == nil || r.qsaStage.capacity < capacity) {
			buffers.Fixed = append(buffers.Fixed, qsaStageBytes(capacity))
		}
	case plan.cellCapacity > 0:
		buffers.Inputs = graph.cellInputs
	}
	return buffers, nil
}

// newStorageBuffers are the buffers a new cache storage for plan takes beside a prompt read's graph: its keys, values
// and token states in one buffer at the cache's type (a BF16 cache keeps no state beside them, cacheTypeOf), and its
// new QSA or attention cells.
func (r *Runner) newStorageBuffers(plan deviceCacheTargetPlan) (executor.RetainedBuffers, error) {
	var buffers executor.RetainedBuffers
	if plan.elements > 0 {
		shape, err := tensor.NewShape(plan.elements)
		if err != nil {
			return buffers, err
		}
		bytes, err := shape.Bytes(r.cacheType)
		if err != nil {
			return buffers, err
		}
		buffers.Classed = append(buffers.Classed, bytes)
	}
	if plan.qsaCapacity > 0 {
		buffers.Fixed = append(buffers.Fixed, r.qsaCellBytes(plan.qsaCapacity))
	}
	if plan.cellCapacity > 0 {
		buffers.Classed = append(buffers.Classed, r.attentionCellBytes(plan.cellCapacity))
	}
	return buffers, nil
}
