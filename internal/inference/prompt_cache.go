package inference

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/statecodec"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// SupportsPromptCache reports whether an initialized runner supports the bounded,
// signature-checked pool used by Generate. Schedulers declare their own support.
func (r *Runner) SupportsPromptCache() bool { return r != nil && r.vocab != nil }

const (
	promptStateMagic = "L2GSLT01"
	promptStateLabel = "prompt"
)

// SavePromptState encodes the most recent prompt-cache entry and answers the payload and its token count.
//   - payload = magic, model signature, model ID, recipe ID, token count, token IDs, then the SaveCache bytes
//   - the recipe ID binds placement, residency and the numeric path, because SaveCache checks shape alone
//   - a device entry is read back to the host first.
func (r *Runner) SavePromptState(ctx context.Context) ([]byte, int, error) {
	held, err := r.lockOpen()
	if err != nil {
		return nil, 0, err
	}
	defer r.mu.Unlock()
	return held.savePromptStateHeld(ctx)
}

// savePromptStateHeld is SavePromptState with the runner held.
func (r heldRunner) savePromptStateHeld(ctx context.Context) ([]byte, int, error) {
	if len(r.promptCaches) == 0 || r.promptCaches[0] == nil {
		return nil, 0, fmt.Errorf("%w: the prompt cache is empty", modelapi.ErrPromptStateRefused)
	}
	entry := r.promptCaches[0]
	if entry.HasProjection || (entry.Cache == nil && entry.Device == nil) {
		return nil, 0, fmt.Errorf("%w: the latest entry is projected or encoder-only", modelapi.ErrPromptStateRefused)
	}
	if entry.AdapterSignature != r.currentAdapterSignature() {
		return nil, 0, fmt.Errorf("%w: the latest entry was computed under other adapter settings", modelapi.ErrPromptStateRefused)
	}
	cache := entry.Cache
	if entry.Device != nil {
		var err error
		if cache, err = r.downloadDeviceCache(ctx, entry.Device); err != nil {
			return nil, 0, err
		}
	}
	if cache.Tokens != uint32(len(entry.Tokens)) || effectiveCachePosition(cache) != cache.Tokens {
		return nil, 0, fmt.Errorf("%w: the cache holds %d tokens at position %d for %d prompt tokens",
			modelapi.ErrPromptStateRefused, cache.Tokens, effectiveCachePosition(cache), len(entry.Tokens))
	}
	cacheData, err := r.SaveCache(cache)
	if err != nil {
		return nil, 0, err
	}
	signature, err := r.sessionModelSignature()
	if err != nil {
		return nil, 0, err
	}
	modelID, recipeID := r.ModelID().String(), r.program.Identity.Recipe.String()
	size, fits := checked.Add64(
		uint64(len(promptStateMagic)), uint64(len(signature)),
		binaryschema.Uint32Bytes, uint64(len(modelID)), binaryschema.Uint32Bytes, uint64(len(recipeID)),
		binaryschema.Uint32Bytes, uint64(len(entry.Tokens))*binaryschema.Uint32Bytes, uint64(len(cacheData)),
	)
	if !fits {
		return nil, 0, errors.New("inference: prompt state size overflows")
	}
	encoder := statecodec.NewEncoderCapacity(uint64(math.MaxInt), size)
	encoder.Raw([]byte(promptStateMagic))
	encoder.Raw(signature[:])
	encoder.String32(modelID)
	encoder.String32(recipeID)
	encoder.U32(uint32(len(entry.Tokens)))
	for _, token := range entry.Tokens {
		encoder.I32(int32(token))
	}
	encoder.Raw(cacheData)
	payload, err := encoder.Data()
	return payload, len(entry.Tokens), err
}

// RestorePromptState decodes a SavePromptState payload into the prompt-cache pool and answers its token count.
//   - a payload decodePromptState refuses is refused with ErrPromptStateRefused
//   - the entry keeps no hidden row and no logits, so a prompt equal to its tokens recomputes the last token
//   - the cache goes to the device when the runner keeps prompt caches there.
func (r *Runner) RestorePromptState(ctx context.Context, data []byte) (int, error) {
	held, err := r.lockOpen()
	if err != nil {
		return 0, err
	}
	defer r.mu.Unlock()
	return held.restorePromptStateHeld(ctx, data)
}

// restorePromptStateHeld is RestorePromptState with the runner held.
func (r heldRunner) restorePromptStateHeld(ctx context.Context, data []byte) (int, error) {
	tokens, cache, err := r.decodePromptState(data)
	if err != nil {
		return 0, fmt.Errorf("%w: %w", modelapi.ErrPromptStateRefused, err)
	}
	entry := &cachedPrompt{Tokens: tokens, Cache: cache, AdapterSignature: r.currentAdapterSignature(), Decoded: true}
	if r.persistentDeviceCache() {
		if entry.Device, err = r.uploadDeviceCache(ctx, cache); err != nil {
			return 0, err
		}
		entry.Cache = nil
	}
	return len(tokens), r.storePromptCache(entry)
}

// decodePromptState checks a SavePromptState payload against the runner and answers its tokens and cache.
func (r *Runner) decodePromptState(data []byte) ([]tokenizer.TokenID, *KVCache, error) {
	decoder, err := r.modelStateDecoder(data, promptStateMagic, promptStateLabel)
	if err != nil {
		return nil, nil, err
	}
	modelID, recipeID := decoder.String32(decoder.Remaining()), decoder.String32(decoder.Remaining())
	count := decoder.U32()
	if decoder.Err() != nil || uint64(count)*binaryschema.Uint32Bytes > decoder.Remaining() {
		return nil, nil, fmt.Errorf("inference: %s state is truncated", promptStateLabel)
	}
	if modelID != r.ModelID().String() || recipeID != r.program.Identity.Recipe.String() {
		return nil, nil, fmt.Errorf("inference: %s state binds model %s and recipe %s, the runner serves %s and %s",
			promptStateLabel, modelID, recipeID, r.ModelID(), r.program.Identity.Recipe)
	}
	tokens := make([]tokenizer.TokenID, count)
	for index := range tokens {
		tokens[index] = tokenizer.TokenID(decoder.I32())
		if _, known := r.vocab.Token(tokens[index]); !known {
			return nil, nil, fmt.Errorf("inference: %s state token %d has out-of-range ID %d", promptStateLabel, index, tokens[index])
		}
	}
	cache, err := r.LoadCache(decoder.Raw(decoder.Remaining()))
	if err != nil {
		return nil, nil, err
	}
	if cache.Tokens != count || effectiveCachePosition(cache) != count {
		return nil, nil, fmt.Errorf("inference: %s state cache holds %d tokens at position %d for %d prompt tokens",
			promptStateLabel, cache.Tokens, effectiveCachePosition(cache), count)
	}
	return tokens, cache, nil
}

// persistentDeviceCache reports whether prompt caches live on the device.
func (r *Runner) persistentDeviceCache() bool {
	return r.hasPreloadedWeights() && r.forwardProgram().PersistentDeviceCache()
}

func (r heldRunner) promotePromptCache(index int) *cachedPrompt {
	if index < 0 || index >= len(r.promptCaches) {
		return nil
	}
	selected := r.promptCaches[index]
	if index > 0 {
		copy(r.promptCaches[1:index+1], r.promptCaches[:index])
		r.promptCaches[0] = selected
	}
	return selected
}

func (r heldRunner) selectPromptCache(
	requested []tokenizer.TokenID,
	minimum int,
	device bool,
) (*cachedPrompt, int) {
	var selected *cachedPrompt
	selectedIndex := -1
	best := 0
	signature := r.currentAdapterSignature()
	for index, candidate := range r.promptCaches {
		if candidate == nil ||
			candidate.HasProjection ||
			candidate.AdapterSignature != signature ||
			(device && (candidate.Device == nil || candidate.Device.staleLive() || candidate.Device.staleCells())) ||
			(!device && candidate.Cache == nil) {
			continue
		}
		common := reusablePromptPrefix(candidate.Tokens, requested, minimum)
		// A device entry in a multi-entry cache must remain independently
		// reusable. A divergent suffix cannot displace a shorter, usable hit.
		if device && r.promptCacheCapacity > 1 && common < len(candidate.Tokens) {
			continue
		}
		// On a tie the entry with fewer tokens past the prefix trims least.
		if common > best || (common == best && common > 0 && len(candidate.Tokens) < len(selected.Tokens)) {
			selected = candidate
			selectedIndex = index
			best = common
		}
	}
	if selectedIndex > 0 {
		r.promotePromptCache(selectedIndex)
	}
	return selected, best
}

// A projected entry keeps one boundary after all media. Every block is
// complete there. The remaining text may still have positions and tower rows.
type projectionKey struct {
	recipe      artifact.ID
	end         int
	media, tail [32]byte
}

func mediaEnd(inputs modelapi.ProjectedInputs, tokens int) int {
	if len(inputs.VisualExpertBlocks) > 0 || len(inputs.EmbeddingOverrides) == 0 {
		return 0
	}
	end := 0
	for _, row := range inputs.EmbeddingOverrides {
		end = max(end, int(row.TokenIndex)+1)
	}
	for _, block := range inputs.BidirectionalAttentionBlocks {
		end = max(end, int(block.End))
	}
	if end >= tokens {
		return 0
	}
	return end
}

// projectedTail starts strictly after all media and attention blocks. The
// suffix only needs its own position and deepstack rows.
func projectedTail(inputs modelapi.ProjectedInputs, end, tokens int) *modelapi.ProjectedInputs {
	inputs.EmbeddingOverrides = nil
	inputs.BidirectionalAttentionBlocks = nil
	return inputs.Span(end, tokens-end)
}

func (r *Runner) projectionKey(inputs modelapi.ProjectedInputs, tokens int) projectionKey {
	key := projectionKey{recipe: r.program.Identity.Recipe, end: mediaEnd(inputs, tokens)}
	if key.end == 0 {
		key.media = projectedInputsSignature(inputs)
	} else {
		key.media = projectedInputsSignature(*inputs.Span(0, key.end))
		key.tail = projectedInputsSignature(*projectedTail(inputs, key.end, tokens))
	}
	return key
}

func (r heldRunner) selectProjectedPromptCache(
	requested []tokenizer.TokenID, projection projectionKey, minimum int, device, greedy bool,
) (*cachedPrompt, int) {
	if len(requested) < minimum {
		return nil, 0
	}
	adapters := r.currentAdapterSignature()
	prefix := -1
	for index, candidate := range r.promptCaches {
		if candidate == nil || !candidate.HasProjection || candidate.AdapterSignature != adapters ||
			(device && candidate.Device == nil) || (!device && candidate.Cache == nil) {
			continue
		}
		key := candidate.ProjectionSignature
		if key.recipe != projection.recipe || key.end != projection.end || key.media != projection.media {
			continue
		}
		if key.tail == projection.tail && slices.Equal(candidate.Tokens, requested) {
			d := candidate.Device
			if !device || !d.staleCells() && !d.staleLive() && (greedy && d.Selection.Pointer != 0 || !greedy && len(d.Logits) > 0) {
				return r.promotePromptCache(index), len(requested)
			}
		}
		n := key.end
		if prefix >= 0 || n == 0 || n < minimum || !slices.Equal(candidate.Tokens[:n], requested[:n]) {
			continue
		}
		if device {
			if len(candidate.Boundaries) != 1 || candidate.Boundaries[0].staleCells() || candidate.Boundaries[0].staleLive() {
				continue
			}
		} else if r.hasRecurrentCache() {
			continue
		}
		prefix = index
	}
	if prefix >= 0 {
		return r.promotePromptCache(prefix), projection.end
	}
	return nil, 0
}

func (r heldRunner) selectEncoderSourceCache(
	requested []tokenizer.TokenID,
	minimum int,
) (*cachedPrompt, int) {
	if len(requested) < minimum {
		return nil, 0
	}
	signature := r.currentAdapterSignature()
	for index, candidate := range r.promptCaches {
		if candidate == nil ||
			candidate.HasProjection ||
			candidate.AdapterSignature != signature ||
			candidate.Cache != nil ||
			!slices.Equal(candidate.Tokens, requested) {
			continue
		}
		_, rows, valid := candidate.Hidden.MatrixExtents()
		if !valid || rows != len(requested) {
			continue
		}
		return r.promotePromptCache(index), len(requested)
	}
	return nil, 0
}

func (r heldRunner) ownsDevicePromptCache(cache *deviceKVCache) bool {
	if cache == nil {
		return false
	}
	for _, candidate := range r.promptCaches {
		if slices.Contains(candidate.deviceCaches(), cache) {
			return true
		}
	}
	return false
}

// promptBoundaryLimit bounds an entry's boundaries; each holds a recurrent model's fixed state (Strata keeps six of
// about 118 MB for Flash-Next), which trades the reads a kept boundary saves against the card memory it holds.
const promptBoundaryLimit = 4

// promptBoundaryTokens is the fewest tokens before a prompt's last turn for which its read keeps a boundary: the
// turn's own read costs its graph again (a 42-token Flash-Next chat prompt read in 0.21 to 0.55 s against 0.16 to
// 0.19 s whole), which a follow-up reading fewer tokens again does not repay: it trades the turn's read again against
// the reads a kept boundary saves.
const promptBoundaryTokens = 1024

// devicePromptPrefix returns a prefix the request can continue, including
// its final selection or logits when no prompt tokens remain to read.
func (r heldRunner) devicePromptPrefix(read []tokenizer.TokenID, options modelapi.GenerateOptions, greedy, needLogits bool) (*deviceKVCache, int, error) {
	entry, common := r.selectPromptCache(read, options.MinCacheReuse, true)
	if entry == nil {
		return nil, 0, nil
	}
	usable := func(cache *deviceKVCache) bool {
		if !needLogits || int(cache.Tokens) < len(read) {
			return true
		}
		if greedy {
			return cache.Selection.Pointer != 0 && !(r.hyperDraft != nil && r.deviceSpeculationReady(options))
		}
		return len(cache.Logits) > 0
	}
	if common == len(entry.Tokens) && usable(entry.Device) {
		return entry.Device, common, nil
	}
	// An exact match can lack this output. Keep it intact and look for a
	// shorter independent entry from which the final row can be recomputed.
	if r.promptCacheCapacity > 1 {
		if shorter, n := r.selectPromptCache(read[:len(read)-1], options.MinCacheReuse, true); shorter != nil {
			return shorter.Device, n, nil
		}
		return nil, 0, nil
	}
	if r.hasRecurrentCache() {
		// A recurrent state cannot step back a token. If the matching
		// boundary lacks the output this request needs, keep looking for
		// an earlier turn whose suffix we can read again.
		for index, boundary := range slices.Backward(entry.Boundaries) {
			if int(boundary.Tokens) < options.MinCacheReuse {
				break
			}
			if int(boundary.Tokens) > common || boundary.staleLive() || boundary.staleCells() || !usable(boundary) {
				continue
			}
			longer := append([]*deviceKVCache{entry.Device}, entry.Boundaries[index+1:]...)
			entry.Device, entry.Boundaries = boundary, slices.Clone(entry.Boundaries[:index])
			entry.Tokens, entry.Hidden, entry.Decoded = slices.Clone(entry.Tokens[:boundary.Tokens]), reference.Value{}, false
			var err error
			for _, cache := range longer {
				err = errors.Join(err, cache.Release())
			}
			return boundary, int(boundary.Tokens), err
		}
		return nil, 0, nil
	}
	// A dense cache can drop the suffix. Its final logits belonged to the
	// old prompt, so evaluate the last requested token again when needed.
	if needLogits && common == len(read) {
		if common <= 1 || common <= options.MinCacheReuse {
			return nil, 0, nil
		}
		common--
	}
	if err := trimDeviceCacheSuffix(entry.Device, uint32(common), r.program.Decode.Session, r.cacheType); err != nil {
		if errors.Is(err, errCellsStale) {
			return nil, 0, nil
		}
		return nil, 0, err
	}
	entry.Tokens = slices.Clone(read[:common])
	return entry.Device, common, nil
}

// inheritPromptBoundaries moves to next, as its boundaries, the caches of an entry it replaces that hold next's leading
// tokens on next's storage (the entry's boundaries and its own cache), keeping the latest promptBoundaryLimit; it answers
// those it drops. A recurrent model's alone: another reads a shorter prefix from the entry itself.
func (r *Runner) inheritPromptBoundaries(next, replaced *cachedPrompt) []*deviceKVCache {
	if next.Device == nil || next.HasProjection || replaced.HasProjection || !r.hasRecurrentCache() {
		return nil
	}
	moves := func(cache *deviceKVCache) bool {
		return cache == next.Device || cache.storage == next.Device.storage && int(cache.Tokens) < len(next.Tokens) &&
			int(cache.Tokens) <= len(replaced.Tokens) && slices.Equal(replaced.Tokens[:cache.Tokens], next.Tokens[:cache.Tokens])
	}
	candidates := next.Boundaries
	for _, cache := range replaced.deviceCaches() {
		if cache != next.Device && moves(cache) {
			candidates = append(candidates, cache)
		}
	}
	replaced.Boundaries = slices.DeleteFunc(replaced.Boundaries, moves)
	if replaced.Device != nil && replaced.Device != next.Device && moves(replaced.Device) {
		replaced.Device = nil
	}
	slices.SortStableFunc(candidates, func(a, b *deviceKVCache) int { return cmp.Compare(b.Tokens, a.Tokens) })
	var dropped []*deviceKVCache
	next.Boundaries = nil
	for _, cache := range candidates {
		if len(next.Boundaries) == promptBoundaryLimit || len(next.Boundaries) != 0 && next.Boundaries[0].Tokens == cache.Tokens {
			dropped = append(dropped, cache)
			continue
		}
		next.Boundaries = append([]*deviceKVCache{cache}, next.Boundaries...)
	}
	return dropped
}

// yieldPromptCaches releases the device entries that hold none of keep's storage, for a request whose memory was
// refused, and reports whether it released any.
func (r heldRunner) yieldPromptCaches(keep *deviceKVCache) (bool, error) {
	var kept, released []*cachedPrompt
	for _, entry := range r.promptCaches {
		if entry == nil || entry.Device == nil || keep != nil && entry.Device.storage == keep.storage {
			kept = append(kept, entry)
			continue
		}
		released = append(released, entry)
	}
	if len(released) == 0 {
		return false, nil
	}
	failed, err := releasePromptCaches(released)
	r.promptCaches = append(kept, failed...)
	return len(failed) < len(released), err
}

// releaseEvictedPromptCaches releases, before a prompt is read from its start, the entries storing its cache will evict,
// so the read's storage takes the memory they held: a Flash-Next request's storage then sits where the last one's did,
// and its spans replay the graphs that request captured (beside the entry, each storage was new and a request
// recaptured four to eight).
func (r heldRunner) releaseEvictedPromptCaches() error {
	return r.trimPromptPool(max(r.promptCacheCapacity, 1) - 1)
}

func (r heldRunner) trimPromptPool(kept int) error {
	if len(r.promptCaches) <= kept {
		return nil
	}
	evicted := slices.Clone(r.promptCaches[kept:])
	r.promptCaches = slices.Delete(r.promptCaches, kept, len(r.promptCaches))
	failed, err := releasePromptCaches(evicted)
	r.promptCaches = append(r.promptCaches, failed...)
	return err
}

func (r heldRunner) storePromptCache(
	next *cachedPrompt,
) error {
	capacity := r.promptCacheCapacity
	if capacity <= 0 {
		capacity = 1
	}
	var release []*cachedPrompt
	filtered := make([]*cachedPrompt, 0, capacity)
	for _, candidate := range r.promptCaches {
		if candidate == nil {
			continue
		}
		if candidate.AdapterSignature == next.AdapterSignature &&
			candidate.HasProjection == next.HasProjection &&
			candidate.ProjectionSignature == next.ProjectionSignature &&
			slices.Equal(candidate.Tokens, next.Tokens) {
			release = append(release, candidate)
			continue
		}
		filtered = append(filtered, candidate)
	}
	r.promptCaches = append([]*cachedPrompt{next}, filtered...)
	if len(r.promptCaches) > capacity {
		release = append(release, r.promptCaches[capacity:]...)
		// Deleting clears the tail, which a truncation left reaching the evicted entries' host payloads.
		r.promptCaches = slices.Delete(r.promptCaches, capacity, len(r.promptCaches))
	}
	evicted := release[:0]
	var dropped []*deviceKVCache
	for _, candidate := range release {
		dropped = append(dropped, r.inheritPromptBoundaries(next, candidate)...)
		if candidate.Device == next.Device {
			// The cache it shares with next stays; its remaining boundaries go.
			dropped, candidate.Boundaries = append(dropped, candidate.Boundaries...), nil
			continue
		}
		if len(candidate.deviceCaches()) != 0 {
			evicted = append(evicted, candidate)
		}
	}
	// The request that stores the prompt may be cancelled, but the evicted caches' memory is released
	// regardless; a release that still fails keeps its owner listed, so a later eviction or Close retries it.
	failed, err := releasePromptCaches(evicted)
	r.promptCaches = append(r.promptCaches, failed...)
	for _, cache := range dropped {
		err = errors.Join(err, cache.Release())
	}
	return err
}

func projectedInputsSignature(inputs modelapi.ProjectedInputs) [32]byte {
	digest := sha256.New()
	// Hash the original float bits in bounded batches. A single image can
	// supply millions of values across the main and deepstack streams.
	var buf [4096]byte
	floats := func(values []float32) {
		binaryschema.HashUint64(digest, uint64(len(values)))
		for len(values) > 0 {
			n := min(len(values), len(buf)/binaryschema.Uint32Bytes)
			for i, v := range values[:n] {
				binary.LittleEndian.PutUint32(buf[i*binaryschema.Uint32Bytes:], math.Float32bits(v))
			}
			_, _ = digest.Write(buf[:n*binaryschema.Uint32Bytes])
			values = values[n:]
		}
	}
	binaryschema.HashUint64(digest, uint64(len(inputs.EmbeddingOverrides)))
	for _, override := range inputs.EmbeddingOverrides {
		binaryschema.HashUint64(digest, uint64(override.TokenIndex))
		floats(override.Embedding)
	}
	if inputs.MultiAxisPositions == nil {
		binaryschema.HashUint64(digest, 0)
	} else {
		binaryschema.HashUint64(digest, 1)
		for _, axis := range *inputs.MultiAxisPositions {
			binaryschema.HashUint64(digest, uint64(len(axis)))
			for _, value := range axis {
				binaryschema.HashUint64(digest, uint64(value))
			}
		}
	}
	binaryschema.HashUint64(digest, uint64(len(inputs.DeepstackEmbeddings)))
	for _, value := range inputs.DeepstackEmbeddings {
		binaryschema.HashUint64(digest, uint64(value.Shape.Rank))
		for dimension := range value.Shape.Rank {
			binaryschema.HashUint64(digest, value.Shape.Dims[dimension])
		}
		floats(value.Data)
	}
	binaryschema.HashUint64(digest, uint64(len(inputs.BidirectionalAttentionBlocks)))
	for _, block := range inputs.BidirectionalAttentionBlocks {
		binaryschema.HashUint64(digest, uint64(block.Start))
		binaryschema.HashUint64(digest, uint64(block.End))
	}
	binaryschema.HashUint64(digest, uint64(len(inputs.VisualExpertBlocks)))
	for _, block := range inputs.VisualExpertBlocks {
		binaryschema.HashUint64(digest, uint64(block.Start))
		binaryschema.HashUint64(digest, uint64(block.End))
	}
	var result [32]byte
	copy(result[:], digest.Sum(nil))
	return result
}

func (r *Runner) trimHostPromptCache(
	hidden reference.Value,
	cache *KVCache,
	keep uint32,
) (reference.Value, *KVCache, error) {
	trimmed, err := r.trimHostPromptKV(cache, keep)
	if err != nil {
		return reference.Value{}, nil, err
	}
	_, rows, valid := hidden.MatrixExtents()
	if !valid || uint64(rows) != uint64(cache.Tokens) {
		return reference.Value{}, nil, fmt.Errorf(
			"inference: prompt hidden shape %v does not contain %d tokens",
			hidden.Shape.Slice(),
			cache.Tokens,
		)
	}
	result, err := hidden.Rows(tensor.FirstOffset, uint64(keep))
	if err != nil {
		return reference.Value{}, nil, err
	}
	return result, trimmed, nil
}

// trimHostPromptKV keeps the first keep tokens of a host cache.
func (r *Runner) trimHostPromptKV(cache *KVCache, keep uint32) (*KVCache, error) {
	if cache == nil || keep == 0 || keep >= cache.Tokens {
		return nil, errors.New("inference: invalid host prompt cache suffix trim")
	}
	trimmed, err := r.RemoveCacheRange(cache, keep, cache.Tokens-keep)
	if err != nil {
		return nil, err
	}
	trimmed.Position = keep
	return trimmed, nil
}

// retainDecodedPromptCache keeps what a generation decoded as a prompt-cache
// entry: every id but the pending last one, whose state is not computed yet,
// so a continuation forwards only that token. A cache holding other than
// those tokens (a context shift) is not kept.
func (r heldRunner) retainDecodedPromptCache(
	ids []tokenizer.TokenID,
	hidden reference.Value,
	host *KVCache,
	device *deviceKVCache,
) error {
	decoded := len(ids) - 1
	switch {
	case decoded < 1:
		return nil
	case device != nil && device.Tokens != uint32(decoded):
		return nil
	case device == nil && (host == nil || host.Tokens != uint32(decoded)):
		return nil
	}
	return r.storePromptCache(&cachedPrompt{
		Tokens: slices.Clone(ids[:decoded]), Hidden: hidden, Cache: host, Device: device,
		AdapterSignature: r.currentAdapterSignature(), Decoded: true,
	})
}

func trimDeviceCacheSuffix(cache *deviceKVCache, keep uint32, session recipe.SessionPolicy, stored dtype.Type) error {
	if cache == nil || keep == 0 || keep >= cache.Tokens {
		return errors.New("inference: invalid device prompt cache suffix trim")
	}
	// A QSA cache's fixed state is its last token's; a shorter prefix reads on from a boundary.
	if cache.storage != nil && cache.storage.qsa != nil {
		return errors.New("inference: a QSA cache keeps its fixed state at its last token")
	}
	if cache.storage != nil && cache.storage.cells.stale(keep) {
		return errCellsStale
	}
	for index := range cache.Keys {
		// The cells hold the retained window for this layer.
		if cache.storage != nil && cache.storage.cells != nil && cache.Keys[index].Pointer == 0 {
			continue
		}
		values := [...]struct {
			label string
			value *executor.DeviceValue
		}{{"key", &cache.Keys[index]}, {"value", &cache.Values[index]}}
		for _, binding := range values {
			shape, valid := tensor.WithTrailingExtent(binding.value.Shape, uint64(keep))
			if !model.CacheStateToken.MatchesTokenExtent(binding.value.Shape, cache.Tokens) || !valid {
				return fmt.Errorf(
					"inference: layer %d device cache %s shape %v does not contain %d tokens",
					index,
					binding.label,
					binding.value.Shape.Slice(),
					cache.Tokens,
				)
			}
			binding.value.Shape = shape
		}
	}
	cache.Tokens = keep
	cache.Position = keep
	cache.session = nil
	cache.Logits = nil
	cache.Candidates = nil
	cache.Selection = executor.DeviceValue{}
	return rebuildDeviceCachePages(cache, session, stored)
}
