package inference

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/tokenizer"
)

// A full cell pool can keep a shorter reader while an append writes past
// it. A sliding ring can overwrite that reader. QSA windows can also move
// the fixed state in place.
func (r *Runner) continuousPromptCache() bool {
	if r.cellLayers == nil || r.spec.NGram != nil || r.weights.PositionEmbedding != nil || r.hasInvocationLoRA() ||
		r.spec.NonCausalAttention || r.spec.Arithmetic != "" {
		return false
	}
	window, _ := r.cellRingWindow()
	return window == 0
}

// Prefer a held boundary. Otherwise choose the prefix that saves the most
// token reads. A pair sharing a few extra tokens should not exclude a whole
// panel sharing the same tool declarations. Keep a lone prompt for later.
// A recurrent state cannot be shortened to a new point of divergence.
func promptToRead(inputs []SequenceBatchInput, held *cachedPrompt, plan deviceOutputPlan) (reader int, tokens []tokenizer.TokenID) {
	reader = -1
	best := 0
	ends := make([]int, 0, len(inputs))
	minima := make([]int, 0, len(inputs))
	for i, input := range inputs {
		if !input.CachePrompt {
			continue
		}
		if held != nil && matchesPrompt(input, held, plan) {
			return -1, held.Tokens
		}
		if reader < 0 {
			reader, tokens = i, input.Tokens
		}
		ends, minima = ends[:0], minima[:0]
		for _, peer := range inputs[i+1:] {
			if !peer.CachePrompt {
				continue
			}
			minimum := max(input.MinCacheReuse, peer.MinCacheReuse)
			if n := reusablePromptPrefix(input.Tokens, peer.Tokens, minimum); n > 0 {
				ends = append(ends, n)
				minima = append(minima, minimum)
			}
		}
		// Each peer accepts lengths [minimum, end]. The best length is
		// an end. Count active peers there without rescanning their tokens.
		slices.Sort(ends)
		slices.Sort(minima)
		for j, n := range ends {
			for len(minima) > 0 && minima[0] <= n {
				minima = minima[1:]
			}
			saved := n * (len(ends) - j - len(minima))
			if saved > best {
				reader, tokens, best = i, input.Tokens[:n], saved
			}
		}
	}
	return reader, tokens
}

func matchesPrompt(input SequenceBatchInput, prefix *cachedPrompt, plan deviceOutputPlan) bool {
	n := len(prefix.Tokens)
	if !input.CachePrompt || n < input.MinCacheReuse || n > len(input.Tokens) || !slices.Equal(prefix.Tokens, input.Tokens[:n]) {
		return false
	}
	// A suffix computes a new output. An exact hit must already have
	// the requested selection, candidate count or whole logit row.
	d := prefix.Device
	return n < len(input.Tokens) || plan.is(deviceOutputGreedy) && d.Selection.Pointer != 0 ||
		plan.is(deviceOutputLogits) && len(d.Logits) != 0 ||
		plan.is(deviceOutputTopK) && len(d.Candidates) == int(plan.topK)
}

// An exact hit needs both the cell pages and the execution outputs holding
// its recurrent state and selection. The batch owns the original throughout
// this step. Each new sequence releases its own two holds independently.
func (c *deviceKVCache) holdCellPrompt() (*deviceKVCache, error) {
	if c.owner == nil || c.storage == nil || !c.storage.retainPrefix(c.Tokens) {
		return nil, errors.New("inference: shared prompt was released")
	}
	c.owner.mu.Lock()
	c.owner.refs++
	c.owner.mu.Unlock()
	held := *c
	return &held, nil
}

func (b *ContinuousBatch) dropPrefix() {
	if b.prefix != nil {
		cache := b.prefix.Device
		b.prefix = nil
		if err := cache.Release(); err != nil {
			b.mu.Lock()
			b.deferCleanup(cache, err)
			b.mu.Unlock()
		}
	}
}

// One batch owns at most one prompt. Its read is independent of the
// branches' execution allocation, so keeping it never pins their outputs.
// A failed read or suffix leaves no partial prompt for a retry.
func (b *ContinuousBatch) forwardPrompts(ctx context.Context, r heldRunner, inputs []SequenceBatchInput, appends []deviceBatchAppend,
	plan deviceOutputPlan, outputs []SequenceBatchOutput,
) ([]*deviceKVCache, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	signature := r.currentAdapterSignature()
	if b.prefix != nil && b.prefix.AdapterSignature != signature {
		b.dropPrefix()
	}
	reader, tokens := promptToRead(inputs, b.prefix, plan)
	if reader >= 0 {
		b.dropPrefix()
		read, err := r.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokens}}, plan)
		if err != nil {
			return nil, err
		}
		b.prefix = &cachedPrompt{Tokens: slices.Clone(tokens), Device: read[0], AdapterSignature: signature}
	}
	prefix := b.prefix
	n := len(tokens)
	pending := appends[:0]
	next := make([]*deviceKVCache, len(inputs))
	fail := func(err error) ([]*deviceKVCache, error) {
		for _, row := range next {
			if row != nil {
				err = errors.Join(err, b.releaseTemporary(row))
			}
		}
		b.dropPrefix()
		return nil, err
	}
	for i, input := range inputs {
		row := appends[i]
		if i == reader || matchesPrompt(input, prefix, plan) {
			if i != reader {
				outputs[i].Cached = n
			}
			if n == len(input.Tokens) {
				held, err := prefix.Device.holdCellPrompt()
				if err != nil {
					return fail(err)
				}
				next[i] = held
				continue
			}
			row.Tokens, row.Past = input.Tokens[n:], prefix.Device
		}
		pending = append(pending, row)
	}
	var rows []*deviceKVCache
	var packed bool
	if len(pending) > 0 {
		var err error
		rows, packed, err = b.forwardRows(ctx, r, pending, plan)
		if err != nil {
			return fail(err)
		}
	}
	for i := range next {
		if next[i] == nil {
			next[i], rows = rows[0], rows[1:]
			outputs[i].PackedCells = packed
		}
	}
	if err := ctx.Err(); err != nil {
		return fail(err)
	}
	return next, nil
}
