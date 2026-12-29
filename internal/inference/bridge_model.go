//go:build modeltest

package inference

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// BridgeSnapshot adds the residual before the output norm and the previous
// convolution windows to a native cache. LatentPort's complete hybrid ABI
// needs four positions even though the next token only consumes three.
type BridgeSnapshot struct {
	Cache    *KVCache
	Previous map[int][]float32
	Hidden   reference.Value
}

// CaptureBridgeState reads each prompt token once. Save the oldest tap
// before the last append, which may update the native cache in place.
func (r *Runner) CaptureBridgeState(ctx context.Context, ids []tokenizer.TokenID) (BridgeSnapshot, error) {
	var state BridgeSnapshot
	if len(ids) < 2 {
		return state, errors.New("bridge requires a prompt and terminal token")
	}
	err := r.onCard(func(h heldRunner) (err error) {
		p, _, err := h.readDevicePromptLocked(ctx, deviceOutputPlan{mode: deviceOutputGreedy}, ids[:len(ids)-1], 0, 1, nil, nil, false)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, p.Release()) }()
		var layers []int
		var windows []executor.DeviceValue
		for i, key := range p.Keys {
			if r.spec.IsRecurrentLayer(uint32(i)) {
				layers = append(layers, i)
				windows = append(windows, key)
			}
		}
		if len(windows) == 0 {
			return errors.New("missing convolution history")
		}
		values, err := h.cuda.ReadDeviceValues(ctx, windows)
		if err != nil {
			return err
		}
		state.Previous = make(map[int][]float32, len(layers))
		for j, i := range layers {
			state.Previous[i] = values[j]
		}
		next, err := h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogitsSpan, ids[len(ids)-1:], p, nil)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, next.Release()) }()
		if len(next.SpanHidden.Data) != int(r.spec.EmbeddingLength) {
			return fmt.Errorf("bridge received %d terminal values", len(next.SpanHidden.Data))
		}
		state.Hidden = next.SpanHidden
		state.Cache, err = h.downloadDeviceCache(ctx, next)
		return err
	})
	if err != nil {
		return BridgeSnapshot{}, err
	}
	return state, nil
}

// ResumeBridgeState takes the complete translated cache and terminal residual.
// Only a new turn, if any, enters the receiver. A direct continuation
// instead starts with its own final norm and vocabulary projection.
func (r *Runner) ResumeBridgeState(ctx context.Context, clock uint32, keys, values [][]float32, hidden []float32, turn []tokenizer.TokenID, count int) ([]tokenizer.TokenID, error) {
	if len(keys) != len(values) || len(keys) != int(r.program.Model.CacheLayerCount()) || len(hidden) != int(r.spec.EmbeddingLength) || count < 1 || !checked.AllFinite32(hidden) {
		return nil, errors.New("incomplete or nonfinite bridge state")
	}
	var answer []tokenizer.TokenID
	err := r.onCard(func(h heldRunner) (err error) {
		host := &KVCache{controlSignature: r.control.Signature(), Tokens: clock, Position: clock, Layers: make([]LayerCache, len(keys))}
		for i := range host.Layers {
			_, schema, err := r.cacheSchema(i, clock)
			if err != nil {
				return err
			}
			if !checked.AllFinite32(keys[i]) || !checked.AllFinite32(values[i]) {
				return fmt.Errorf("nonfinite bridge layer %d", i)
			}
			host.Layers[i] = LayerCache{
				Key:   reference.Value{Shape: schema.Primary.Key.Value.Shape, Data: keys[i]},
				Value: reference.Value{Shape: schema.Primary.Value.Value.Shape, Data: values[i]},
			}
		}
		if err := r.validateCache(host); err != nil {
			return err
		}
		cache, err := h.uploadDeviceCache(ctx, host)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, cache.Release()) }()
		var scores []float32
		if len(turn) == 0 {
			norm, err := h.runOutputNorm(ctx, reference.Value{Shape: tensor.MustShape(uint64(len(hidden)), 1), Data: hidden})
			if err != nil {
				return err
			}
			logits, err := h.projectAllLogits(ctx, norm)
			if err != nil {
				return err
			}
			scores = logits.Data
		}
		for {
			if len(turn) != 0 {
				next, err := h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, turn, cache, nil)
				if err != nil {
					return err
				}
				old := cache
				cache = next
				if err := old.Release(); err != nil {
					return err
				}
				scores = cache.Logits
			}
			if len(scores) != int(r.spec.VocabularySize) || !checked.AllFinite32(scores) {
				return errors.New("invalid bridge scores")
			}
			answer = append(answer, greedyTokenID(scores))
			if len(answer) == count || r.vocab.IsEOG(answer[len(answer)-1]) {
				return nil
			}
			turn = answer[len(answer)-1:]
		}
	})
	return answer, err
}
