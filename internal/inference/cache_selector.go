package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

// CacheSelector chooses increasing physical rows, or returns nil and a reason to leave the cache unchanged.
// During SelectRows, values reads count consecutive rows of one layer, flattened by token, head, then channel.
type CacheSelector interface {
	SelectRows(ctx context.Context, tokens uint32, values func(layer, start, count uint32) ([]float32, error)) (keep []uint32, reason string, err error)
}

type cacheValueReader = func(layer, start, count uint32) ([]float32, error)

// A rotary key already encodes its original position. Copy it verbatim, along with any token-aligned positions,
// and append at Position. A window or ALiBi would instead measure distances by the newly compacted row numbers.
func (r *Runner) checkSelector(selector CacheSelector) error {
	if r == nil {
		return errRunnerNil
	}
	if r.cellsRunner() {
		return errQSAContextShift
	}
	if selector == nil {
		return errors.New("inference: cache selector is nil")
	}
	if !r.program.Model.Compiled() || !r.forwardProgram().PersistentDeviceCache() {
		return errors.New("inference: cache selection requires a causal decoder with ordinary keys and values")
	}
	attention := false
	for i := range r.program.Model.CacheLayerCount() {
		plan := r.layerProgram(int(i)).Layer()
		if !plan.CacheMode.TokenAligned() {
			continue
		}
		// Some feed-forward layers reserve one sentinel per token in place of an attention cache.
		schema, err := r.program.Model.CacheSchema(i, 1)
		if err != nil {
			return err
		}
		heads := r.spec.TensorShapes(i)
		if shape := schema.Primary.Value.Value.Shape; shape.Dims[0] != heads.Value || shape.Dims[1] != heads.KVHeads {
			return fmt.Errorf("inference: layer %d does not store attention values by head", i)
		}
		a := plan.AttentionGraph
		if plan.Cache == model.CacheCompressedAttention || !a.Causal || a.Window != 0 || a.ChunkedWindow || a.MaxALiBiBias != 0 || a.BlockSize != 0 {
			return fmt.Errorf("inference: layer %d cannot attend across gaps in the cache", i)
		}
		attention = true
	}
	if !attention {
		return errors.New("inference: cache selection requires attention rows")
	}
	return nil
}

type cacheSpan struct{ start, count uint32 }

func (r *Runner) selectRows(ctx context.Context, selector CacheSelector, tokens uint32, read cacheValueReader) ([]cacheSpan, uint32, string, error) {
	if err := ctx.Err(); err != nil {
		return nil, 0, "", err
	}
	keep, reason, err := selector.SelectRows(ctx, tokens, func(layer, start, count uint32) ([]float32, error) {
		if layer >= r.program.Model.CacheLayerCount() || !r.layerProgram(int(layer)).Layer().CacheMode.TokenAligned() {
			return nil, fmt.Errorf("inference: layer %d has no attention values", layer)
		}
		if count == 0 || start >= tokens || count > tokens-start {
			return nil, fmt.Errorf("inference: cannot read %d rows at %d from %d cache tokens", count, start, tokens)
		}
		return read(layer, start, count)
	})
	if err != nil {
		return nil, 0, "", err
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, "", err
	}
	if keep == nil && reason != "" {
		return nil, tokens, reason, nil
	}
	if len(keep) == 0 {
		return nil, 0, "", errors.New("inference: cache selector retained no rows")
	}
	// One copy per contiguous span, independent of the number of heads.
	var spans []cacheSpan
	for i, row := range keep {
		if row >= tokens || i > 0 && row <= keep[i-1] {
			return nil, 0, "", fmt.Errorf("inference: selector row %d at index %d is outside the cache or out of order", row, i)
		}
		if i == 0 || row != keep[i-1]+1 {
			spans = append(spans, cacheSpan{start: row})
		}
		spans[len(spans)-1].count++
	}
	return spans, uint32(len(keep)), reason, nil
}

// SelectCache returns an independent compacted host cache, or the original cache when no rows were removed.
func (r *Runner) SelectCache(ctx context.Context, cache *KVCache, selector CacheSelector) (*KVCache, string, error) {
	if err := r.checkSelector(selector); err != nil {
		return nil, "", err
	}
	if err := r.validateCache(cache); err != nil {
		return nil, "", err
	}
	spans, remaining, reason, err := r.selectRows(ctx, selector, cache.Tokens, func(layer, start, count uint32) ([]float32, error) {
		data := cache.Layers[layer].Value.Data
		stride := len(data) / int(cache.Tokens)
		return slices.Clone(data[int(start)*stride : int(start+count)*stride]), nil
	})
	if err != nil {
		return nil, "", err
	}
	if remaining == cache.Tokens {
		return cache, reason, nil
	}
	next, err := r.copyCacheRows(cache, remaining, func(value reference.Value) (reference.Value, error) {
		stride := len(value.Data) / int(cache.Tokens)
		shape, _ := tensor.WithTrailingExtent(value.Shape, uint64(remaining))
		data := make([]float32, 0, int(remaining)*stride)
		for _, span := range spans {
			data = append(data, value.Data[int(span.start)*stride:int(span.start+span.count)*stride]...)
		}
		return reference.Value{Shape: shape, Data: data}, nil
	})
	return next, reason, err
}

func (r heldRunner) selectDeviceCache(ctx context.Context, cache *deviceKVCache, selector CacheSelector) (*deviceKVCache, string, error) {
	if err := r.checkSelector(selector); err != nil {
		return nil, "", err
	}
	if cache == nil || cache.Tokens == 0 || len(cache.Values) != int(r.program.Model.CacheLayerCount()) ||
		len(cache.Keys) != len(cache.Values) || r.cacheType != dtype.F32 && r.cacheType != dtype.BF16 {
		return nil, "", errors.New("inference: selection requires a full F32 or BF16 device cache")
	}
	spans, remaining, reason, err := r.selectRows(ctx, selector, cache.Tokens, func(layer, start, count uint32) ([]float32, error) {
		view, err := cache.Values[layer].SliceLastAxisExactExtent(r.cacheType, uint64(start), uint64(count), uint64(cache.Tokens))
		if err != nil {
			return nil, err
		}
		data, err := r.cuda.ReadDeviceValuesAs(ctx, []executor.DeviceValue{view}, []dtype.Type{r.cacheType})
		if err != nil {
			return nil, err
		}
		return data[0], nil
	})
	if err != nil {
		return nil, "", err
	}
	if remaining == cache.Tokens {
		return cache, reason, nil
	}
	next, err := r.copyDeviceCacheRows(ctx, cache, remaining, func(value executor.DeviceValue, stored dtype.Type) (executor.DeviceCopy, error) {
		shape, _ := tensor.WithTrailingExtent(value.Shape, uint64(remaining))
		segments := make([]executor.DeviceCopySegment, len(spans))
		for i, span := range spans {
			view, err := value.SliceLastAxisExactExtent(stored, uint64(span.start), uint64(span.count), uint64(cache.Tokens))
			if err != nil {
				return executor.DeviceCopy{}, err
			}
			size, err := view.Shape.Bytes(stored)
			if err != nil {
				return executor.DeviceCopy{}, err
			}
			segments[i] = executor.DeviceCopySegment{Source: view.Pointer, Bytes: size}
		}
		return executor.DeviceCopy{Shape: shape, Storage: stored, Segments: segments}, nil
	})
	if err != nil {
		return nil, "", err
	}
	// The prompt already predicted the pending token. Its device feedback pointer belongs to the old owner.
	next.Logits, next.Candidates, next.Selected = cache.Logits, cache.Candidates, cache.Selected
	return next, reason, nil
}
