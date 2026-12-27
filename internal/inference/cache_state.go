package inference

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/checked"
	"overgo/internal/model"
	"overgo/internal/statecodec"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/textcheck"
)

const (
	cacheStateMagic        = "L2GKV003"
	controlledCacheMagic   = "L2GKV004"
	cacheStateHeaderSize   = 20
	cacheLayerCountBytes   = 4
	cacheRecordPrefixBytes = 8
	cacheRecordValueBytes  = 44
	cacheScalarBytes       = 4
)

// SaveCache: validated named cache state.
func (r *Runner) SaveCache(cache *KVCache) ([]byte, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	if err := r.validateCache(cache); err != nil {
		return nil, err
	}
	return marshalCache(cache)
}

// LoadCache: bounded parse; model-shape validation.
func (r *Runner) LoadCache(data []byte) (*KVCache, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	cache, err := unmarshalCache(data)
	if err != nil {
		return nil, err
	}
	// The header's tokens are checked before anything sized by them is built: a 20-byte header may claim 2^32.
	if err := r.validateCacheBounds(cache); err != nil {
		return nil, err
	}
	if r.program.Model.HasCache(model.CacheCompressedAttention) {
		materializeCompressedCachePositions(cache)
	}
	if err := r.validateCache(cache); err != nil {
		return nil, err
	}
	return cache, nil
}

// materializeCompressedCachePositions gives each layer that holds no positions the cache's own, consecutive up to its
// position; a cache whose every layer holds them builds none.
func materializeCompressedCachePositions(cache *KVCache) {
	if cache == nil || cache.Tokens == 0 || effectiveCachePosition(cache) < cache.Tokens {
		return
	}
	var data []float32
	shape := tensor.MustShape(1, 1, uint64(cache.Tokens))
	for index := range cache.Layers {
		if _, present := cache.Layers[index].States[model.CacheStatePositions]; present {
			continue
		}
		if data == nil {
			start := effectiveCachePosition(cache) - cache.Tokens
			data = make([]float32, cache.Tokens)
			for item := range data {
				data[item] = float32(start + uint32(item))
			}
		}
		if cache.Layers[index].States == nil {
			cache.Layers[index].States = make(LayerStates)
		}
		cache.Layers[index].States[model.CacheStatePositions] = LayerState{
			Mode: CacheStateToken, Value: reference.Value{Shape: shape, Data: slices.Clone(data)},
		}
	}
}

// validateCacheBounds checks a cache's tokens against the model's position invariant and its context, and its layers
// against the program's.
func (r *Runner) validateCacheBounds(cache *KVCache) error {
	if cache == nil {
		return errors.New("inference: KV cache is nil")
	}
	if cache.controlSignature != r.control.Signature() {
		return errors.New("inference: KV cache belongs to a different residual control")
	}
	if cache.Tokens == 0 {
		return errors.New("inference: KV cache token count is zero")
	}
	if err := cachePositionInvariant(r.spec, effectiveCachePosition(cache), cache.Tokens); err != nil {
		return err
	}
	if r.spec.ContextLength > 0 && cache.Tokens > r.spec.ContextLength {
		return fmt.Errorf(
			"inference: KV cache has %d active tokens, context length is %d",
			cache.Tokens,
			r.spec.ContextLength,
		)
	}
	expectedLayers := int(r.program.Model.CacheLayerCount())
	if expectedLayers == 0 {
		return errors.New("inference: model program has no cache layers")
	}
	if len(cache.Layers) != expectedLayers {
		return fmt.Errorf(
			"inference: KV cache has %d layers, need %d",
			len(cache.Layers),
			expectedLayers,
		)
	}
	return nil
}

func (r *Runner) validateCache(cache *KVCache) error {
	if err := r.validateCacheBounds(cache); err != nil {
		return err
	}
	var deepSeekPositions []float32
	for index, layer := range cache.Layers {
		for name, state := range layer.States {
			if err := validateLayerState(name, state, cache.Tokens); err != nil {
				return fmt.Errorf("inference: KV cache layer %d state %q: %w", index, name, err)
			}
		}
		plan, schema, err := r.cacheSchema(index, cache.Tokens)
		if err != nil {
			return fmt.Errorf("inference: KV cache layer %d schema: %w", index, err)
		}
		if err := validateLayerCacheSchema(layer, schema); err != nil {
			return fmt.Errorf("inference: KV cache layer %d: %w", index, err)
		}
		if plan.Attention == model.AttentionSparseLatent {
			state, present := layer.States[model.CacheStateIndexerKey]
			if r.spec.LayerHasFullIndexer(uint32(index)) {
				want := tensor.MustShape(uint64(r.spec.IndexerKeyLength), 1, uint64(cache.Tokens))
				if !present || !state.Mode.TokenAligned() || !state.Value.Shape.Equal(want) {
					return fmt.Errorf("inference: DSA cache layer %d indexer shape is invalid", index)
				}
			} else if present {
				return fmt.Errorf("inference: DSA shared layer %d has indexer state", index)
			}
		}
		if plan.Cache == model.CacheCompressedAttention {
			positions := layer.States[model.CacheStatePositions].Value.Data
			for item, value := range positions {
				position := uint32(value)
				if value < 0 || float32(position) != value || position >= effectiveCachePosition(cache) ||
					(item > 0 && position <= uint32(positions[item-1])) {
					return fmt.Errorf("inference: compressed cache layer %d positions are invalid", index)
				}
			}
			if index == 0 {
				deepSeekPositions = positions
			} else {
				for item := range positions {
					if positions[item] != deepSeekPositions[item] {
						return fmt.Errorf("inference: compressed cache layer %d positions differ", index)
					}
				}
			}
		}
		if plan.Cache == model.CacheCrossAttention {
			crossKey := layer.States[model.CacheStateCrossKey].Value.Shape.Dims[2]
			crossValue := layer.States[model.CacheStateCrossValue].Value.Shape.Dims[2]
			if crossKey != crossValue {
				return fmt.Errorf(
					"inference: encoder-decoder cache layer %d cross-attention lengths differ",
					index,
				)
			}
		}
	}
	return nil
}

func (r *Runner) cacheSchema(
	layer int,
	tokens uint32,
) (model.LayerPlan, model.LayerCacheSchema, error) {
	plan := r.layerProgram(layer).Layer()
	schema, err := r.program.Model.CacheSchema(uint32(layer), tokens)
	return plan, schema, err
}

func validateLayerCacheSchema(layer LayerCache, schema model.LayerCacheSchema) error {
	var validationErr error
	schema.RangeStates(func(name model.CacheStateName, expected model.CacheState[model.CacheValueSchema]) {
		if validationErr != nil {
			return
		}
		state, present := layer.States[name]
		if !present {
			validationErr = fmt.Errorf("required state %q is missing", name)
			return
		}
		if state.Mode != expected.Mode || !expected.Value.Matches(state.Value.Shape) {
			validationErr = fmt.Errorf("state %q shape or mode is invalid", name)
		}
	})
	if validationErr != nil {
		return validationErr
	}
	if schema.StrictStates {
		for name := range layer.States {
			if !schema.HasState(name) {
				return fmt.Errorf("state %q is unexpected", name)
			}
		}
	}
	for _, item := range []struct {
		name     string
		value    reference.Value
		expected model.CacheValueSchema
	}{
		{"key", layer.Key, schema.Primary.Key.Value},
		{"value", layer.Value, schema.Primary.Value.Value},
	} {
		if !item.expected.Matches(item.value.Shape) {
			return fmt.Errorf(
				"%s %s shape %v, need %v",
				schema.Label, item.name, item.value.Shape.Slice(), item.expected.Shape.Slice(),
			)
		}
		if _, err := reference.BorrowedValue(item.value.Shape, item.value.Data); err != nil {
			return fmt.Errorf("%s %s: %w", schema.Label, item.name, err)
		}
	}
	return nil
}

func (r *Runner) validateEncoderDecoderCache(cache *KVCache, encoderTokens uint64) error {
	if err := r.validateCache(cache); err != nil {
		return err
	}
	for index, layer := range cache.Layers {
		_, schema, schemaErr := r.cacheSchema(index, cache.Tokens)
		if schemaErr != nil {
			return schemaErr
		}
		expected, present := schema.State(model.CacheStateCrossKey)
		actual := layer.States[model.CacheStateCrossKey].Value.Shape
		if !present || !expected.Value.MatchesTrailingExtent(actual, encoderTokens) {
			return fmt.Errorf(
				"inference: encoder-decoder cache layer %d has incompatible encoder extent",
				index,
			)
		}
	}
	return nil
}

// RemoveCacheRange: active-range delete; absolute position retained.
func (r *Runner) RemoveCacheRange(
	cache *KVCache,
	start, discard uint32,
) (*KVCache, error) {
	if r == nil {
		return nil, errRunnerNil
	}
	if err := r.validateCache(cache); err != nil {
		return nil, err
	}
	if discard == 0 {
		return cloneCache(cache), nil
	}
	end := uint64(start) + uint64(discard)
	if start >= cache.Tokens ||
		end > uint64(cache.Tokens) ||
		discard >= cache.Tokens {
		return nil, fmt.Errorf(
			"inference: cache range [%d,%d) is invalid for a %d-token cache; at least one token must remain",
			start,
			end,
			cache.Tokens,
		)
	}
	remaining := cache.Tokens - discard
	result := &KVCache{
		controlSignature: cache.controlSignature,
		Layers:           make([]LayerCache, len(cache.Layers)),
		Tokens:           remaining,
		Position:         effectiveCachePosition(cache),
	}
	if r.forwardProgram().Session == model.ForwardSessionEncoderDecoder {
		// T5 relative positions: translation-invariant; compact rows.
		result.Position = remaining
	}
	for index, layer := range cache.Layers {
		_, schema, err := r.cacheSchema(index, cache.Tokens)
		if err != nil {
			return nil, fmt.Errorf("inference: remove cache layer %d schema: %w", index, err)
		}
		states, err := editLayerStates(layer.States, start, discard)
		if err != nil {
			return nil, fmt.Errorf("inference: remove cache layer %d named states: %w", index, err)
		}
		key, err := editPrimaryCacheValue(
			layer.Key, schema.Primary.Key.Mode, start, discard,
		)
		if err != nil {
			return nil, fmt.Errorf("inference: remove cache layer %d key range: %w", index, err)
		}
		value, err := editPrimaryCacheValue(
			layer.Value, schema.Primary.Value.Mode, start, discard,
		)
		if err != nil {
			return nil, fmt.Errorf("inference: remove cache layer %d value range: %w", index, err)
		}
		result.Layers[index] = LayerCache{Key: key, Value: value, States: states}
	}
	return result, nil
}

func editPrimaryCacheValue(
	value reference.Value,
	mode model.CacheStateMode,
	start, discard uint32,
) (reference.Value, error) {
	if mode == model.CacheStateFixed {
		return value.Clone(), nil
	}
	return value.RemoveTrailingRange(uint64(start), uint64(discard))
}

func (r *Runner) cacheForAppendKeeping(
	cache *KVCache,
	incoming int,
	contextShift bool,
	keep uint32,
	requestedDiscard int,
) (*KVCache, error) {
	if cache == nil || incoming <= 0 {
		return cache, nil
	}
	discard, needed, err := planContextShift(
		cache.Tokens, incoming, r.spec.ContextLength, keep, requestedDiscard, contextShift,
	)
	if err != nil {
		return nil, err
	}
	if !needed {
		return cache, nil
	}
	return r.RemoveCacheRange(cache, keep, discard)
}

func planContextShift(
	tokens uint32,
	incoming int,
	contextLength, keep uint32,
	requested int,
	enabled bool,
) (discard uint32, needed bool, err error) {
	if incoming <= 0 || uint64(tokens)+uint64(incoming) <= uint64(contextLength) || !enabled {
		return 0, false, nil
	}
	if uint64(incoming) > uint64(contextLength) {
		return 0, false, fmt.Errorf(
			"inference: new token count %d exceeds context length %d", incoming, contextLength,
		)
	}
	discard, err = contextDiscardCount(tokens, incoming, contextLength, keep, requested)
	return discard, err == nil, err
}

func contextDiscardCount(
	tokens uint32,
	incoming int,
	contextLength, keep uint32,
	requested int,
) (uint32, error) {
	if keep >= tokens {
		return 0, fmt.Errorf(
			"inference: cannot preserve %d initial tokens in a %d-token cache",
			keep,
			tokens,
		)
	}
	minimum := uint64(tokens) + uint64(incoming) - uint64(contextLength)
	maximum := uint64(tokens - keep - 1)
	if minimum > maximum {
		return 0, fmt.Errorf(
			"inference: cannot preserve %d initial tokens while fitting %d new tokens in a %d-token context",
			keep,
			incoming,
			contextLength,
		)
	}
	discard := minimum
	switch {
	case requested > 0:
		discard = max(discard, uint64(requested))
	case requested == 0:
		discard = max(discard, uint64(tokens-keep)/2)
	}
	discard = min(discard, maximum)
	return uint32(discard), nil
}

func effectiveKeepTokens(requested, promptTokens int, contextLength uint32) uint32 {
	if requested == 0 || promptTokens <= 0 || contextLength == 0 {
		return 0
	}
	keep := requested
	if keep < 0 || keep > promptTokens {
		keep = promptTokens
	}
	// Upstream-compatible four-token safety margin.
	maximum := max(0, int(contextLength)-4)
	keep = min(keep, maximum)
	return uint32(keep)
}

// cachePositionInvariant validates the next decode position against the
// active KV entries. Sequential rope advances one position per token, so
// a next position below the token count is corruption. A declared
// multi-section rotary embedding advances vision tokens by grid extent
// rather than token count, so a multimodal prompt's next position
// legitimately trails its KV entries and only zero refuses.
func cachePositionInvariant(spec model.Spec, position, tokens uint32) error {
	sectioned := false
	for _, section := range spec.RopeSections {
		if section != 0 {
			sectioned = true
			break
		}
	}
	if sectioned {
		if position == 0 && tokens != 0 {
			return fmt.Errorf("inference: KV cache next position is zero with %d active tokens", tokens)
		}
		return nil
	}
	if position < tokens {
		return fmt.Errorf(
			"inference: KV cache next position %d precedes its %d active tokens",
			position,
			tokens,
		)
	}
	return nil
}

func effectiveCachePosition(cache *KVCache) uint32 {
	if cache == nil {
		return 0
	}
	if cache.Position == 0 {
		// v1/in-memory zero: append-only position.
		return cache.Tokens
	}
	return cache.Position
}

func cloneCache(cache *KVCache) *KVCache {
	result := &KVCache{
		controlSignature: cache.controlSignature,
		Layers:           make([]LayerCache, len(cache.Layers)),
		Tokens:           cache.Tokens,
		Position:         effectiveCachePosition(cache),
	}
	for index, layer := range cache.Layers {
		result.Layers[index] = LayerCache{
			Key:   layer.Key.Clone(),
			Value: layer.Value.Clone(),
			States: layer.States.CloneValues(func(value reference.Value) reference.Value {
				return value.Clone()
			}),
		}
	}
	return result
}

func editLayerStates(
	states LayerStates,
	start, discard uint32,
) (LayerStates, error) {
	if states == nil {
		return nil, nil
	}
	result := make(LayerStates, len(states))
	for name, state := range states {
		value, err := editPrimaryCacheValue(state.Value, state.Mode, start, discard)
		if err != nil {
			return nil, fmt.Errorf("state %q: %w", name, err)
		}
		state.Value = value
		result[name] = state
	}
	return result, nil
}

func marshalCache(cache *KVCache) ([]byte, error) {
	if cache == nil {
		return nil, errors.New("inference: KV cache is nil")
	}
	total := uint64(cacheStateHeaderSize)
	controlled := cache.controlSignature != [32]byte{}
	if controlled {
		total += uint64(len(cache.controlSignature))
	}
	for index, layer := range cache.Layers {
		var ok bool
		total, ok = checked.Add64(total, cacheLayerCountBytes)
		if !ok {
			return nil, errors.New("inference: KV cache state size overflows")
		}
		records := cacheLayerRecords(layer)
		for _, record := range records {
			if record.mode != 0 {
				if err := validateLayerState(model.CacheStateName(record.name), LayerState{
					Mode: record.mode, Value: record.value,
				}, cache.Tokens); err != nil {
					return nil, fmt.Errorf("inference: KV cache layer %d state %q: %w", index, record.name, err)
				}
			} else if _, err := reference.BorrowedValue(record.value.Shape, record.value.Data); err != nil {
				return nil, fmt.Errorf("inference: KV cache layer %d state %q: %w", index, record.name, err)
			}
			bytes, ok := checked.Bytes(uint64(len(record.value.Data)), cacheScalarBytes)
			recordSize, okSize := checked.Add64(
				cacheRecordPrefixBytes, uint64(len(record.name)), cacheRecordValueBytes, bytes,
			)
			if !ok || !okSize {
				return nil, errors.New("inference: KV cache state size overflows")
			}
			total, ok = checked.Add64(total, recordSize)
			if !ok {
				return nil, errors.New("inference: KV cache state size overflows")
			}
		}
	}
	if total > uint64(math.MaxInt) {
		return nil, errors.New("inference: KV cache state exceeds addressable memory")
	}
	encoder := statecodec.NewEncoderCapacity(uint64(math.MaxInt), total)
	if controlled {
		encoder.Raw([]byte(controlledCacheMagic))
		encoder.Raw(cache.controlSignature[:])
	} else {
		encoder.Raw([]byte(cacheStateMagic))
	}
	encoder.U32(cache.Tokens)
	encoder.U32(effectiveCachePosition(cache))
	encoder.U32(uint32(len(cache.Layers)))
	for _, layer := range cache.Layers {
		records := cacheLayerRecords(layer)
		encoder.U32(uint32(len(records)))
		for _, record := range records {
			encoder.String32(record.name)
			encoder.U32(uint32(record.mode))
			writeCacheValue(encoder, record.value)
		}
	}
	return encoder.Data()
}

type cacheLayerRecord struct {
	name  string
	mode  CacheStateMode
	value reference.Value
}

func cacheLayerRecords(layer LayerCache) []cacheLayerRecord {
	records := make([]cacheLayerRecord, 0, 2+len(layer.States))
	records = append(records,
		cacheLayerRecord{name: "key", value: layer.Key},
		cacheLayerRecord{name: "value", value: layer.Value},
	)
	for _, name := range layer.States.SortedNames() {
		state := layer.States[name]
		records = append(records, cacheLayerRecord{name: string(name), mode: state.Mode, value: state.Value})
	}
	return records
}

func writeCacheValue(encoder *statecodec.Encoder, value reference.Value) {
	encoder.U32(uint32(value.Shape.Rank))
	for _, dimension := range value.Shape.Dims {
		encoder.U64(dimension)
	}
	encoder.U64(uint64(len(value.Data)))
	for _, item := range value.Data {
		encoder.F32(item)
	}
}

func unmarshalCache(data []byte) (*KVCache, error) {
	decoder := statecodec.NewDecoder(data, uint64(math.MaxInt))
	magic := string(decoder.Raw(8))
	var signature [32]byte
	if magic == controlledCacheMagic {
		copy(signature[:], decoder.Raw(uint64(len(signature))))
		if signature == [32]byte{} {
			return nil, errors.New("inference: controlled KV cache has no identity")
		}
	} else if magic != cacheStateMagic {
		return nil, errors.New("inference: KV cache state has invalid magic or version")
	}
	tokens := decoder.U32()
	position := decoder.U32()
	layers := decoder.U32()
	if decoder.Err() != nil {
		return nil, errors.New("inference: KV cache state is truncated")
	}
	if uint64(layers) > decoder.Remaining()/cacheLayerCountBytes {
		return nil, errors.New("inference: KV cache state layer count exceeds payload")
	}
	result := &KVCache{
		controlSignature: signature,
		Layers:           make([]LayerCache, int(layers)),
		Tokens:           tokens,
		Position:         position,
	}
	// SaveCache writes a cache's effective position, never zero for one that holds tokens: a zero is no state it wrote.
	if result.Position == 0 {
		return nil, errors.New("inference: KV cache state position is zero")
	}
	readValue := func() (reference.Value, error) {
		rank := decoder.U32()
		dimensions := make([]uint64, tensor.MaxDimensions)
		for index := range tensor.MaxDimensions {
			dimensions[index] = decoder.U64()
		}
		count := decoder.U64()
		bytes, ok := checked.Bytes(count, cacheScalarBytes)
		if decoder.Err() != nil || !ok || count > uint64(math.MaxInt) || bytes > decoder.Remaining() {
			return reference.Value{}, errors.New("inference: KV cache tensor data is truncated or too large")
		}
		shape, err := tensor.NewShapePrefix(dimensions, rank)
		if err != nil {
			return reference.Value{}, fmt.Errorf("inference: KV cache tensor shape: %w", err)
		}
		elements, err := shape.Elements()
		if err != nil || elements != count {
			return reference.Value{}, errors.Join(err, errors.New("inference: KV cache tensor element count differs from shape"))
		}
		values := make([]float32, int(count))
		for index := range values {
			values[index] = decoder.F32()
		}
		return reference.Value{Shape: shape, Data: values}, nil
	}
	for index := range result.Layers {
		stateCount := decoder.U32()
		if decoder.Err() != nil {
			return nil, fmt.Errorf("inference: KV cache layer %d state count is truncated", index)
		}
		if stateCount < 2 {
			return nil, fmt.Errorf("inference: KV cache layer %d state count %d is invalid", index, stateCount)
		}
		seen := make(map[string]struct{})
		layer := LayerCache{}
		for range stateCount {
			name := decoder.String32(decoder.Remaining())
			if decoder.Err() != nil || name == "" {
				return nil, fmt.Errorf("inference: KV cache layer %d state name is invalid", index)
			}
			if !textcheck.LowerIdentifier(name, len(name)) {
				return nil, fmt.Errorf("inference: KV cache layer %d state name %q is invalid", index, name)
			}
			if _, duplicate := seen[name]; duplicate {
				return nil, fmt.Errorf("inference: KV cache layer %d state name %q is duplicated", index, name)
			}
			seen[name] = struct{}{}
			mode := CacheStateMode(decoder.U32())
			if decoder.Err() != nil {
				return nil, fmt.Errorf("inference: KV cache layer %d state %q mode is truncated", index, name)
			}
			value, err := readValue()
			if err != nil {
				return nil, fmt.Errorf("inference: KV cache layer %d state %q: %w", index, name, err)
			}
			switch name {
			case "key":
				if mode != 0 {
					return nil, fmt.Errorf("inference: KV cache layer %d key mode %d is invalid", index, mode)
				}
				layer.Key = value
			case "value":
				if mode != 0 {
					return nil, fmt.Errorf("inference: KV cache layer %d value mode %d is invalid", index, mode)
				}
				layer.Value = value
			default:
				state := LayerState{Mode: mode, Value: value}
				stateName := model.CacheStateName(name)
				if err := validateLayerState(stateName, state, tokens); err != nil {
					return nil, fmt.Errorf("inference: KV cache layer %d state %q: %w", index, name, err)
				}
				if layer.States == nil {
					layer.States = make(LayerStates)
				}
				layer.States[stateName] = state
			}
		}
		if _, found := seen["key"]; !found {
			return nil, fmt.Errorf("inference: KV cache layer %d key state is missing", index)
		}
		if _, found := seen["value"]; !found {
			return nil, fmt.Errorf("inference: KV cache layer %d value state is missing", index)
		}
		result.Layers[index] = layer
	}
	if err := decoder.Done(); err != nil {
		return nil, errors.New("inference: KV cache state has trailing data")
	}
	return result, nil
}

func validateLayerState(name model.CacheStateName, state LayerState, tokens uint32) error {
	if !textcheck.LowerIdentifier(string(name), len(name)) || name == "key" || name == "value" {
		return errors.New("invalid name")
	}
	if !state.Mode.Valid() {
		return fmt.Errorf("invalid mode %d", state.Mode)
	}
	if _, err := reference.BorrowedValue(state.Value.Shape, state.Value.Data); err != nil {
		return err
	}
	if !state.Mode.MatchesTokenExtent(state.Value.Shape, tokens) {
		return fmt.Errorf("token-aligned shape %v does not contain %d tokens", state.Value.Shape.Slice(), tokens)
	}
	return nil
}
