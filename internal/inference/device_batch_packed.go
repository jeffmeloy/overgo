package inference

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/model"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

type deviceCohortKey struct {
	tokens, position uint32
}

func (r heldRunner) forwardPackedDeviceCohortsLocked(
	ctx context.Context,
	appends []deviceBatchAppend,
	plan deviceOutputPlan,
) ([]*deviceKVCache, bool, error) {
	// A cell runner's cells are one sequence's each, so its appends run as branches.
	if len(appends) < 2 || !r.forwardProgram().DeviceBatchSelection() || r.cellsRunner() {
		return nil, false, nil
	}
	for _, item := range appends {
		if item.Past != nil && item.Past.storage != nil {
			return nil, false, nil
		}
	}
	packed, remainder := planDeviceCohorts(appends)
	if len(packed) == 0 {
		return nil, false, nil
	}
	next := make([]*deviceKVCache, len(appends))
	fail := func(cause error) ([]*deviceKVCache, bool, error) {
		for _, cache := range next {
			if cache != nil {
				cause = errors.Join(cause, cache.Release())
			}
		}
		return nil, true, cause
	}
	execute := func(indices []int, packed bool) error {
		items := make([]deviceBatchAppend, len(indices))
		for item, index := range indices {
			items[item] = appends[index]
		}
		var caches []*deviceKVCache
		var err error
		if packed {
			caches, err = r.forwardPackedDeviceBatchLocked(ctx, items, plan)
		} else {
			caches, err = r.forwardDeviceCachedBranchedBatchLocked(ctx, items, plan)
		}
		if err != nil {
			return err
		}
		if len(caches) != len(indices) {
			differs := errors.New("inference: device cohort result count differs")
			for _, cache := range caches {
				if cache != nil {
					differs = errors.Join(differs, cache.Release())
				}
			}
			return differs
		}
		for item, index := range indices {
			next[index] = caches[item]
		}
		return nil
	}
	for _, cohort := range packed {
		if err := execute(cohort, true); err != nil {
			return fail(err)
		}
	}
	if len(remainder) > 0 {
		if err := execute(remainder, false); err != nil {
			return fail(err)
		}
	}
	return next, true, nil
}

func planDeviceCohorts(appends []deviceBatchAppend) ([][]int, []int) {
	cohorts := make([][]int, 0)
	byKey := make(map[deviceCohortKey]int)
	remainder := make([]int, 0)
	for index, item := range appends {
		if item.Past == nil || len(item.Tokens) != 1 {
			remainder = append(remainder, index)
			continue
		}
		key := deviceCohortKey{tokens: item.Past.Tokens, position: item.Past.Position}
		cohort, ok := byKey[key]
		if !ok {
			cohort = len(cohorts)
			byKey[key] = cohort
			cohorts = append(cohorts, nil)
		}
		cohorts[cohort] = append(cohorts[cohort], index)
	}
	packed := cohorts[:0]
	for _, cohort := range cohorts {
		if len(cohort) < 2 {
			remainder = append(remainder, cohort...)
			continue
		}
		packed = append(packed, cohort)
	}
	if len(packed) == 0 {
		return nil, remainder
	}
	slices.Sort(remainder)
	return packed, remainder
}

func (r heldRunner) forwardPackedDeviceBatchLocked(
	ctx context.Context,
	appends []deviceBatchAppend,
	plan deviceOutputPlan,
) ([]*deviceKVCache, error) {
	packedPast, feedback, packedOwner, err := r.packDeviceBatchCaches(ctx, appends, newGreedyFeedback(plan, appends))
	if err != nil {
		return nil, err
	}
	if packedOwner != nil {
		defer packedOwner.Release()
	}
	tokens := make([]tokenizer.TokenID, len(appends))
	for index, item := range appends {
		tokens[index] = item.Tokens[0]
	}
	session, err := r.compilePackedBatch(ctx, tokens, packedPast, feedback, plan, nil)
	if err != nil {
		return nil, err
	}
	execution := session.execution
	retained, err := r.cuda.ExecuteRetainedCompiled(ctx, execution.Graph, session.hostFeeds, execution.Inputs, nil, nil)
	if err != nil {
		return nil, err
	}
	return r.assemblePackedCaches(ctx, retained, session.graphs[0], appends, plan)
}

func (r heldRunner) compilePackedBatch(ctx context.Context, tokens []tokenizer.TokenID, packedPast *deviceKVCache,
	feedback executor.DeviceValue, plan deviceOutputPlan, packed *cellBatch,
) (*deviceDecodeSession, error) {
	sequences := uint64(len(tokens))
	var capacity uint32
	if packed != nil {
		capacity = packed.capacity
		if packed.prompt {
			sequences = 1
		}
	}
	builder := r.newGraphBuilder()
	hostFeeds := make(map[*tensor.Tensor]reference.Value)
	var deviceFeeds tensor.InputBindings[driver.DevicePtr]
	graph, err := r.buildDeviceCachedBatchBranch(
		ctx, builder, 0, tokens, packedPast, feedback, sequences, plan,
		tensor.CacheWriteConcat, hostFeeds, &deviceFeeds, nil, nil, capacity, false, packed,
	)
	if err != nil {
		return nil, fmt.Errorf("inference: packed device batch: %w", err)
	}
	outputs := decodeGraphOutputs(graph, plan)
	if err := builder.Err(); err != nil {
		return nil, err
	}
	execution, err := executor.CompileIndexed(outputs...)
	if err != nil {
		return nil, err
	}
	if err := plan.readBack(execution.Graph, graph); err != nil {
		return nil, err
	}
	if err := execution.Inputs.Bind(deviceFeeds); err != nil {
		return nil, err
	}
	return &deviceDecodeSession{execution: execution, graphs: []deviceBatchGraph{graph}, hostFeeds: hostFeeds}, nil
}

func (r heldRunner) assemblePackedCaches(ctx context.Context, retained *executor.RetainedOutputs,
	graph deviceBatchGraph, appends []deviceBatchAppend, plan deviceOutputPlan,
) ([]*deviceKVCache, error) {
	var err error
	fail := func(cause error) ([]*deviceKVCache, error) {
		return nil, errors.Join(cause, retained.Release())
	}
	packedKeys := make([]executor.DeviceValue, len(graph.keys))
	packedValues := make([]executor.DeviceValue, len(graph.values))
	packedStates := make([]deviceLayerStates, len(graph.states))
	for layer := range graph.keys {
		if r.holdsCells(layer) {
			continue
		}
		var present bool
		packedKeys[layer], present = retained.Value(graph.keys[layer])
		if !present {
			return fail(fmt.Errorf("inference: packed key is missing for layer %d", layer))
		}
		packedValues[layer], present = retained.Value(graph.values[layer])
		if !present {
			return fail(fmt.Errorf("inference: packed value is missing for layer %d", layer))
		}
		if len(graph.states[layer]) != 0 {
			packedStates[layer] = make(deviceLayerStates, len(graph.states[layer]))
			for name, state := range graph.states[layer] {
				value, ok := retained.Value(state.Value)
				if !ok {
					return fail(fmt.Errorf("inference: packed state %q is missing for layer %d", name, layer))
				}
				packedStates[layer][name] = deviceLayerState{Mode: state.Mode, Value: value}
			}
		}
	}
	next := make([]*deviceKVCache, len(appends))
	for sequence, item := range appends {
		cache := &deviceKVCache{
			Keys: make([]executor.DeviceValue, len(graph.keys)), Values: make([]executor.DeviceValue, len(graph.values)),
			States: make([]deviceLayerStates, len(graph.states)),
			Tokens: uint32(len(item.Tokens)), Position: uint32(len(item.Tokens)),
		}
		if item.Past != nil {
			cache.Tokens += item.Past.Tokens
			cache.Position += item.Past.Position
		}
		for layer := range cache.Keys {
			if r.holdsCells(layer) {
				continue
			}
			var key, value tensor.Shape
			if item.Past == nil {
				_, schema, err := r.deviceCacheSchema(layer, 0)
				if err != nil {
					return fail(err)
				}
				key, value = schema.Primary.Key.Value.Shape, schema.Primary.Value.Value.Shape
			} else {
				key, value = item.Past.Keys[layer].Shape, item.Past.Values[layer].Shape
			}
			cache.Keys[layer], err = executor.SplitPackedValue(
				packedKeys[layer], key, r.cacheType, uint64(sequence),
			)
			if err != nil {
				return fail(fmt.Errorf("inference: split packed key layer %d: %w", layer, err))
			}
			cache.Values[layer], err = executor.SplitPackedValue(
				packedValues[layer], value, r.cacheType, uint64(sequence),
			)
			if err != nil {
				return fail(fmt.Errorf("inference: split packed value layer %d: %w", layer, err))
			}
			if len(packedStates[layer]) != 0 {
				cache.States[layer] = make(deviceLayerStates, len(packedStates[layer]))
				for name, state := range packedStates[layer] {
					template, ok := item.Past.States[layer][name]
					if !ok {
						return fail(fmt.Errorf("inference: packed state %q has no template at layer %d", name, layer))
					}
					value, splitErr := executor.SplitPackedValue(
						state.Value, template.Value.Shape, dtype.F32, uint64(sequence),
					)
					if splitErr != nil {
						return fail(fmt.Errorf("inference: split packed state %q layer %d: %w", name, layer, splitErr))
					}
					cache.States[layer][name] = deviceLayerState{Mode: state.Mode, Value: value}
				}
			}
		}
		if err = rebuildDeviceCachePages(cache, r.program.Decode.Session, r.cacheType); err != nil {
			return fail(err)
		}
		next[sequence] = cache
	}
	if err = plan.collect(ctx, r, retained, graph, next); err != nil {
		return fail(err)
	}
	owner := newDeviceCacheOwner(retained, len(next))
	for _, cache := range next {
		cache.owner = owner
	}
	return next, nil
}

// packDeviceBatchCaches packs the appends' pasts and their greedy feedback into one sequence axis, as views where
// they lie side by side and as copies otherwise; the packed feedback is zero without feedback.
func (r heldRunner) packDeviceBatchCaches(
	ctx context.Context,
	appends []deviceBatchAppend,
	feedback greedyFeedback,
) (*deviceKVCache, executor.DeviceValue, *executor.RetainedOutputs, error) {
	fail := func(err error) (*deviceKVCache, executor.DeviceValue, *executor.RetainedOutputs, error) {
		return nil, executor.DeviceValue{}, nil, err
	}
	first := appends[0].Past
	if first == nil || len(first.Keys) != len(r.weights.Layers) || len(first.Values) != len(r.weights.Layers) {
		return fail(errors.New("inference: packed device cache layer count differs"))
	}
	for _, item := range appends[1:] {
		if item.Past == nil || len(item.Past.Keys) != len(first.Keys) ||
			len(item.Past.Values) != len(first.Values) || len(item.Past.States) != len(first.States) {
			return fail(errors.New("inference: packed device cache layout differs"))
		}
	}
	if packed, selection, ok := r.packedDeviceBatchView(appends, feedback); ok {
		return packed, selection, nil, nil
	}
	copies := make([]executor.DeviceCopy, 0, len(first.Keys)*2)
	stateNames := make([][]model.CacheStateName, len(first.Keys))
	// The keys and values pack at the cache's type, the states and selection at F32.
	collect := func(stored dtype.Type, selectValue func(*deviceKVCache) executor.DeviceValue) error {
		values := make([]executor.DeviceValue, len(appends))
		for index, item := range appends {
			values[index] = selectValue(item.Past)
		}
		copySpec, copyErr := executor.PackedCopy(values, stored)
		if copyErr != nil {
			return copyErr
		}
		copies = append(copies, copySpec)
		return nil
	}
	for layer := range first.Keys {
		if r.holdsCells(layer) {
			continue
		}
		if err := collect(r.cacheType, func(cache *deviceKVCache) executor.DeviceValue { return cache.Keys[layer] }); err != nil {
			return fail(fmt.Errorf("inference: pack key layer %d: %w", layer, err))
		}
		if err := collect(r.cacheType, func(cache *deviceKVCache) executor.DeviceValue { return cache.Values[layer] }); err != nil {
			return fail(fmt.Errorf("inference: pack value layer %d: %w", layer, err))
		}
		if layer < len(first.States) {
			stateNames[layer] = first.States[layer].SortedNames()
		}
		for _, name := range stateNames[layer] {
			if err := collect(dtype.F32, func(cache *deviceKVCache) executor.DeviceValue {
				return cache.States[layer][name].Value
			}); err != nil {
				return fail(fmt.Errorf("inference: pack state %q layer %d: %w", name, layer, err))
			}
		}
	}
	if len(feedback) != 0 {
		copySpec, err := executor.PackedCopy(feedback, dtype.F32)
		if err != nil {
			return fail(fmt.Errorf("inference: pack device selection: %w", err))
		}
		copies = append(copies, copySpec)
	}
	owner, values, err := r.cuda.CopyDeviceValues(ctx, copies)
	if err != nil {
		return fail(err)
	}
	packed := &deviceKVCache{
		Keys: make([]executor.DeviceValue, len(first.Keys)), Values: make([]executor.DeviceValue, len(first.Values)),
		States: make([]deviceLayerStates, len(first.States)), Tokens: first.Tokens,
		Position: first.Position,
	}
	valueIndex := 0
	for layer := range packed.Keys {
		if r.holdsCells(layer) {
			continue
		}
		packed.Keys[layer], packed.Values[layer] = values[valueIndex], values[valueIndex+1]
		valueIndex += tensor.PairedExtent
		if len(stateNames[layer]) != 0 {
			packed.States[layer] = make(deviceLayerStates, len(stateNames[layer]))
			for _, name := range stateNames[layer] {
				mode := first.States[layer][name].Mode
				packed.States[layer][name] = deviceLayerState{Mode: mode, Value: values[valueIndex]}
				valueIndex++
			}
		}
	}
	var selection executor.DeviceValue
	if len(feedback) != 0 {
		selection = values[valueIndex]
		selection.Shape = tensor.MustShape(uint64(len(appends)))
	}
	return packed, selection, owner, nil
}

// packedDeviceBatchView is the appends' pasts and their feedback as one packed cache and selection where they lie side
// by side, their keys and values at the cache type.
func (r *Runner) packedDeviceBatchView(appends []deviceBatchAppend, feedback greedyFeedback) (*deviceKVCache, executor.DeviceValue, bool) {
	first := appends[0].Past
	packed := &deviceKVCache{
		Keys: make([]executor.DeviceValue, len(first.Keys)), Values: make([]executor.DeviceValue, len(first.Values)),
		States: make([]deviceLayerStates, len(first.States)), Tokens: first.Tokens,
		Position: first.Position,
	}
	// packDeviceBatchCaches already checked the layer counts. PackedView
	// retains just the device address and shape, so reuse the row buffers.
	keys := make([]executor.DeviceValue, len(appends))
	values := make([]executor.DeviceValue, len(appends))
	for layer := range packed.Keys {
		if r.holdsCells(layer) {
			continue
		}
		for i, item := range appends {
			keys[i], values[i] = item.Past.Keys[layer], item.Past.Values[layer]
		}
		var keyOK, valueOK bool
		packed.Keys[layer], keyOK = executor.PackedView(keys, r.cacheType)
		packed.Values[layer], valueOK = executor.PackedView(values, r.cacheType)
		if !keyOK || !valueOK {
			return nil, executor.DeviceValue{}, false
		}
		if layer >= len(first.States) {
			continue
		}
		for _, name := range first.States[layer].SortedNames() {
			for i, item := range appends {
				state, present := item.Past.States[layer][name]
				if !present {
					return nil, executor.DeviceValue{}, false
				}
				values[i] = state.Value
			}
			state, stateOK := executor.PackedView(values, dtype.F32)
			if !stateOK {
				return nil, executor.DeviceValue{}, false
			}
			if packed.States[layer] == nil {
				packed.States[layer] = make(deviceLayerStates)
			}
			packed.States[layer][name] = deviceLayerState{
				Mode: first.States[layer][name].Mode, Value: state,
			}
		}
	}
	var selection executor.DeviceValue
	if len(feedback) != 0 {
		var ok bool
		if selection, ok = executor.PackedView(feedback, dtype.F32); !ok {
			return nil, executor.DeviceValue{}, false
		}
		selection.Shape = tensor.MustShape(uint64(len(appends)))
	}
	return packed, selection, true
}
