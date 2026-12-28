package inference

import (
	"context"
	"fmt"

	"overgo/internal/cuda/driver"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

func (r heldRunner) forwardDenseLayersPreloaded(
	ctx context.Context,
	activation reference.Value,
	embeddingSkip reference.Value,
	perLayerInputs []reference.Value,
	positions []uint32,
	multiPositions *modelapi.MultiAxisPositions,
	deepstackBase reference.Value,
	deepstackInputs []reference.Value,
	attentionBlockIDs []float32,
	cache *KVCache,
	nextCache *KVCache,
	visualMode bool,
	applyOutputNorm bool,
	capture *layerInputCapture,
) (reference.Value, *KVCache, error) {
	runtime := r.newInferenceGraphRuntime(ctx)
	builder := runtime.builder
	input := runtime.input("model.input", activation)
	current := input
	hostFeeds := runtime.host
	var deviceFeeds tensor.InputBindings[driver.DevicePtr]
	var attentionBlockInput *tensor.Tensor
	if len(attentionBlockIDs) > 0 {
		shape := tensor.MustShape(uint64(len(attentionBlockIDs)))
		attentionBlockInput = builder.Input("model.attention_block_ids", dtype.F32, shape)
		hostFeeds[attentionBlockInput] = reference.Value{Shape: shape, Data: attentionBlockIDs}
	}
	keys := make([]*tensor.Tensor, len(nextCache.Layers))
	values := make([]*tensor.Tensor, len(nextCache.Layers))
	captured := make(map[int32]*tensor.Tensor)
	var attnQueryNode *tensor.Tensor
	loop, shared, err := r.weights.BindLoop(runtime.weight)
	if err != nil {
		return reference.Value{}, nil, err
	}
	for layerIndex := range nextCache.Layers {
		program := r.layerProgram(layerIndex)
		plan := program.Layer()
		if stream := deepstackInputForLayer(plan.DeepstackBefore, deepstackBase, deepstackInputs); stream != nil {
			deepstack := builder.Input(
				fmt.Sprintf("blk.%d.deepstack_input", layerIndex), dtype.F32, stream.Shape,
			)
			hostFeeds[deepstack] = *stream
			current = builder.Add(current, deepstack)
		}
		if capture.wants(layerIndex) {
			captured[int32(layerIndex)] = current
		}
		info := r.weights.Layers[plan.Layer]
		var graphWeights model.LayerGraphWeights
		if loop != nil {
			graphWeights = shared[plan.Layer]
		} else {
			graphWeights, err = runtime.layer(info, fmt.Sprintf("blk.%d.", layerIndex))
			if err != nil {
				return reference.Value{}, nil, err
			}
		}
		if visualMode {
			if err := r.applyCogVLMVisualWeights(
				ctx, builder, info, &graphWeights, nil, &deviceFeeds,
			); err != nil {
				return reference.Value{}, nil, err
			}
		}
		sideInputs := layerSideInputs{embeddingSkip: input, attentionBlock: attentionBlockInput}
		if len(perLayerInputs) > 0 {
			perLayer := builder.Input(
				fmt.Sprintf("blk.%d.per_layer_input", layerIndex),
				dtype.F32,
				perLayerInputs[layerIndex].Shape,
			)
			hostFeeds[perLayer] = perLayerInputs[layerIndex]
			sideInputs.perLayerInput = perLayer
		}
		if _, err := bindLayerSideInputs(
			builder, r.spec, positions, plan, hostFeeds, &graphWeights, sideInputs,
		); err != nil {
			return reference.Value{}, nil, err
		}
		var pastKey, pastValue *tensor.Tensor
		if plan.SharedKV {
			pastKey, pastValue = keys[plan.KVSource], values[plan.KVSource]
		} else if cache != nil || plan.Recurrent {
			var past *LayerCache
			if cache != nil {
				past = &cache.Layers[layerIndex]
			}
			pair, err := r.hostLayerCacheInputs(builder, layerIndex, past, hostFeeds)
			if err != nil {
				return reference.Value{}, nil, err
			}
			pastKey, pastValue = pair.key, pair.value
		}
		var axes *[4][]uint32
		if multiPositions != nil {
			converted := [4][]uint32(*multiPositions)
			axes = &converted
		}
		result, err := program.Build(model.CachedBlockContext{
			Builder: builder, Input: current, Positions: positions, MultiPositions: axes,
			PastKey: pastKey, PastValue: pastValue, Layer: plan.Layer, Loop: loop, Recurrent: plan.Recurrent,
		}, graphWeights)
		if err != nil {
			return reference.Value{}, nil, err
		}
		current = r.control.Apply(builder, hostFeeds, "", layerIndex+1, result.Output)
		if stream := deepstackInputForLayer(plan.DeepstackAfter, deepstackBase, deepstackInputs); stream != nil {
			deepstack := builder.Input(
				fmt.Sprintf("blk.%d.deepstack_output", layerIndex), dtype.F32, stream.Shape,
			)
			hostFeeds[deepstack] = *stream
			current = builder.Add(current, deepstack)
		}
		keys[layerIndex] = result.Key
		values[layerIndex] = result.Value
		if capture != nil && capture.attnLayer == int32(layerIndex) && result.Query != nil {
			attnQueryNode = result.Query
			capture.attnScale = result.AttentionScale
			capture.attnHeads = int(r.spec.LayerHeadCount(plan.Layer))
			capture.attnKV = int(r.spec.LayerKVHeadCount(plan.Layer))
			capture.attnDim = int(r.spec.KeyLength)
		}
	}
	if applyOutputNorm {
		normalized, normErr := r.buildOutputNorm(builder, current, runtime.weight)
		if normErr != nil {
			return reference.Value{}, nil, normErr
		}
		current = normalized
	}
	outputs := []*tensor.Tensor{current}
	seenOutputs := map[*tensor.Tensor]struct{}{current: {}}
	for layerIndex := range keys {
		outputs = appendUniqueGraphOutputs(outputs, seenOutputs, keys[layerIndex], values[layerIndex])
	}
	if capture != nil {
		for _, layer := range capture.order {
			if node := captured[layer]; node != nil {
				outputs = appendUniqueGraphOutputs(outputs, seenOutputs, node)
			}
		}
	}
	if attnQueryNode != nil {
		outputs = appendUniqueGraphOutputs(outputs, seenOutputs, attnQueryNode)
	}
	runtime.feeds.AddDevice(deviceFeeds)
	results, err := runtime.execute(outputs...)
	if err != nil {
		return reference.Value{}, nil, err
	}
	for layerIndex := range keys {
		nextCache.Layers[layerIndex] = LayerCache{
			Key:   results[keys[layerIndex]],
			Value: results[values[layerIndex]],
		}
	}
	for layer, node := range captured {
		capture.set(int(layer), results[node])
	}
	if attnQueryNode != nil {
		capture.attnQuery = results[attnQueryNode].Clone()
		capture.attnKey = results[keys[capture.attnLayer]].Clone()
	}
	return results[current], nextCache, nil
}

func (r heldRunner) forwardDenseLayersNoCachePreloaded(
	ctx context.Context,
	activation reference.Value,
	positions []uint32,
) (reference.Value, error) {
	runtime := r.newInferenceGraphRuntime(ctx)
	builder := runtime.builder
	input := runtime.input("model.input", activation)
	current := input
	hostFeeds := runtime.host
	var deviceFeeds tensor.InputBindings[driver.DevicePtr]
	for layerIndex, info := range r.weights.Layers {
		program := r.layerProgram(layerIndex)
		plan := program.Layer()
		graphWeights, err := runtime.layer(info, fmt.Sprintf("blk.%d.", layerIndex))
		if err != nil {
			return reference.Value{}, err
		}
		if _, err := bindLayerSideInputs(
			builder, r.spec, positions, plan, hostFeeds, &graphWeights, layerSideInputs{},
		); err != nil {
			return reference.Value{}, err
		}
		result, err := program.Build(model.CachedBlockContext{
			Builder: builder, Input: current, Positions: positions, Layer: plan.Layer,
		}, graphWeights)
		if err != nil {
			return reference.Value{}, err
		}
		current = result.Output
	}
	var err error
	current, err = r.applyDeviceOutputNorm(builder, current, &deviceFeeds)
	if err != nil {
		return reference.Value{}, err
	}
	runtime.feeds.AddDevice(deviceFeeds)
	results, err := runtime.execute(current)
	if err != nil {
		return reference.Value{}, err
	}
	return results[current], nil
}

func (r heldRunner) runLayerCached(
	ctx context.Context,
	activation reference.Value,
	info model.LayerWeights,
	layerIndex int,
	positions []uint32,
	tokenRows []uint32,
	past *LayerCache,
	embeddingSkip reference.Value,
	perLayerInput *reference.Value,
	multiPositions *modelapi.MultiAxisPositions,
	visualMode bool,
	attentionBlockIDs []float32,
	applyOutputNorm bool,
) (reference.Value, LayerCache, error) {
	program := r.layerProgram(layerIndex)
	plan := program.Layer()
	runtime := r.newInferenceGraphRuntime(ctx)
	builder := runtime.builder
	input := runtime.input("input", activation)
	hostFeeds := runtime.host
	var deviceFeeds tensor.InputBindings[driver.DevicePtr]
	graphWeights, err := runtime.layer(info, fmt.Sprintf("blk.%d.", layerIndex))
	if err != nil {
		return reference.Value{}, LayerCache{}, err
	}
	if visualMode {
		if err := r.applyCogVLMVisualWeights(
			ctx, builder, info, &graphWeights, hostFeeds, &deviceFeeds,
		); err != nil {
			return reference.Value{}, LayerCache{}, err
		}
	}
	sideInputs := layerSideInputs{multiPositions: multiPositions}
	if plan.EmbeddingSkip {
		skip := builder.Input("embedding_skip", dtype.F32, embeddingSkip.Shape)
		hostFeeds[skip] = embeddingSkip
		sideInputs.embeddingSkip = skip
	}
	if perLayerInput != nil {
		perLayer := builder.Input("per_layer_input", dtype.F32, perLayerInput.Shape)
		hostFeeds[perLayer] = *perLayerInput
		sideInputs.perLayerInput = perLayer
	}
	if len(attentionBlockIDs) > 0 {
		shape := tensor.MustShape(uint64(len(attentionBlockIDs)))
		blockInput := builder.Input("attention_block_ids", dtype.F32, shape)
		hostFeeds[blockInput] = reference.Value{Shape: shape, Data: attentionBlockIDs}
		sideInputs.attentionBlock = blockInput
	}
	boundSideInputs, sideErr := bindLayerSideInputs(
		builder, r.spec, positions, plan, hostFeeds, &graphWeights, sideInputs,
	)
	if sideErr != nil {
		return reference.Value{}, LayerCache{}, sideErr
	}
	cacheInputs, cacheErr := r.hostLayerCacheInputs(builder, layerIndex, past, hostFeeds)
	if cacheErr != nil {
		return reference.Value{}, LayerCache{}, cacheErr
	}
	var ngramHistory *tensor.Tensor
	if n := r.spec.NGram; n != nil && n.Layer == uint32(layerIndex) {
		var history []float32
		if past != nil {
			history = past.States[model.CacheStateNGramHistory].Value.Data
			if len(history) == 0 {
				return reference.Value{}, LayerCache{}, fmt.Errorf("ngram history is missing at layer %d", layerIndex)
			}
		}
		graphWeights.PerLayerInput, ngramHistory, err = r.prepareNGramGraphInputs(ctx, builder, tokenRows, history, hostFeeds)
		if err != nil {
			return reference.Value{}, LayerCache{}, err
		}
	}
	var result model.DenseBlockResult
	var dispatchMultiPositions *[4][]uint32
	if multiPositions != nil {
		converted := [4][]uint32(*multiPositions)
		dispatchMultiPositions = &converted
	}
	result, err = program.Build(model.CachedBlockContext{
		Builder:          builder,
		Input:            input,
		Positions:        positions,
		MultiPositions:   dispatchMultiPositions,
		TokenRows:        tokenRows,
		PastKey:          cacheInputs.key,
		PastValue:        cacheInputs.value,
		PastStates:       cacheInputs.states,
		CurrentPositions: boundSideInputs.currentPositions,
		PerLayerInput:    graphWeights.PerLayerInput,
		NGramHistory:     ngramHistory,
		Layer:            uint32(layerIndex),
		Recurrent:        info.Recurrent,
	}, graphWeights)
	if err != nil {
		return reference.Value{}, LayerCache{}, err
	}
	outputTensor := r.control.Apply(builder, hostFeeds, "", layerIndex+1, result.Output)
	if applyOutputNorm && r.hasPreloadedWeights() && layerIndex == len(r.weights.Layers)-1 {
		outputTensor, err = r.applyDeviceOutputNorm(builder, outputTensor, &deviceFeeds)
		if err != nil {
			return reference.Value{}, LayerCache{}, err
		}
	}
	outputs := []*tensor.Tensor{outputTensor, result.Key, result.Value}
	if result.Auxiliary != nil {
		outputs = append(outputs, result.Auxiliary)
	}
	outputs = result.States.AppendValues(outputs)
	runtime.feeds.AddDevice(deviceFeeds)
	results, err := runtime.execute(outputs...)
	if err != nil {
		return reference.Value{}, LayerCache{}, err
	}
	layerCache := LayerCache{
		Key:   results[result.Key],
		Value: results[result.Value],
	}
	if result.Auxiliary != nil {
		auxiliary := results[result.Auxiliary]
		layerCache.Auxiliary = &auxiliary
	}
	if len(result.States) > 0 {
		layerCache.States = model.MapCacheStateValues(
			result.States, func(value *tensor.Tensor) reference.Value { return results[value] },
		)
	}
	return results[outputTensor], layerCache, nil
}

func (r heldRunner) runLFM2LayerNonCausal(
	ctx context.Context,
	activation reference.Value,
	info model.LayerWeights,
	layerIndex int,
	positions []uint32,
) (reference.Value, error) {
	runtime := r.newInferenceGraphRuntime(ctx)
	builder := runtime.builder
	input := runtime.input("input", activation)
	hostFeeds := runtime.host
	graphWeights, err := runtime.layer(info, fmt.Sprintf("blk.%d.", layerIndex))
	if err != nil {
		return reference.Value{}, err
	}
	var state, reserved *tensor.Tensor
	if info.Recurrent {
		stateShape := tensor.MustShape(
			uint64(r.spec.ShortConvCacheLength-1), uint64(r.spec.EmbeddingLength),
		)
		stateElements, err := stateShape.Elements()
		if err != nil {
			return reference.Value{}, err
		}
		stateValue := reference.Value{
			Shape: stateShape, Data: make([]float32, int(stateElements)),
		}
		reservedValue := reference.Value{
			Shape: tensor.MustShape(1), Data: []float32{0},
		}
		state = builder.Input(fmt.Sprintf("blk.%d.%s", layerIndex, model.CacheStateConvolution), dtype.F32, stateShape)
		reserved = builder.Input(
			fmt.Sprintf("blk.%d.reserved_state", layerIndex), dtype.F32, reservedValue.Shape,
		)
		hostFeeds[state], hostFeeds[reserved] = stateValue, reservedValue
	}
	program, err := r.program.Model.LayerProgram(uint32(layerIndex))
	if err != nil {
		return reference.Value{}, err
	}
	plan := program.Layer()
	result, err := program.Build(model.CachedBlockContext{
		Builder: builder, Input: input, Positions: positions,
		PastKey: state, PastValue: reserved,
		Layer: plan.Layer, Recurrent: info.Recurrent,
	}, graphWeights)
	if err != nil {
		return reference.Value{}, err
	}
	results, err := runtime.execute(result.Output)
	if err != nil {
		return reference.Value{}, err
	}
	return results[result.Output], nil
}

func (r heldRunner) runDenseLayerNoCache(
	ctx context.Context,
	activation reference.Value,
	info model.LayerWeights,
	layerIndex int,
	positions []uint32,
) (reference.Value, error) {
	program := r.layerProgram(layerIndex)
	plan := program.Layer()
	runtime := r.newInferenceGraphRuntime(ctx)
	builder := runtime.builder
	input := runtime.input("input", activation)
	hostFeeds := runtime.host
	graphWeights, err := runtime.layer(info, fmt.Sprintf("blk.%d.", layerIndex))
	if err != nil {
		return reference.Value{}, err
	}
	if _, err := bindLayerSideInputs(
		builder, r.spec, positions, plan, hostFeeds, &graphWeights, layerSideInputs{},
	); err != nil {
		return reference.Value{}, err
	}
	result, err := program.Build(model.CachedBlockContext{
		Builder: builder, Input: input, Positions: positions, Layer: plan.Layer,
	}, graphWeights)
	if err != nil {
		return reference.Value{}, err
	}
	results, err := runtime.execute(result.Output)
	if err != nil {
		return reference.Value{}, err
	}
	return results[result.Output], nil
}

func (r heldRunner) runOutputNorm(ctx context.Context, activation reference.Value) (reference.Value, error) {
	if r.program.Model.Terminal().Normalization == model.OutputNormAbsent {
		return activation, nil
	}
	runtime := r.newInferenceGraphRuntime(ctx)
	input := runtime.input("output_norm.input", activation)
	output, err := r.buildOutputNorm(runtime.builder, input, runtime.weight)
	if err != nil {
		return reference.Value{}, err
	}
	results, err := runtime.execute(output)
	if err != nil {
		return reference.Value{}, err
	}
	return results[output], nil
}

func (r heldRunner) runUnweightedRMSNorm(
	ctx context.Context,
	activation reference.Value,
) (reference.Value, error) {
	runtime := r.newInferenceGraphRuntime(ctx)
	input := runtime.input("rms_norm.input", activation)
	output := runtime.builder.RMSNorm(input, r.spec.RMSNormEpsilon)
	results, err := runtime.execute(output)
	if err != nil {
		return reference.Value{}, err
	}
	return results[output], nil
}

// Greedy: tokenizes prompt and appends up to maxNewTokens argmax tokens
