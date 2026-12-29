package model

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/hostmath"
	"overgo/internal/tensor"
)

// Apply: learned normalization stage.
func (p normalizationPlan) Apply(
	builder *tensor.Builder,
	input, weight, bias *tensor.Tensor,
) *tensor.Tensor {
	if p.Operation == NormalizationUnweightedLayer {
		return builder.LayerNorm(input, p.Epsilon)
	}
	if p.Operation == NormalizationUnweightedRMS {
		return builder.RMSNorm(input, p.Epsilon)
	}
	if p.Operation == normalizationWeightOnlyLayer {
		return builder.Multiply(builder.LayerNorm(input, p.Epsilon), weight)
	}
	if p.Operation == normalizationLayer {
		if bias == nil {
			return builder.Multiply(builder.LayerNorm(input, p.Epsilon), weight)
		}
		return builder.AffineLayerNorm(input, weight, bias, p.Epsilon)
	}
	normalized := p.Arithmetic.weightedRMS(builder, input, weight, p.Epsilon)
	if p.RMSBias && bias != nil {
		return builder.Add(normalized, bias)
	}
	return normalized
}

type DenseBlockResult struct {
	Output    *tensor.Tensor
	Key       *tensor.Tensor
	Value     *tensor.Tensor
	Auxiliary *tensor.Tensor
	States    CacheStates[*tensor.Tensor]
	// Streams: the residual streams a hyper-connection head mixed into Output, [embedding, streams, tokens]; nil elsewhere.
	Streams *tensor.Tensor
	// Optional exact-attention replay inputs.
	Query          *tensor.Tensor
	AttentionScale float32
	// Checkpoints are the layer's fixed cache states after each of CachedBlockContext.Checkpoints' token counts.
	Checkpoints []LayerCheckpoint
	// Window is the rows a verify window keeps for its commit (CachedBlockContext.Window); its fixed state stays where
	// it sits, so Key, Value and States are nil for it.
	Window LayerWindow
}

// LayerCheckpoint is a layer's fixed cache state at a checkpoint inside its block: the recurrent pair and the fixed
// states, nil where the layer keeps none.
type LayerCheckpoint struct {
	Key, Value *tensor.Tensor
	States     CacheStates[*tensor.Tensor]
}

type denseBlockContext struct {
	builder            *tensor.Builder
	input              *tensor.Tensor
	spec               Spec
	weights            LayerGraphWeights
	positions          []uint32
	multiPositions     *[tensor.MaxDimensions][]uint32
	pastKey, pastValue *tensor.Tensor
	plan               LayerPlan
	layer              uint32
	cacheWrite         tensor.CacheWriteMode
}

func newDenseBlockContext(options blockDispatchOptions) denseBlockContext {
	c := options.Context
	return denseBlockContext{
		builder: c.Builder, input: c.Input, spec: options.Spec, weights: options.Weights,
		positions: c.Positions, multiPositions: c.MultiPositions,
		pastKey: c.PastKey, pastValue: c.PastValue, layer: c.Layer, cacheWrite: c.CacheWrite,
		plan: *options.Plan,
	}
}

func preparePolicyAttentionInputs(
	options blockDispatchOptions,
) (*tensor.Tensor, *tensor.Tensor, error) {
	c := newDenseBlockContext(options)
	if c.builder == nil || c.input == nil {
		return nil, nil, errors.New("compiled attention-input stage is nil")
	}
	if err := c.builder.Err(); err != nil {
		return nil, nil, err
	}
	if c.plan.DeciSparse {
		return nil, nil, errors.New("compiled attention-input stage is incompatible")
	}
	if err := c.plan.ExpertComposition.Validate(c.spec); err != nil {
		return nil, nil, err
	}
	if c.plan.FeedForward == feedForwardXIELU &&
		(int(c.layer) >= len(c.spec.XIELUAlphaN) || int(c.layer) >= len(c.spec.XIELUAlphaP) ||
			int(c.layer) >= len(c.spec.XIELUBeta) || int(c.layer) >= len(c.spec.XIELUEpsilon)) {
		return nil, nil, errors.New("Apertus xIELU parameters are missing for layer")
	}
	usesExperts := c.weights.FeedForwardRouter != nil
	if err := c.plan.DenseWeights.Validate(c.spec, c.weights, usesExperts, c.plan.FeedForward); err != nil {
		return nil, nil, err
	}
	inputTokens, validInput := tensor.MatrixRows(c.input.Shape, uint64(c.spec.EmbeddingLength))
	if !validInput || uint64(len(c.positions)) != inputTokens {
		return nil, nil, fmt.Errorf(
			"dense block has %d positions for %d tokens", len(c.positions), inputTokens,
		)
	}
	if err := requireTensorPair(c.pastKey, c.pastValue, "dense block past key/value cache must both be present"); err != nil {
		return nil, nil, err
	}
	if !c.plan.AttentionGraph.Causal && !c.plan.AllowNonCausalCache && c.pastKey != nil {
		return nil, nil, errors.New("non-causal dense block does not support a KV cache")
	}
	normalized := c.input
	if c.plan.Normalization.PreAttention && !c.spec.SandwichNorm {
		normalized = c.plan.Normalization.Apply(
			c.builder, c.input, c.weights.AttentionNorm, c.weights.AttentionNormBias,
		)
	}
	feedForwardNormalized := normalized
	if c.plan.DenseWeights.useSecondaryAttentionNorm && c.weights.AttentionNorm2 != nil {
		if c.weights.AttentionNorm2Bias == nil {
			normalized = c.builder.Multiply(
				c.builder.LayerNorm(c.input, c.spec.LayerNormEpsilon), c.weights.AttentionNorm2,
			)
		} else {
			normalized = c.plan.Normalization.Apply(
				c.builder, c.input, c.weights.AttentionNorm2, c.weights.AttentionNorm2Bias,
			)
		}
	}
	return normalized, feedForwardNormalized, c.builder.Err()
}

func buildPolicyAttentionMix(
	options blockDispatchOptions,
	normalized, gateInput, pastKey, pastValue *tensor.Tensor,
) (DenseBlockResult, error) {
	c := newDenseBlockContext(options)
	c.pastKey, c.pastValue = pastKey, pastValue
	tokens := uint64(len(c.positions))
	runtime := denseBlockRuntime{
		builder: c.builder, spec: c.spec, weights: c.weights, plan: c.plan,
		layer: c.layer, tokens: tokens,
	}
	attentionGate := c.plan.AttentionOutput.PrepareGate(c.builder, gateInput, c.weights)
	query, key, value := runtime.projectAttention(normalized)
	query, key, err := c.plan.QKPreprocess.Apply(c.builder, query, key, c.spec, c.weights, c.plan.Normalization, qkProjection)
	if err != nil {
		return DenseBlockResult{}, err
	}
	headCount := c.spec.LayerHeadCount(c.layer)
	kvHeadCount := c.spec.LayerKVHeadCount(c.layer)
	query = c.builder.Reshape(query, uint64(c.spec.KeyLength), uint64(headCount), tokens)
	key = c.builder.Reshape(key, uint64(c.spec.KeyLength), uint64(kvHeadCount), tokens)
	value = c.builder.Reshape(value, uint64(c.spec.ValueLength), uint64(kvHeadCount), tokens)
	query, key, err = c.plan.QKPreprocess.Apply(c.builder, query, key, c.spec, c.weights, c.plan.Normalization, qkHeads)
	if err != nil {
		return DenseBlockResult{}, err
	}
	query, key = c.plan.Rotary.Apply(
		c.builder, query, key, c.positions, c.multiPositions, c.weights.RopeFactors,
	)
	query, key, err = c.plan.QKPreprocess.Apply(c.builder, query, key, c.spec, c.weights, c.plan.Normalization, qkPostRotary)
	if err != nil {
		return DenseBlockResult{}, err
	}
	cacheKey, cacheValue := key, value
	var queryStart uint32
	if c.pastKey != nil {
		pastTokens, keyAxis, validKey := tensor.TrailingExtent32(
			c.pastKey.Shape, uint64(c.spec.KeyLength), uint64(kvHeadCount),
		)
		valueTokens, valueAxis, validValue := tensor.TrailingExtent32(
			c.pastValue.Shape, uint64(c.spec.ValueLength), uint64(kvHeadCount),
		)
		if !validKey || !validValue || pastTokens != valueTokens {
			return DenseBlockResult{}, errors.New("dense block KV cache shape is invalid")
		}
		queryStart = c.builder.CacheTokenOffset(pastTokens)
		cacheKey = c.builder.WriteCache(c.pastKey, key, keyAxis, c.cacheWrite)
		cacheValue = c.builder.WriteCache(c.pastValue, value, valueAxis, c.cacheWrite)
	}
	attentionScale := c.spec.resolvedAttentionScale(uint64(c.spec.KeyLength))
	query, attentionScale = c.plan.QueryScale.Apply(c.builder, query, c.spec, c.weights, attentionScale)
	var attention *tensor.Tensor
	if cells := options.Context.Cells; cells != nil {
		if pastKey != nil || pastValue != nil || options.Context.Sequences > 1 {
			return DenseBlockResult{}, errors.New("dense attention over cells holds no other cache and reads one sequence")
		}
		attention = cellAttentionStep(c.builder, c.spec, c.plan, cells, query, key, value)
		cacheKey, cacheValue = nil, nil
	} else if options.Context.CausalBF16 {
		b := c.builder
		attention = b.AttentionWithOptions(b.BF16Round(query), b.BF16Round(cacheKey), b.BF16Round(cacheValue),
			tensor.AttentionOptions{Scale: attentionScale, Causal: true, QueryStart: queryStart, ScoresInRegisters: true})
	} else {
		attention = c.plan.AttentionGraph.Build(
			c.builder, query, cacheKey, cacheValue, c.weights.AttentionSinks, nil,
			attentionScale, queryStart,
		)
	}
	attention = c.plan.AttentionOutput.ApplyGate(
		c.builder, attention, attentionGate, c.weights, headCount, tokens, attentionGateHeads,
	)
	attention = c.builder.Reshape(attention, uint64(headCount)*uint64(c.spec.ValueLength), tokens)
	attention = c.plan.AttentionOutput.ApplyGate(
		c.builder, attention, attentionGate, c.weights, headCount, tokens, attentionGateFlat,
	)
	attention, err = c.plan.AttentionOutput.ApplyProjection(c.builder, attention, c.spec, c.weights)
	if err != nil {
		return DenseBlockResult{}, err
	}
	return DenseBlockResult{
		Output: attention, Key: cacheKey, Value: cacheValue,
		Query: query, AttentionScale: attentionScale,
	}, c.builder.Err()
}

func buildPolicyFeedForwardMix(
	options blockDispatchOptions,
	normalized, residual *tensor.Tensor,
) (*tensor.Tensor, error) {
	c := newDenseBlockContext(options)
	usesExperts := c.weights.FeedForwardRouter != nil
	if c.spec.Arithmetic == ArithmeticPreScaleBF16 {
		return buildRoutedSwiGLUFeedForwardMix(c.builder, normalized, c.spec, c.weights, c.plan.Experts, c.plan.ExpertComposition)
	}
	if usesExperts && c.plan.ExpertComposition.kind == expertDenseRoutedSeparateNorm {
		feedForward, err := c.plan.ExpertComposition.Build(
			c.builder, c.input, residual, normalized, c.spec, c.weights, c.plan,
		)
		if err != nil {
			return nil, err
		}
		return feedForward, c.builder.Err()
	}
	var feedForward *tensor.Tensor
	var err error
	if usesExperts {
		feedForward, err = c.plan.ExpertComposition.Build(
			c.builder, c.input, residual, normalized, c.spec, c.weights, c.plan,
		)
	} else {
		runtime := denseBlockRuntime{
			builder: c.builder, spec: c.spec, weights: c.weights, plan: c.plan,
			layer: c.layer, tokens: c.input.Shape.RowCount(),
		}
		feedForward, err = runtime.buildFeedForward(normalized)
	}
	if err != nil {
		return nil, err
	}
	return feedForward, c.builder.Err()
}

type denseBlockRuntime struct {
	builder *tensor.Builder
	spec    Spec
	weights LayerGraphWeights
	plan    LayerPlan
	layer   uint32
	tokens  uint64
}

func (r denseBlockRuntime) projectAttention(normalized *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor) {
	if r.weights.AttentionQKV != nil {
		shapes := r.spec.TensorShapes(r.layer)
		queryLength := shapes.QueryProjectionWidth()
		keyLength := shapes.KeyProjectionWidth()
		valueLength := shapes.ValueProjectionWidth()
		mixed := r.builder.MulMat(r.weights.AttentionQKV, normalized)
		if r.weights.AttentionQKVBias != nil {
			mixed = r.builder.Add(mixed, r.weights.AttentionQKVBias)
		}
		mixed = optionalSymmetricClamp(r.builder, mixed, r.spec.AttentionClamp)
		stride := queryLength + keyLength + valueLength
		return r.builder.Reshape(
				r.builder.GroupSlice(mixed, tensor.FirstOffset, queryLength, tensor.SingletonExtent, stride), queryLength, r.tokens,
			), r.builder.Reshape(
				r.builder.GroupSlice(mixed, queryLength, keyLength, tensor.SingletonExtent, stride), keyLength, r.tokens,
			), r.builder.Reshape(
				r.builder.GroupSlice(mixed, queryLength+keyLength, valueLength, tensor.SingletonExtent, stride), valueLength, r.tokens,
			)
	}
	query := r.spec.Arithmetic.project(r.builder, r.weights.AttentionQ, normalized)
	key := r.spec.Arithmetic.project(r.builder, r.weights.AttentionK, normalized)
	value := r.spec.Arithmetic.project(r.builder, r.weights.AttentionV, normalized)
	for _, item := range []struct {
		tensor **tensor.Tensor
		scale  *tensor.Tensor
		bias   *tensor.Tensor
	}{
		{&query, r.weights.AttentionQScale, r.weights.AttentionQBias},
		{&key, r.weights.AttentionKScale, r.weights.AttentionKBias},
		{&value, r.weights.AttentionVScale, r.weights.AttentionVBias},
	} {
		if item.scale != nil {
			*item.tensor = r.builder.Multiply(*item.tensor, item.scale)
		}
		if item.bias != nil {
			*item.tensor = r.builder.Add(*item.tensor, item.bias)
		}
		*item.tensor = optionalSymmetricClamp(r.builder, *item.tensor, r.spec.AttentionClamp)
	}
	return query, key, value
}

func optionalSymmetricClamp(builder *tensor.Builder, input *tensor.Tensor, limit float32) *tensor.Tensor {
	if !positiveFinite(limit) {
		return input
	}
	return builder.Clamp(input, -limit, limit)
}

func (r denseBlockRuntime) buildFeedForward(normalized *tensor.Tensor) (*tensor.Tensor, error) {
	up := r.builder.MulMat(r.weights.FeedForwardUp, normalized)
	if r.weights.FeedForwardUpScale != nil {
		up = r.builder.Multiply(up, r.weights.FeedForwardUpScale)
	}
	if r.weights.FeedForwardUpBias != nil {
		up = r.builder.Add(up, r.weights.FeedForwardUpBias)
	}
	var activation *tensor.Tensor
	switch r.plan.FeedForward {
	case feedForwardFusedGateUp:
		width := uint64(r.spec.LayerFeedForwardLength(r.layer))
		stride := tensor.PairedExtent * width
		gate := r.builder.Reshape(r.builder.GroupSlice(
			up, tensor.FirstOffset, width, tensor.SingletonExtent, stride,
		), width, r.tokens)
		up = r.builder.Reshape(r.builder.GroupSlice(
			up, width, width, tensor.SingletonExtent, stride,
		), width, r.tokens)
		switch r.spec.HiddenActivation {
		case "reglu":
			activation = r.builder.ReGLU(gate, up)
		case "gelu", "geglu":
			activation = r.builder.GEGLU(gate, up)
		default:
			activation = r.builder.SwiGLU(gate, up)
		}
	case feedForwardXIELU:
		activation = r.builder.XIELU(
			up, r.spec.XIELUAlphaN[r.layer], r.spec.XIELUAlphaP[r.layer],
			r.spec.XIELUBeta[r.layer], r.spec.XIELUEpsilon[r.layer],
		)
	case feedForwardGELU, feedForwardSequentialGELU:
		activation = r.builder.GELU(up)
	case feedForwardSquaredReLU:
		activation = r.builder.ReLUSquared(up)
	case feedForwardSwiGLU, feedForwardGEGLU:
		gate := r.builder.MulMat(r.weights.FeedForwardGate, normalized)
		if r.weights.FeedForwardGateScale != nil {
			gate = r.builder.Multiply(gate, r.weights.FeedForwardGateScale)
		}
		if r.weights.FeedForwardGateBias != nil {
			gate = r.builder.Add(gate, r.weights.FeedForwardGateBias)
		}
		activation = r.builder.SwiGLU(gate, up)
		if r.plan.FeedForward == feedForwardGEGLU {
			activation = r.builder.GEGLU(gate, up)
		}
	default:
		return nil, fmt.Errorf("unsupported feed-forward policy %d", r.plan.FeedForward)
	}
	if r.weights.FeedForwardActivationScale != nil {
		if !r.plan.DenseWeights.allowActivationScale {
			return nil, errors.New("feed-forward activation scale is not enabled")
		}
		activation = r.builder.Divide(activation, r.weights.FeedForwardActivationScale)
	}
	if r.plan.DenseWeights.requireSubNorm {
		activation = r.builder.WeightedRMSNorm(
			activation, r.weights.FeedForwardSubNorm, r.spec.RMSNormEpsilon,
		)
	}
	feedForward := r.builder.MulMat(r.weights.FeedForwardDown, activation)
	if r.weights.FeedForwardDownScale != nil {
		feedForward = r.builder.Multiply(feedForward, r.weights.FeedForwardDownScale)
	}
	if r.weights.FeedForwardDownBias != nil {
		feedForward = r.builder.Add(feedForward, r.weights.FeedForwardDownBias)
	}
	return feedForward, r.builder.Err()
}

func buildSharedKVQKNormMixCached(
	builder *tensor.Builder,
	normalized *tensor.Tensor,
	spec Spec,
	weights LayerGraphWeights,
	positions []uint32,
	pastKey, pastValue *tensor.Tensor,
	layerPlan LayerPlan,
	cacheWrite tensor.CacheWriteMode,
	cells *CellBinding,
) (DenseBlockResult, error) {
	layerIndex := layerPlan.Layer
	tokenCount, validInput := tensor.MatrixRows32(normalized.Shape, uint64(spec.EmbeddingLength))
	if !validInput || uint64(len(positions)) != uint64(tokenCount) {
		return DenseBlockResult{}, errors.New("shared-KV attention input shape is invalid")
	}
	if err := requireTensorPair(pastKey, pastValue, "shared-KV attention cache pair is incomplete"); err != nil {
		return DenseBlockResult{}, err
	}
	if cells != nil && (!layerPlan.HasKV || pastKey != nil) {
		return DenseBlockResult{}, errors.New("shared-KV attention over cells holds no other cache")
	}
	required := graphWeights{
		weights.AttentionQ,
		weights.AttentionQNorm,
		weights.AttentionOutput,
	}
	if layerPlan.HasKV {
		required = append(required, weights.AttentionK)
		required = append(required, weights.AttentionKNorm)
	} else if pastKey == nil {
		return DenseBlockResult{}, errors.New("shared-KV attention has no source cache")
	}
	if err := required.validate("shared-KV attention"); err != nil {
		return DenseBlockResult{}, err
	}
	tokens := uint64(tokenCount)
	shapes := spec.TensorShapes(layerIndex)
	headCount, kvHeadCount := shapes.QueryHeads, shapes.KVHeads
	keyLength, valueLength := shapes.Key, shapes.Value
	query := builder.Reshape(
		builder.MulMat(weights.AttentionQ, normalized), keyLength, headCount, tokens,
	)
	query = builder.WeightedRMSNorm(query, weights.AttentionQNorm, spec.RMSNormEpsilon)
	query = layerPlan.Rotary.ApplyOne(builder, query, positions, nil, weights.RopeFactors)
	cacheKey, cacheValue := pastKey, pastValue
	queryStart := uint32(0)
	if layerPlan.HasKV {
		key := builder.Reshape(
			builder.MulMat(weights.AttentionK, normalized), keyLength, kvHeadCount, tokens,
		)
		value := key
		if weights.AttentionV != nil {
			value = builder.Reshape(
				builder.MulMat(weights.AttentionV, normalized), valueLength, kvHeadCount, tokens,
			)
		}
		key = builder.WeightedRMSNorm(key, weights.AttentionKNorm, spec.RMSNormEpsilon)
		value = builder.RMSNorm(value, spec.RMSNormEpsilon)
		key = layerPlan.Rotary.ApplyOne(builder, key, positions, nil, weights.RopeFactors)
		if cells != nil {
			// The step's keys and values join the layer's cells, which its queries read in place.
			attention := cellAttentionStep(builder, spec, layerPlan, cells, query, key, value)
			attention = builder.MulMat(weights.AttentionOutput, builder.Reshape(attention, headCount*valueLength, tokens))
			return DenseBlockResult{Output: attention}, builder.Err()
		}
		cacheKey, cacheValue = key, value
		if pastKey != nil {
			pastTokens, keyAxis, validKey := tensor.TrailingExtent32(pastKey.Shape, keyLength, kvHeadCount)
			valueTokens, valueAxis, validValue := tensor.TrailingExtent32(pastValue.Shape, valueLength, kvHeadCount)
			if !validKey || !validValue || pastTokens != valueTokens {
				return DenseBlockResult{}, errors.New("shared-KV attention cache shape is invalid")
			}
			queryStart = builder.CacheTokenOffset(pastTokens)
			cacheKey = builder.WriteCache(pastKey, key, keyAxis, cacheWrite)
			cacheValue = builder.WriteCache(pastValue, value, valueAxis, cacheWrite)
		}
	} else {
		pastTokens, _, validKey := tensor.TrailingExtent32(pastKey.Shape, keyLength, kvHeadCount)
		valueTokens, _, validValue := tensor.TrailingExtent32(pastValue.Shape, valueLength, kvHeadCount)
		if !validKey || !validValue || pastTokens != valueTokens || pastTokens < tokenCount {
			return DenseBlockResult{}, errors.New("shared-KV attention source shape is invalid")
		}
		// Under a bounded-append plan the source page is capacity wide and the
		// query sits where the source's own append began, never at the page end.
		queryStart = builder.CacheTokenOffset(pastTokens - tokenCount)
	}
	attention := layerPlan.AttentionGraph.Build(
		builder, query, cacheKey, cacheValue, nil, weights.AttentionBlockIDs,
		spec.AttentionScale, queryStart,
	)
	attention = builder.Reshape(attention, headCount*valueLength, tokens)
	attention = builder.MulMat(weights.AttentionOutput, attention)
	if err := builder.Err(); err != nil {
		return DenseBlockResult{}, err
	}
	return DenseBlockResult{Output: attention, Key: cacheKey, Value: cacheValue}, nil
}

func buildParallelGatedGELUFeedForwardMix(
	builder *tensor.Builder,
	input *tensor.Tensor,
	spec Spec,
	weights LayerGraphWeights,
	layerPlan LayerPlan,
) (*tensor.Tensor, error) {
	required := graphWeights{
		weights.FeedForwardNorm,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
		weights.FeedForwardPostNorm,
	}
	usesExperts := weights.FeedForwardRouter != nil
	if usesExperts {
		required = append(required, weights.FeedForwardRouter)
		required = append(required, weights.FeedForwardRouterScale)
		required = append(required, weights.FeedForwardDownExperts)
		required = append(required, weights.FeedForwardPreNorm2)
		required = append(required, weights.FeedForwardPostNorm1)
		required = append(required, weights.FeedForwardPostNorm2)
		if weights.FeedForwardGateUpExperts == nil {
			required = append(required, weights.FeedForwardGateExperts)
			required = append(required, weights.FeedForwardUpExperts)
		}
	}
	if err := required.validate("parallel gated feed-forward"); err != nil {
		return nil, err
	}
	var feedForward *tensor.Tensor
	if usesExperts {
		denseInput := builder.WeightedRMSNorm(input, weights.FeedForwardNorm, spec.RMSNormEpsilon)
		denseGate := builder.MulMat(weights.FeedForwardGate, denseInput)
		denseUp := builder.MulMat(weights.FeedForwardUp, denseInput)
		dense := builder.MulMat(weights.FeedForwardDown, builder.GEGLU(denseGate, denseUp))
		dense = builder.WeightedRMSNorm(dense, weights.FeedForwardPostNorm1, spec.RMSNormEpsilon)
		expertInput := builder.WeightedRMSNorm(input, weights.FeedForwardPreNorm2, spec.RMSNormEpsilon)
		routerInput := builder.Scale(builder.RMSNorm(input, spec.RMSNormEpsilon), hostmath.InvSqrt32(uint64(spec.EmbeddingLength)))
		routerInput = builder.Multiply(routerInput, weights.FeedForwardRouterScale)
		feedForward = layerPlan.Experts.BuildLayer(builder, expertInput, routerInput, weights)
		feedForward = builder.WeightedRMSNorm(feedForward, weights.FeedForwardPostNorm2, spec.RMSNormEpsilon)
		feedForward = builder.Add(dense, feedForward)
	} else {
		feedForwardInput := builder.WeightedRMSNorm(input, weights.FeedForwardNorm, spec.RMSNormEpsilon)
		gate := builder.MulMat(weights.FeedForwardGate, feedForwardInput)
		up := builder.MulMat(weights.FeedForwardUp, feedForwardInput)
		feedForward = builder.MulMat(weights.FeedForwardDown, builder.GEGLU(gate, up))
	}
	feedForward = builder.WeightedRMSNorm(feedForward, weights.FeedForwardPostNorm, spec.RMSNormEpsilon)
	return feedForward, builder.Err()
}

func buildOutputAdapter(
	builder *tensor.Builder,
	input *tensor.Tensor,
	spec Spec,
	weights LayerGraphWeights,
	layerPlan LayerPlan,
) (*tensor.Tensor, error) {
	output := input
	if layerPlan.PerLayerInput {
		required := graphWeights{
			weights.PerLayerInput,
			weights.PerLayerInputGate,
			weights.PerLayerProjection,
			weights.PerLayerPostNorm,
		}
		if err := required.validate("output adapter"); err != nil {
			return nil, err
		}
		perLayer := builder.GELU(builder.MulMat(weights.PerLayerInputGate, output))
		perLayer = builder.Multiply(perLayer, weights.PerLayerInput)
		perLayer = builder.MulMat(weights.PerLayerProjection, perLayer)
		perLayer = builder.WeightedRMSNorm(perLayer, weights.PerLayerPostNorm, spec.RMSNormEpsilon)
		output = builder.Add(output, perLayer)
	}
	if weights.LayerOutputScale != nil {
		output = builder.Multiply(output, weights.LayerOutputScale)
	}
	return output, builder.Err()
}

// activationProjectionResult: projected activation seam before host policy.
type activationProjectionResult struct {
	Residual *tensor.Tensor
	Gate     *tensor.Tensor
	Up       *tensor.Tensor
	Key      *tensor.Tensor
	Value    *tensor.Tensor
}

// BuildActivationProjection executes the program-owned projection prefix.
func (p CompiledLayerProgram) BuildActivationProjection(
	context CachedBlockContext,
	weights LayerGraphWeights,
) (activationProjectionResult, error) {
	if !p.plan.splitProjection() || p.plan.Layer != context.Layer ||
		p.plan.Recurrent != context.Recurrent {
		return activationProjectionResult{}, errors.New("compiled activation-projection program is incompatible")
	}
	builder, input, spec := context.Builder, context.Input, p.spec
	positions, pastKey, pastValue := context.Positions, context.PastKey, context.PastValue
	layerIndex := p.plan.Layer
	if builder == nil || input == nil {
		return activationProjectionResult{}, errors.New("activation-projection input is invalid")
	}
	tokens, validInput := tensor.MatrixRows(input.Shape, uint64(spec.EmbeddingLength))
	if !validInput || len(positions) == 0 || uint64(len(positions)) != tokens {
		return activationProjectionResult{}, errors.New("activation-projection input is invalid")
	}
	if err := requireTensorPair(pastKey, pastValue, "split-projection cache pair is incomplete"); err != nil {
		return activationProjectionResult{}, err
	}
	required := graphWeights{
		weights.AttentionNorm,
		weights.AttentionQ,
		weights.AttentionQNorm,
		weights.AttentionOutput,
		weights.AttentionPostNorm,
		weights.FeedForwardNorm,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.LaurelLeft,
		weights.LaurelRight,
		weights.LaurelPostNorm,
	}
	if p.plan.HasKV {
		required = append(required, weights.AttentionK)
		required = append(required, weights.AttentionV)
		required = append(required, weights.AttentionKNorm)
	} else if pastKey == nil {
		return activationProjectionResult{}, errors.New("split-projection shared-KV layer has no source cache")
	}
	if err := required.validate("split projection"); err != nil {
		return activationProjectionResult{}, err
	}
	shapes := spec.TensorShapes(layerIndex)
	headCount, kvHeadCount := shapes.QueryHeads, shapes.KVHeads
	keyLength, valueLength := shapes.Key, shapes.Value
	normalized := builder.WeightedRMSNorm(input, weights.AttentionNorm, spec.RMSNormEpsilon)
	laurel := builder.MulMat(weights.LaurelLeft, normalized)
	laurel = builder.MulMat(weights.LaurelRight, laurel)
	laurel = builder.WeightedRMSNorm(laurel, weights.LaurelPostNorm, spec.RMSNormEpsilon)
	laurel = builder.Add(laurel, normalized)
	query := builder.Reshape(builder.MulMat(weights.AttentionQ, normalized), keyLength, headCount, tokens)
	query = builder.WeightedRMSNorm(query, weights.AttentionQNorm, spec.RMSNormEpsilon)
	rope := spec.unitRoPE(positions, nil)
	rope.RotaryDimensions = spec.LayerRopeDimensionCount(layerIndex)
	if p.plan.Sliding {
		rope.FrequencyBase = spec.RopeFrequencySWA
	}
	query = builder.RoPEWithOptions(query, rope)
	cacheKey, cacheValue := pastKey, pastValue
	var queryStart uint32
	if p.plan.HasKV {
		key := builder.Reshape(builder.MulMat(weights.AttentionK, normalized), keyLength, kvHeadCount, tokens)
		value := builder.Reshape(builder.MulMat(weights.AttentionV, normalized), valueLength, kvHeadCount, tokens)
		key = builder.WeightedRMSNorm(key, weights.AttentionKNorm, spec.RMSNormEpsilon)
		value = builder.RMSNorm(value, spec.RMSNormEpsilon)
		key = builder.RoPEWithOptions(key, rope)
		cacheKey, cacheValue = key, value
		if pastKey != nil {
			pastTokens, cacheAxis, keyOK := tensor.TrailingExtent(pastKey.Shape, keyLength, kvHeadCount)
			valueTokens, _, valueOK := tensor.TrailingExtent(pastValue.Shape, valueLength, kvHeadCount)
			if !keyOK || !valueOK || pastTokens != valueTokens || pastTokens > math.MaxUint32 {
				return activationProjectionResult{}, errors.New("split-projection cache shape is invalid")
			}
			queryStart = uint32(pastTokens)
			cacheKey = builder.Concat(pastKey, key, cacheAxis)
			cacheValue = builder.Concat(pastValue, value, cacheAxis)
		}
	} else {
		pastTokens, _, keyOK := tensor.TrailingExtent(pastKey.Shape, keyLength, kvHeadCount)
		valueTokens, _, valueOK := tensor.TrailingExtent(pastValue.Shape, valueLength, kvHeadCount)
		if !keyOK || !valueOK || pastTokens != valueTokens || pastTokens < tokens || pastTokens > math.MaxUint32 {
			return activationProjectionResult{}, errors.New("split-projection shared-KV source shape is invalid")
		}
		queryStart = uint32(pastTokens - tokens)
	}
	query = builder.Scale(query, spec.resolvedAttentionScale(keyLength))
	options := causalAttention(tensor.UnitScale, queryStart)
	options.TensorCores = spec.Profile().Runtime.PromptTensorCores
	if p.plan.Sliding {
		options.Window = spec.SlidingWindow
	}
	attention := builder.AttentionWithOptions(query, cacheKey, cacheValue, options)
	attention = builder.MulMat(weights.AttentionOutput, builder.Reshape(attention, headCount*valueLength, tokens))
	attention = builder.WeightedRMSNorm(attention, weights.AttentionPostNorm, spec.RMSNormEpsilon)
	residual := builder.Scale(builder.Add(builder.Add(input, attention), laurel), spec.Profile().Runtime.ActivationResidualScale)
	feedForwardInput := builder.WeightedRMSNorm(residual, weights.FeedForwardNorm, spec.RMSNormEpsilon)
	result := activationProjectionResult{
		Residual: residual,
		Gate:     builder.MulMat(weights.FeedForwardGate, feedForwardInput),
		Up:       builder.MulMat(weights.FeedForwardUp, feedForwardInput),
		Key:      cacheKey,
		Value:    cacheValue,
	}
	if err := builder.Err(); err != nil {
		return activationProjectionResult{}, err
	}
	return result, nil
}

// BuildActivatedOutput executes the program-owned projection suffix.
func (p CompiledLayerProgram) BuildActivatedOutput(
	builder *tensor.Builder,
	residual, activated *tensor.Tensor,
	weights LayerGraphWeights,
) (*tensor.Tensor, error) {
	if !p.plan.splitProjection() || builder == nil || residual == nil || activated == nil ||
		weights.FeedForwardDown == nil || weights.FeedForwardPostNorm == nil {
		return nil, errors.New("compiled activated-output stage is incomplete")
	}
	output := builder.MulMat(weights.FeedForwardDown, activated)
	output = builder.WeightedRMSNorm(output, weights.FeedForwardPostNorm, p.spec.RMSNormEpsilon)
	output = builder.Add(residual, output)
	if err := builder.Err(); err != nil {
		return nil, err
	}
	return output, nil
}

// BuildPerLayerInputs executes compiled per-layer embedding projections.
func (p ModelPlan) BuildPerLayerInputs(
	builder *tensor.Builder,
	input, tokenEmbedding, modelProjection, projectionNorm *tensor.Tensor,
) ([]*tensor.Tensor, error) {
	spec := p.spec
	if builder == nil || input == nil || tokenEmbedding == nil || modelProjection == nil || projectionNorm == nil {
		return nil, errors.New("mapped per-layer input is incomplete")
	}
	tokens, inputOK := tensor.MatrixRows(input.Shape, uint64(spec.EmbeddingLength))
	if !p.profile.Has(architecturePerLayerEmbeddings) || !inputOK {
		return nil, errors.New("mapped per-layer input configuration is invalid")
	}
	width := uint64(spec.EmbeddingPerLayer)
	layers := uint64(spec.BlockCount)
	combinedWidth := width * layers
	if !tensor.IsMatrix(tokenEmbedding.Shape, combinedWidth, tokens) ||
		!tensor.IsMatrix(modelProjection.Shape, uint64(spec.EmbeddingLength), combinedWidth) ||
		!tensor.IsVector(projectionNorm.Shape, width) {
		return nil, errors.New("mapped per-layer input shape is invalid")
	}
	projected := builder.MulMat(modelProjection, input)
	projected = builder.Scale(projected, hostmath.InvSqrt32(uint64(spec.EmbeddingLength)))
	projected = builder.Reshape(projected, width, layers*tokens)
	projected = builder.WeightedRMSNorm(projected, projectionNorm, spec.RMSNormEpsilon)
	selected := builder.Scale(tokenEmbedding, hostmath.Sqrt32(width))
	selected = builder.Reshape(selected, width, layers*tokens)
	combined := builder.Scale(builder.Add(projected, selected), p.profile.Runtime.ActivationResidualScale)
	combined = builder.Reshape(combined, combinedWidth, tokens)
	result := make([]*tensor.Tensor, spec.BlockCount)
	for layer := range layers {
		result[layer] = builder.Reshape(
			builder.GroupSlice(combined, layer*width, width, tensor.SingletonExtent, combinedWidth),
			width, tokens,
		)
	}
	if err := builder.Err(); err != nil {
		return nil, err
	}
	return result, nil
}

func postActivationLimitedSwiGLU(builder *tensor.Builder, gate, up *tensor.Tensor, limit float32) *tensor.Tensor {
	if !positiveFinite(limit) {
		return builder.SwiGLU(gate, up)
	}
	up = builder.Clamp(up, -limit, limit)
	gate = builder.Clamp(builder.SiLU(gate), -math.MaxFloat32, limit)
	return builder.Multiply(gate, up)
}

func buildSharedSwiGLU(
	builder *tensor.Builder,
	input *tensor.Tensor,
	weights LayerGraphWeights,
) *tensor.Tensor {
	gate := builder.MulMat(weights.FeedForwardSharedGate, input)
	up := builder.MulMat(weights.FeedForwardSharedUp, input)
	return builder.MulMat(weights.FeedForwardSharedDown, builder.SwiGLU(gate, up))
}

func inputLimitedSwiGLU(builder *tensor.Builder, gate, up *tensor.Tensor, limit float32) *tensor.Tensor {
	if !positiveFinite(limit) {
		return builder.SwiGLU(gate, up)
	}
	gate = builder.Clamp(gate, -math.MaxFloat32, limit)
	up = builder.Clamp(up, -limit, limit)
	return builder.SwiGLU(gate, up)
}

func buildGatedProjectionMixCached(
	builder *tensor.Builder,
	normalized *tensor.Tensor,
	spec Spec,
	weights LayerGraphWeights,
	positions []uint32,
	multiPositions *[tensor.MaxDimensions][]uint32,
	sequences uint64,
	pastKey, pastValue *tensor.Tensor,
	cacheWrite tensor.CacheWriteMode,
	plan LayerPlan,
	indices *tensor.Tensor,
	cells *CellBinding,
) (DenseBlockResult, error) {
	if builder == nil || normalized == nil {
		return DenseBlockResult{}, errors.New("gated-delta attention mix input is nil")
	}
	if cells != nil && (pastKey != nil || indices != nil || sequences != tensor.SingletonExtent) {
		return DenseBlockResult{}, errors.New("gated attention over cells holds no other cache and reads one sequence")
	}
	rotary := plan.Rotary
	required := graphWeights{
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.AttentionQNorm,
		weights.AttentionKNorm,
	}
	if err := required.validate("gated-delta attention mix"); err != nil {
		return DenseBlockResult{}, err
	}
	if !tensor.IsBatchedMatrix(
		normalized.Shape, uint64(spec.EmbeddingLength), uint64(len(positions)), sequences,
	) {
		return DenseBlockResult{}, errors.New("gated-delta attention position count is invalid")
	}
	if err := requireTensorPair(pastKey, pastValue, "gated-delta attention cache must contain both key and value"); err != nil {
		return DenseBlockResult{}, err
	}
	if spec.Arithmetic.native() && (pastKey != nil || indices != nil) {
		return DenseBlockResult{}, errors.New("native conditioning requires uncached full attention")
	}

	tokens := uint64(len(positions))
	headWidth := uint64(spec.KeyLength)
	heads := uint64(spec.HeadCount)
	queryAndGate := spec.Arithmetic.project(builder, weights.AttentionQ, normalized)
	query := builder.GroupSlice(queryAndGate, tensor.FirstOffset, headWidth, heads, tensor.PairedExtent*headWidth)
	gate := builder.GroupSlice(queryAndGate, headWidth, headWidth, heads, tensor.PairedExtent*headWidth)
	if sequences > tensor.SingletonExtent {
		query = builder.Reshape(query, headWidth, heads, tokens, sequences)
		gate = builder.Reshape(gate, headWidth, heads, tokens, sequences)
	}
	keyProjection := spec.Arithmetic.project(builder, weights.AttentionK, normalized)
	valueProjection := spec.Arithmetic.project(builder, weights.AttentionV, normalized)
	var key, value *tensor.Tensor
	if sequences == tensor.SingletonExtent {
		key = builder.Reshape(keyProjection, headWidth, uint64(spec.HeadCountKV), tokens)
		value = builder.Reshape(valueProjection, uint64(spec.ValueLength), uint64(spec.HeadCountKV), tokens)
	} else {
		key = builder.Reshape(keyProjection, headWidth, uint64(spec.HeadCountKV), tokens, sequences)
		value = builder.Reshape(
			valueProjection, uint64(spec.ValueLength), uint64(spec.HeadCountKV), tokens, sequences,
		)
	}
	query = spec.Arithmetic.weightedRMS(builder, query, weights.AttentionQNorm, spec.RMSNormEpsilon)
	key = spec.Arithmetic.weightedRMS(builder, key, weights.AttentionKNorm, spec.RMSNormEpsilon)
	query, key = rotary.Apply(builder, query, key, positions, multiPositions, nil)
	gate = builder.Reshape(gate, uint64(spec.HeadCount)*headWidth, tokens*sequences)
	if cells != nil {
		// The step's keys and values join the layer's cells, which its queries read in place.
		attention := cellAttentionStep(builder, spec, plan, cells, query, key, value)
		attention = builder.Reshape(attention, uint64(spec.HeadCount)*uint64(spec.ValueLength), tokens)
		attention = builder.MulMat(weights.AttentionOutput, builder.Multiply(attention, builder.Sigmoid(gate)))
		return DenseBlockResult{Output: attention}, builder.Err()
	}

	cacheKey, cacheValue := key, value
	var queryStart uint32
	if pastKey != nil {
		pastTokens, keyAxis, validKey := tensor.BatchedTrailingExtent32(
			pastKey.Shape, sequences, uint64(spec.KeyLength), uint64(spec.HeadCountKV),
		)
		valueTokens, valueAxis, validValue := tensor.BatchedTrailingExtent32(
			pastValue.Shape, sequences, uint64(spec.ValueLength), uint64(spec.HeadCountKV),
		)
		if !validKey || !validValue || pastTokens != valueTokens {
			return DenseBlockResult{}, errors.New("gated-delta attention cache shape is invalid")
		}
		queryStart = builder.CacheTokenOffset(pastTokens)
		cacheKey = builder.WriteCache(pastKey, key, keyAxis, cacheWrite)
		cacheValue = builder.WriteCache(pastValue, value, valueAxis, cacheWrite)
	}
	attentionScale := spec.resolvedAttentionScale(uint64(spec.KeyLength))
	var attention *tensor.Tensor
	if indices != nil {
		attention = builder.SparseAttentionWithOffset(query, cacheKey, cacheValue, indices, attentionScale, true, queryStart)
	} else {
		// A native conditioning (MOSS's Qwen3.5 prompt encoder) never takes the tensor-core prompt attention a served profile
		// admits: a transformers-BF16 one takes the native attention arithmetic, a ComfyUI one the F32 attention.
		native := spec.Arithmetic == ArithmeticTransformersBF16
		attention = builder.AttentionWithOptions(query, cacheKey, cacheValue, tensor.AttentionOptions{Scale: attentionScale, Causal: true, QueryStart: queryStart,
			TensorCores: spec.Profile().Runtime.PromptTensorCores && !spec.Arithmetic.native(), NativeMath: native})
	}
	attention = spec.Arithmetic.round(builder, attention)

	attention = builder.Reshape(
		attention,
		uint64(spec.HeadCount)*uint64(spec.ValueLength),
		tokens*sequences,
	)
	gate = builder.Reshape(gate, uint64(spec.HeadCount)*headWidth, tokens*sequences)
	attention = spec.Arithmetic.round(builder, builder.Multiply(attention, spec.Arithmetic.round(builder, builder.Sigmoid(gate))))
	attention = spec.Arithmetic.project(builder, weights.AttentionOutput, attention)
	if err := builder.Err(); err != nil {
		return DenseBlockResult{}, err
	}
	return DenseBlockResult{Output: attention, Key: cacheKey, Value: cacheValue}, nil
}

func buildGatedDeltaMixCached(
	builder *tensor.Builder,
	normalized *tensor.Tensor,
	spec Spec,
	weights LayerGraphWeights,
	positions []uint32,
	sequences uint64,
	convState, ssmState *tensor.Tensor,
	deltaPolicy gatedDeltaPolicy,
	checkpointTokens []uint32,
	verifyWindow *WindowBinding,
) (DenseBlockResult, error) {
	if builder == nil || normalized == nil || convState == nil || ssmState == nil {
		return DenseBlockResult{}, errors.New("gated-delta recurrent mix input/state is nil")
	}
	if verifyWindow != nil {
		return buildGatedDeltaWindow(builder, normalized, spec, weights, uint64(len(positions)), convState, ssmState, deltaPolicy, verifyWindow)
	}
	required := graphWeights{
		weights.AttentionQKV,
		weights.SSMConv1D,
		weights.SSMTimeStep,
		weights.SSMA,
		weights.SSMNorm,
		weights.SSMOutput,
	}
	if deltaPolicy == gatedDeltaInterleavedProjections {
		required = append(required, weights.SSMBetaAlpha)
	} else {
		required = append(required, weights.SSMBeta)
	}
	if err := required.validate("gated-delta recurrent mix"); err != nil {
		return DenseBlockResult{}, err
	}
	if !tensor.IsBatchedMatrix(
		normalized.Shape, uint64(spec.EmbeddingLength), uint64(len(positions)), sequences,
	) {
		return DenseBlockResult{}, errors.New("gated-delta recurrent position count is invalid")
	}
	tokens := uint64(len(positions))
	stateWidth := uint64(spec.SSMStateSize)
	keyHeads := uint64(spec.SSMGroupCount)
	valueHeads := uint64(spec.SSMTimeStepRank)
	keyDimension := stateWidth * keyHeads
	valueDimension := uint64(spec.SSMInnerSize)
	convChannels := tensor.PairedExtent*keyDimension + valueDimension
	if deltaPolicy != gatedDeltaInterleavedProjections &&
		(weights.AttentionGate == nil && weights.AttentionQKV.Shape.Dims[1] != convChannels+valueDimension ||
			weights.SSMAlpha == nil && weights.SSMBeta.Shape.Dims[1] != tensor.PairedExtent*valueHeads) {
		return DenseBlockResult{}, errors.New("gated-delta projection pair is incomplete")
	}
	convStateWidth := uint64(spec.SSMConvKernel - tensor.SingletonExtent)
	validConvState := tensor.HasDimensions(convState.Shape, convStateWidth, convChannels)
	if sequences > tensor.SingletonExtent {
		validConvState = tensor.HasDimensions(convState.Shape, convStateWidth, convChannels, sequences)
	}
	if !validConvState ||
		!tensor.HasDimensions(ssmState.Shape, stateWidth, stateWidth, valueHeads, sequences) {
		return DenseBlockResult{}, errors.New("gated-delta recurrent cache shape is invalid")
	}

	qkvProjection := spec.Arithmetic.project(builder, weights.AttentionQKV, normalized)
	qkvMixed := qkvProjection
	var z *tensor.Tensor
	if deltaPolicy == gatedDeltaInterleavedProjections && weights.AttentionGate == nil {
		valueHeadsPerGroup := valueHeads / keyHeads
		valueWidthPerGroup := stateWidth * valueHeadsPerGroup
		groupStride := tensor.PairedExtent*stateWidth + tensor.PairedExtent*valueWidthPerGroup
		query := builder.GroupSlice(qkvProjection, tensor.FirstOffset, stateWidth, keyHeads, groupStride)
		key := builder.GroupSlice(qkvProjection, stateWidth, stateWidth, keyHeads, groupStride)
		value := builder.GroupSlice(
			qkvProjection, tensor.PairedExtent*stateWidth, valueWidthPerGroup, keyHeads, groupStride,
		)
		z = builder.GroupSlice(
			qkvProjection, tensor.PairedExtent*stateWidth+valueWidthPerGroup,
			valueWidthPerGroup, keyHeads, groupStride,
		)
		qkvMixed = builder.Concat(
			builder.Concat(
				builder.Reshape(query, keyDimension, tokens),
				builder.Reshape(key, keyDimension, tokens),
				tensor.FirstOffset,
			),
			builder.Reshape(value, valueDimension, tokens),
			tensor.FirstOffset,
		)
		z = builder.Reshape(z, stateWidth, valueHeads, tokens, sequences)
	} else if weights.AttentionGate == nil {
		qkvMixed, z = splitProjectionRows(builder, qkvProjection, convChannels, valueDimension, tokens*sequences)
	} else {
		z = spec.Arithmetic.project(builder, weights.AttentionGate, normalized)
	}
	// A decode step's or a verify span's separate-projection layer prepares its query, key, value, gate and beta in two
	// operations (GatedDeltaConv, GatedDeltaGates) whose bits are the composed operations': Flash-Next's decode ran the
	// composed preparation as 17 kernels a layer.
	fused := !spec.Arithmetic.native() && deltaPolicy != gatedDeltaInterleavedProjections && weights.SSMAlpha != nil && sequences == tensor.SingletonExtent &&
		tensor.GatedDeltaFused(stateWidth, uint64(spec.SSMConvKernel), tokens, weights.SSMConv1D.Type, weights.SSMAlpha.Type, weights.SSMBeta.Type)
	// Tokens no checkpoint divides (a prompt's) prepare their query, key and value in one operation too
	// (GatedDeltaPromptConv), with the composed operations' bits: a Flash-Next 16K read ran the composed preparation's
	// six kernels for about 450 ms.
	promptConv := !spec.Arithmetic.native() && !fused && sequences == tensor.SingletonExtent && !spanCheckpoints(checkpointTokens, tokens) &&
		tensor.GatedDeltaConvFits(stateWidth, uint64(spec.SSMConvKernel), weights.SSMConv1D.Type)
	var beta, alpha, gate *tensor.Tensor
	switch {
	case fused:
		gates := builder.GatedDeltaGates(normalized, weights.SSMAlpha, weights.SSMBeta, weights.SSMTimeStep, weights.SSMA)
		gate = builder.FlatSlice(gates, tensor.FirstOffset, tensor.SingletonExtent, valueHeads, tokens, sequences)
		beta = builder.FlatSlice(gates, valueHeads*tokens, tensor.SingletonExtent, valueHeads, tokens, sequences)
	case deltaPolicy == gatedDeltaInterleavedProjections:
		valueHeadsPerGroup := valueHeads / keyHeads
		betaAlpha := spec.Arithmetic.project(builder, weights.SSMBetaAlpha, normalized)
		beta = builder.GroupSlice(
			betaAlpha, tensor.FirstOffset, valueHeadsPerGroup, keyHeads, tensor.PairedExtent*valueHeadsPerGroup,
		)
		alpha = builder.GroupSlice(
			betaAlpha, valueHeadsPerGroup, valueHeadsPerGroup,
			keyHeads, tensor.PairedExtent*valueHeadsPerGroup,
		)
		beta = builder.Reshape(builder.Sigmoid(beta), tensor.SingletonExtent, valueHeads, tokens, sequences)
		alpha = builder.Reshape(alpha, valueHeads, tokens, sequences)
	default:
		beta = spec.Arithmetic.project(builder, weights.SSMBeta, normalized)
		if weights.SSMAlpha == nil {
			beta, alpha = splitProjectionRows(builder, beta, valueHeads, valueHeads, tokens*sequences)
		} else {
			alpha = spec.Arithmetic.project(builder, weights.SSMAlpha, normalized)
		}
		beta = builder.Reshape(spec.Arithmetic.round(builder, builder.Sigmoid(beta)), tensor.SingletonExtent, valueHeads, tokens, sequences)
		if sequences > tensor.SingletonExtent {
			alpha = builder.Reshape(alpha, valueHeads, tokens, sequences)
		}
	}
	if !fused {
		decay, step := weights.SSMA, builder.Add(alpha, weights.SSMTimeStep)
		if spec.Arithmetic.native() {
			decay = builder.Scale(builder.ExpNative(decay), -1)
			step = builder.SoftplusNative(step)
		} else {
			step = builder.Softplus(step)
		}
		gate = builder.Multiply(step, decay)
		gate = builder.Reshape(gate, tensor.SingletonExtent, valueHeads, tokens, sequences)
	}

	var query, key, value, nextConvState *tensor.Tensor
	// window is the convolution's window after the first at tokens, the state a checkpoint keeps.
	var window func(at uint64) *tensor.Tensor
	if fused || promptConv {
		layout := tensor.GatedDeltaConvLayout{
			StateWidth: stateWidth, KeyHeads: keyHeads, ValueHeads: valueHeads, Kernel: uint64(spec.SSMConvKernel), Tokens: tokens,
			LastWindow: promptConv,
		}
		conv := builder.GatedDeltaConv
		if promptConv {
			conv = builder.GatedDeltaPromptConv
		}
		prepared := conv(
			convState, qkvMixed, weights.SSMConv1D, uint32(stateWidth), uint32(keyHeads), uint32(valueHeads), spec.RMSNormEpsilon,
		)
		query = builder.FlatSlice(prepared, tensor.FirstOffset, stateWidth, keyHeads, tokens, sequences)
		key = builder.FlatSlice(prepared, layout.Key(), stateWidth, keyHeads, tokens, sequences)
		value = builder.FlatSlice(prepared, layout.Value(), stateWidth, valueHeads, tokens, sequences)
		window = func(at uint64) *tensor.Tensor {
			return builder.FlatSlice(prepared, layout.Window(at-tensor.SingletonExtent), convStateWidth, convChannels)
		}
		nextConvState = window(tokens)
	} else {
		var qkvTime *tensor.Tensor
		if sequences > tensor.SingletonExtent && tokens == tensor.SingletonExtent {
			qkvTime = builder.Reshape(qkvMixed, tokens, convChannels, sequences)
		} else {
			qkvTime = builder.Transpose2D(qkvMixed)
			if sequences > tensor.SingletonExtent {
				qkvTime = builder.Reshape(qkvTime, tokens, convChannels, sequences)
			}
		}
		convInput := builder.Concat(convState, qkvTime, tensor.FirstOffset)
		nextConvState = builder.GroupSlice(
			convInput,
			tokens,
			uint64(spec.SSMConvKernel-tensor.SingletonExtent),
			tensor.SingletonExtent,
			uint64(spec.SSMConvKernel-tensor.SingletonExtent),
		)
		if sequences == tensor.SingletonExtent {
			nextConvState = builder.Reshape(
				nextConvState, uint64(spec.SSMConvKernel-tensor.SingletonExtent), convChannels,
			)
		} else {
			nextConvState = builder.Reshape(
				nextConvState, uint64(spec.SSMConvKernel-tensor.SingletonExtent), convChannels, sequences,
			)
		}
		window = func(at uint64) *tensor.Tensor {
			return builder.Reshape(
				builder.GroupSlice(convInput, at, convStateWidth, tensor.SingletonExtent, convStateWidth),
				convStateWidth, convChannels,
			)
		}
		convolved := spec.Arithmetic.round(builder, spec.Arithmetic.silu(builder, spec.Arithmetic.round(builder, builder.SSMConv(convInput, weights.SSMConv1D))))
		query = builder.GroupSlice(convolved, tensor.FirstOffset, stateWidth, keyHeads, stateWidth)
		key = builder.GroupSlice(convolved, keyDimension, stateWidth, keyHeads, stateWidth)
		value = builder.GroupSlice(convolved, tensor.PairedExtent*keyDimension, stateWidth, valueHeads, stateWidth)
		if spec.Arithmetic == ArithmeticTransformersBF16 {
			query = builder.L2NormNativeBF16(query, spec.RMSNormEpsilon)
			key = builder.L2NormNativeBF16(key, spec.RMSNormEpsilon)
		} else {
			query = builder.L2Norm(query, spec.RMSNormEpsilon)
			key = builder.L2Norm(key, spec.RMSNormEpsilon)
		}
		query = builder.Reshape(query, stateWidth, keyHeads, tokens, sequences)
		key = builder.Reshape(key, stateWidth, keyHeads, tokens, sequences)
		value = builder.Reshape(value, stateWidth, valueHeads, tokens, sequences)
	}
	// scan advances the state over count tokens from first and returns their outputs and the state after them.
	scan := func(first, count uint64, state *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor) {
		slice := func(input *tensor.Tensor) *tensor.Tensor {
			if first == tensor.FirstOffset && count == tokens {
				return input
			}
			width, heads := input.Shape.Dims[0], input.Shape.Dims[1]
			return builder.FlatSlice(input, first*width*heads, width, heads, count, sequences)
		}
		var packed *tensor.Tensor
		if spec.Arithmetic.native() {
			packed = builder.GatedDeltaNetChunked(slice(query), slice(key), slice(value), slice(gate), slice(beta), state, true)
		} else if deltaPolicy == gatedDeltaInterleavedProjections {
			packed = builder.GatedDeltaNetRepeatInterleave(slice(query), slice(key), slice(value), slice(gate), slice(beta), state)
		} else {
			packed = builder.GatedDeltaNet(slice(query), slice(key), slice(value), slice(gate), slice(beta), state)
		}
		outputs := stateWidth * valueHeads * count * sequences
		return builder.FlatSlice(packed, tensor.FirstOffset, stateWidth, valueHeads, count, sequences),
			builder.FlatSlice(packed, outputs, stateWidth, stateWidth, valueHeads, sequences)
	}
	var checkpoints []LayerCheckpoint
	var attention, nextSSMState *tensor.Tensor
	if spanCheckpoints(checkpointTokens, tokens) && sequences == tensor.SingletonExtent {
		// A verify span keeps the state after its pending tokens and after each prefix of its drafts: the same scan in
		// one launch a checkpoint and one more, each ending at its checkpoint.
		state, start := ssmState, uint64(tensor.FirstOffset)
		for _, at := range checkpointTokens {
			var part *tensor.Tensor
			var checkpoint LayerCheckpoint
			part, checkpoint.Value = scan(start, uint64(at)-start, state)
			checkpoint.Key = window(uint64(at))
			attention = concatTokens(builder, attention, part)
			checkpoints = append(checkpoints, checkpoint)
			state, start = checkpoint.Value, uint64(at)
		}
		var tail *tensor.Tensor
		tail, nextSSMState = scan(start, tokens-start, state)
		attention = concatTokens(builder, attention, tail)
	} else {
		attention, nextSSMState = scan(tensor.FirstOffset, tokens, ssmState)
	}
	z = builder.Reshape(z, stateWidth, valueHeads, tokens, sequences)
	if deltaPolicy == gatedDeltaSeparateSigmoid {
		z = builder.Sigmoid(z)
	} else {
		z = spec.Arithmetic.silu(builder, z)
	}
	switch spec.Arithmetic {
	case ArithmeticTransformersBF16:
		attention = builder.BF16Round(attention)
		attention = builder.BF16Round(builder.Multiply(builder.BF16Round(builder.RMSNormNative(attention, spec.RMSNormEpsilon)), weights.SSMNorm))
	case ArithmeticComfyUIF32:
		attention = builder.Multiply(builder.RMSNormNative(attention, spec.RMSNormEpsilon), weights.SSMNorm)
	default:
		attention = builder.WeightedRMSNorm(attention, weights.SSMNorm, spec.RMSNormEpsilon)
	}
	attention = spec.Arithmetic.round(builder, builder.Multiply(attention, z))
	attention = builder.Reshape(attention, valueDimension, tokens*sequences)
	attention = spec.Arithmetic.project(builder, weights.SSMOutput, attention)
	if err := builder.Err(); err != nil {
		return DenseBlockResult{}, err
	}
	return DenseBlockResult{Output: attention, Key: nextConvState, Value: nextSSMState, Checkpoints: checkpoints}, nil
}

// splitProjectionRows splits a joined product at each token's row boundary.
// The original quantized weights stay in one matrix on the device.
func splitProjectionRows(b *tensor.Builder, product *tensor.Tensor, first, second, tokens uint64) (*tensor.Tensor, *tensor.Tensor) {
	part := func(offset, width uint64) *tensor.Tensor {
		return b.Reshape(b.GroupSlice(product, offset, width, tensor.SingletonExtent, first+second), width, tokens)
	}
	return part(tensor.FirstOffset, first), part(first, second)
}

// gatedDeltaTokenAxis is the token axis of a gated-delta scan's per-token outputs (width, heads, tokens, sequences).
const gatedDeltaTokenAxis uint32 = 2

// spanCheckpoints reports checkpoint token counts a block of tokens can keep: some, ascending, each inside the block.
func spanCheckpoints(checkpoints []uint32, tokens uint64) bool {
	for index, at := range checkpoints {
		if at == tensor.FirstOffset || uint64(at) >= tokens || index > 0 && at <= checkpoints[index-1] {
			return false
		}
	}
	return len(checkpoints) > 0
}

// concatTokens appends a scan's per-token outputs to those before it, nil before the first.
func concatTokens(builder *tensor.Builder, before, part *tensor.Tensor) *tensor.Tensor {
	if before == nil {
		return part
	}
	return builder.Concat(before, part, gatedDeltaTokenAxis)
}

func buildRoutedSwiGLUFeedForwardMix(
	builder *tensor.Builder,
	normalized *tensor.Tensor,
	spec Spec,
	weights LayerGraphWeights,
	experts moEGraphPlan,
	composition expertCompositionPlan,
) (*tensor.Tensor, error) {
	required := graphWeights{}
	addGatedDeltaFeedForwardRequirements(&required, composition, weights)
	if err := required.validate("gated-delta feed-forward mix"); err != nil {
		return nil, err
	}
	var feedForward *tensor.Tensor
	if composition.kind == expertSharedGated {
		feedForward = experts.BuildLayer(builder, normalized, nil, weights)
		sharedRouter := builder.Reshape(
			weights.FeedForwardSharedRouter, normalized.Shape.ContiguousExtent(), tensor.SingletonExtent,
		)
		sharedGate := builder.Sigmoid(spec.Arithmetic.project(builder, sharedRouter, normalized))
		shared := spec.Arithmetic.project(builder,
			weights.FeedForwardSharedDown,
			builder.SwiGLU(
				spec.Arithmetic.project(builder, weights.FeedForwardSharedGate, normalized),
				spec.Arithmetic.project(builder, weights.FeedForwardSharedUp, normalized),
			),
		)
		feedForward = builder.Add(feedForward, builder.Multiply(shared, sharedGate))
	} else {
		gate := spec.Arithmetic.project(builder, weights.FeedForwardGate, normalized)
		up := spec.Arithmetic.project(builder, weights.FeedForwardUp, normalized)
		var mixed *tensor.Tensor
		switch spec.Arithmetic {
		case ArithmeticTransformersBF16, ArithmeticPreScaleBF16:
			mixed = builder.BF16Round(builder.Multiply(builder.BF16Round(builder.SiLUNative(gate)), up))
		case ArithmeticComfyUIF32:
			mixed = builder.Multiply(builder.SiLUNative(gate), up)
		default:
			mixed = builder.SwiGLU(gate, up)
		}
		feedForward = spec.Arithmetic.project(builder, weights.FeedForwardDown, mixed)
	}
	return feedForward, builder.Err()
}

func addGatedDeltaFeedForwardRequirements(
	required *graphWeights,
	composition expertCompositionPlan,
	weights LayerGraphWeights,
) {
	if composition.kind == expertSharedGated {
		*required = append(*required, weights.FeedForwardRouter)
		*required = append(*required, weights.FeedForwardDownExperts)
		if weights.FeedForwardGateUpExperts != nil {
			*required = append(*required, weights.FeedForwardGateUpExperts)
		} else {
			*required = append(*required, weights.FeedForwardGateExperts)
			*required = append(*required, weights.FeedForwardUpExperts)
		}
		*required = append(*required, weights.FeedForwardSharedRouter)
		*required = append(*required, weights.FeedForwardSharedGate)
		*required = append(*required, weights.FeedForwardSharedUp)
		*required = append(*required, weights.FeedForwardSharedDown)
		return
	}
	*required = append(*required, weights.FeedForwardGate)
	*required = append(*required, weights.FeedForwardUp)
	*required = append(*required, weights.FeedForwardDown)
}
