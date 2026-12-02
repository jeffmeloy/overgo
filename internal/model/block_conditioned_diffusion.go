// Conditioned diffusion: adaptive norm, axis rotary, cross attention, FFN.
package model

import (
	"errors"
	"fmt"
	"math"

	"overgo/internal/hostmath"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
)

const (
	conditionedSelfShift uint64 = iota
	conditionedSelfScale
	conditionedSelfGate
	conditionedFFNShift
	conditionedFFNScale
	conditionedFFNGate
)

// ConditionedDiffusionAttentionWeights: biased attention projections.
type ConditionedDiffusionAttentionWeights struct {
	Query, QueryBias   *tensor.Tensor
	Key, KeyBias       *tensor.Tensor
	Value, ValueBias   *tensor.Tensor
	Output, OutputBias *tensor.Tensor
	QueryNorm, KeyNorm *tensor.Tensor
}

func (w ConditionedDiffusionAttentionWeights) requireQueryOutput(required *graphWeights) {
	*required = append(*required, w.Query, w.QueryBias, w.Output, w.OutputBias, w.QueryNorm)
}

func (w ConditionedDiffusionAttentionWeights) require(required *graphWeights) {
	w.requireQueryOutput(required)
	*required = append(*required, w.Key, w.KeyBias, w.Value, w.ValueBias, w.KeyNorm)
}

// ConditionedDiffusionBlockWeights: one block. CrossNormWeight/Bias may both
// be nil, which selects the identity pre-cross-attention norm variant.
type ConditionedDiffusionBlockWeights struct {
	Modulation                   *tensor.Tensor // [6*dim] learned base modulation
	SelfAttention                ConditionedDiffusionAttentionWeights
	CrossAttention               ConditionedDiffusionAttentionWeights
	CrossNormWeight              *tensor.Tensor
	CrossNormBias                *tensor.Tensor
	FFNExpand, FFNExpandBias     *tensor.Tensor
	FFNContract, FFNContractBias *tensor.Tensor
}

// ConditionedDiffusionBlockOptions defines geometry and rotary partitions.
type ConditionedDiffusionBlockOptions struct {
	Dim, Heads, FFNDim uint64
	Epsilon            float32
	RotaryBase         float32
	AxisChannels       [3]uint64
	AxisPositions      [3][]uint32
	// RoundAttentionStorage inserts BF16 storage rounds.
	RoundAttentionStorage bool
	// EightBitAttention computes each block's self- and cross-attention in 8 bits (tensor.AttentionAttributes.EightBit),
	// from F32 heads, so no storage round precedes it.
	EightBitAttention bool
	// Attention is NAG on each block's cross-attention, which a block given a negative context runs
	// (BuildGuidedBlock); its zero value guides nothing.
	Attention sampling.NormalizedAttention
	// Batch packs Batch independent sequences along the token axis ([dim, tokens*Batch])
	// so self- and cross-attention run rank-4 [headWidth, heads, tokens, Batch] in one
	// launch while every projection and norm runs over all Batch*tokens columns together.
	// Zero defaults to 1.
	Batch uint64
}

// conditionedDiffusionProgram owns validated geometry.
type conditionedDiffusionProgram struct {
	options ConditionedDiffusionBlockOptions
}

// CompileConditionedDiffusionProgram validates immutable graph geometry.
func CompileConditionedDiffusionProgram(options ConditionedDiffusionBlockOptions) (conditionedDiffusionProgram, error) {
	headWidth, validHeads := tensor.EqualPartition(options.Dim, options.Heads)
	if !validHeads || options.FFNDim == tensor.FirstOffset || !positiveFinite(options.Epsilon) {
		return conditionedDiffusionProgram{}, fmt.Errorf(
			"conditioned diffusion geometry dim=%d heads=%d ffn=%d eps=%g is invalid",
			options.Dim, options.Heads, options.FFNDim, options.Epsilon,
		)
	}
	if !tensor.PartitionsCover(headWidth, options.AxisChannels[:]...) {
		return conditionedDiffusionProgram{}, fmt.Errorf(
			"conditioned diffusion axis channels %v do not cover head width %d",
			options.AxisChannels, headWidth,
		)
	}
	if err := options.Attention.Validate(); err != nil {
		return conditionedDiffusionProgram{}, fmt.Errorf("conditioned diffusion: %w", err)
	}
	return conditionedDiffusionProgram{options: options}, nil
}

func (p conditionedDiffusionProgram) BuildCrossContext(
	builder *tensor.Builder,
	context *tensor.Tensor,
	weights ConditionedDiffusionAttentionWeights,
) (*tensor.Tensor, *tensor.Tensor, error) {
	return buildConditionedDiffusionCrossContext(
		builder, context, weights, p.options.Heads, p.options.Epsilon,
	)
}

func (p conditionedDiffusionProgram) BuildBlock(
	builder *tensor.Builder,
	input, conditioning, crossKey, crossValue *tensor.Tensor,
	weights ConditionedDiffusionBlockWeights,
) (ConditionedDiffusionBlockResult, error) {
	return buildConditionedDiffusionBlock(
		builder, input, conditioning, crossKey, crossValue, nil, nil, nil, nil, nil, nil, p.options, weights,
	)
}

// BuildBlockWithExtraCross adds a second preprojected cross-attention branch
// (such as Wan 2.1 Fun's CLIP-vision image context) to the primary
// cross-attention output before the shared output projection.
func (p conditionedDiffusionProgram) BuildBlockWithExtraCross(
	builder *tensor.Builder,
	input, conditioning, crossKey, crossValue, extraKey, extraValue *tensor.Tensor,
	weights ConditionedDiffusionBlockWeights,
) (ConditionedDiffusionBlockResult, error) {
	return buildConditionedDiffusionBlock(
		builder, input, conditioning, crossKey, crossValue, extraKey, extraValue, nil, nil, nil, nil, p.options, weights,
	)
}

// BuildBlockWithSelfHistory attends over retained rotated keys and values
// before the current bidirectional chunk.
func (p conditionedDiffusionProgram) BuildBlockWithSelfHistory(
	builder *tensor.Builder,
	input, conditioning, crossKey, crossValue, historyKey, historyValue *tensor.Tensor,
	weights ConditionedDiffusionBlockWeights,
) (ConditionedDiffusionBlockResult, error) {
	return buildConditionedDiffusionBlock(
		builder, input, conditioning, crossKey, crossValue, nil, nil, nil, nil, historyKey, historyValue, p.options, weights,
	)
}

// BuildGuidedBlock is a block whose cross-attention the program's NAG guides away from a negative context, its keys
// and values preprojected as the prompt's are (BuildCrossContext); historyKey and historyValue are the retained
// self-attention history, both nil where there is none.
func (p conditionedDiffusionProgram) BuildGuidedBlock(
	builder *tensor.Builder,
	input, conditioning, crossKey, crossValue, negativeKey, negativeValue, historyKey, historyValue *tensor.Tensor,
	weights ConditionedDiffusionBlockWeights,
) (ConditionedDiffusionBlockResult, error) {
	if !p.options.Attention.On() || negativeKey == nil || negativeValue == nil {
		return ConditionedDiffusionBlockResult{}, errors.New("conditioned diffusion block: NAG needs the program's guidance and a negative context")
	}
	return buildConditionedDiffusionBlock(
		builder, input, conditioning, crossKey, crossValue, nil, nil, negativeKey, negativeValue, historyKey, historyValue, p.options, weights,
	)
}

func (p conditionedDiffusionProgram) BuildHead(
	builder *tensor.Builder,
	input, conditioning, modulation, weight, bias *tensor.Tensor,
) (*tensor.Tensor, error) {
	return buildConditionedDiffusionHead(
		builder, input, conditioning, modulation, weight, bias, p.options.Epsilon,
	)
}

// ThreeAxisRotaryChannels: canonical temporal/height/width split of an even
// head width: both spatial axes take 2*(width/6) channels and the temporal
// axis the remainder.
func ThreeAxisRotaryChannels(headWidth uint64) [3]uint64 {
	spatial := 2 * (headWidth / 6)
	return [3]uint64{headWidth - 2*spatial, spatial, spatial}
}

// ConditionedDiffusionBlockResult: block output plus every intra-block seam
// in golden-trace order for parity probes.
type ConditionedDiffusionBlockResult struct {
	Output *tensor.Tensor

	SelfQueryProjected, SelfKeyProjected, SelfValueProjected *tensor.Tensor
	SelfQueryNormed, SelfKeyNormed                           *tensor.Tensor
	SelfQueryRotated, SelfKeyRotated                         *tensor.Tensor
	SelfValue                                                *tensor.Tensor // [headWidth, heads, current tokens]
	SelfKeyCache, SelfValueCache                             *tensor.Tensor // retained history plus current tokens
	SelfAttention                                            *tensor.Tensor // pre-projection SDPA output
	SelfProjected                                            *tensor.Tensor // post output projection
	SelfResidual                                             *tensor.Tensor
	CrossAttention                                           *tensor.Tensor // pre-projection SDPA output, guided where NAG runs
	CrossProjected                                           *tensor.Tensor
	CrossResidual                                            *tensor.Tensor
	FeedForward                                              *tensor.Tensor
}

// buildAxisPartitionedRoPE: adjacent-pair rotary over contiguous per-axis
// channel spans with axis-local frequency exponents: pair j of an axis span
// of width w rotates by position*base^(-2j/w). Slice, rotate, reassemble —
// every stage is a cataloged op.
func buildAxisPartitionedRoPE(
	builder *tensor.Builder,
	input *tensor.Tensor,
	channels [3]uint64,
	positions [3][]uint32,
	frequencyBase float32,
) *tensor.Tensor {
	if builder == nil {
		return nil
	}
	if input == nil {
		return nil
	}
	headWidth, heads, tokens, validInput := tensor.Extents3(input.Shape)
	if !validInput || !tensor.PartitionsCover(headWidth, channels[:]...) {
		return nil
	}
	var joined *tensor.Tensor
	offset := uint64(tensor.FirstOffset)
	for axis := range channels {
		span := channels[axis]
		part := builder.Reshape(
			builder.GroupSlice(input, offset, span, tensor.SingletonExtent, span),
			span, heads, tokens,
		)
		rotated := builder.RoPEWithOptions(part, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: positions[axis], RotaryDimensions: uint32(span), FrequencyBase: frequencyBase, FrequencyScale: tensor.UnitFrequencyScale})
		if joined == nil {
			joined = rotated
		} else {
			joined = builder.Concat(joined, rotated, tensor.FirstOffset)
		}
		offset += span
	}
	return joined
}

func buildBiasedProjection(builder *tensor.Builder, weight, bias, input *tensor.Tensor) *tensor.Tensor {
	return builder.Add(builder.MulMat(weight, input), bias)
}

// buildConditionedDiffusionCrossContext: fixed-context cross-attention K/V,
// projected once per context: K = RMSNorm_w(W_k ctx + b_k), V = W_v ctx +
// b_v, both reshaped to [headWidth, heads, contextTokens].
func buildConditionedDiffusionCrossContext(
	builder *tensor.Builder,
	context *tensor.Tensor,
	weights ConditionedDiffusionAttentionWeights,
	heads uint64,
	epsilon float32,
) (key, value *tensor.Tensor, err error) {
	if builder == nil || context == nil {
		return nil, nil, errors.New("conditioned diffusion cross context input is nil or misshaped")
	}
	required := graphWeights{
		weights.Key,
		weights.KeyBias,
		weights.Value,
		weights.ValueBias,
		weights.KeyNorm,
	}
	if err := required.validate("conditioned diffusion cross context"); err != nil {
		return nil, nil, err
	}
	dim, tokens, validContext := tensor.MatrixExtents(context.Shape)
	headWidth, validHeads := tensor.EqualPartition(dim, heads)
	if !validContext || !validHeads {
		return nil, nil, fmt.Errorf("conditioned diffusion cross context: dim %d incompatible with heads %d", dim, heads)
	}
	k := builder.WeightedRMSNorm(buildBiasedProjection(builder, weights.Key, weights.KeyBias, context), weights.KeyNorm, epsilon)
	v := buildBiasedProjection(builder, weights.Value, weights.ValueBias, context)
	key = builder.Reshape(k, headWidth, heads, tokens)
	value = builder.Reshape(v, headWidth, heads, tokens)
	if err := builder.Err(); err != nil {
		return nil, nil, err
	}
	return key, value, nil
}

// buildConditionedDiffusionBlock: one adaptive-layernorm diffusion
// transformer block. conditioning is the per-execution [6*dim] timestep
// embedding added to the block's learned modulation; chunk order is
// (self shift, self scale, self gate, ffn shift, ffn scale, ffn gate).
// crossKey/crossValue: preprojected fixed context; negativeKey/negativeValue:
// a negative context's, which NAG guides the cross-attention away from, or nil.
func buildConditionedDiffusionBlock(
	builder *tensor.Builder,
	input, conditioning *tensor.Tensor,
	crossKey, crossValue *tensor.Tensor,
	extraKey, extraValue *tensor.Tensor,
	negativeKey, negativeValue *tensor.Tensor,
	historyKey, historyValue *tensor.Tensor,
	options ConditionedDiffusionBlockOptions,
	weights ConditionedDiffusionBlockWeights,
) (ConditionedDiffusionBlockResult, error) {
	var result ConditionedDiffusionBlockResult
	if builder == nil || input == nil || conditioning == nil || crossKey == nil || crossValue == nil {
		return result, errors.New("conditioned diffusion block input is nil")
	}
	if (extraKey == nil) != (extraValue == nil) || extraKey != nil && !extraKey.Shape.Equal(extraValue.Shape) {
		return result, errors.New("conditioned diffusion block extra cross context shape is incompatible")
	}
	if (negativeKey == nil) != (negativeValue == nil) || negativeKey != nil && !negativeKey.Shape.Equal(negativeValue.Shape) {
		return result, errors.New("conditioned diffusion block negative context shape is incompatible")
	}
	required := graphWeights{
		weights.Modulation,
		weights.FFNExpand,
		weights.FFNExpandBias,
		weights.FFNContract,
		weights.FFNContractBias,
	}
	weights.SelfAttention.require(&required)
	weights.CrossAttention.requireQueryOutput(&required)
	if err := required.validate("conditioned diffusion block"); err != nil {
		return result, err
	}
	if (weights.CrossNormWeight == nil) != (weights.CrossNormBias == nil) {
		return result, errors.New("conditioned diffusion block cross norm affine pair is incomplete")
	}
	dim, heads := options.Dim, options.Heads
	batch := max(options.Batch, 1)
	totalTokens, validInput := tensor.MatrixRows(input.Shape, dim)
	if !validInput || totalTokens%batch != 0 {
		return result, errors.New("conditioned diffusion block input shape is incompatible")
	}
	tokens := totalTokens / batch
	headWidth, validHeads := tensor.EqualPartition(dim, heads)
	if !validHeads || !tensor.PartitionsCover(headWidth, options.AxisChannels[:]...) {
		return result, fmt.Errorf("conditioned diffusion block axis channels %v do not cover head width %d", options.AxisChannels, headWidth)
	}
	var ropePositions [3][]uint32
	for axis := range options.AxisPositions {
		if uint64(len(options.AxisPositions[axis])) != tokens {
			return result, fmt.Errorf("conditioned diffusion block axis %d has %d positions, need %d", axis, len(options.AxisPositions[axis]), tokens)
		}
		if batch == 1 {
			ropePositions[axis] = options.AxisPositions[axis]
		} else {
			repeated := make([]uint32, totalTokens)
			for b := range batch {
				copy(repeated[b*tokens:(b+1)*tokens], options.AxisPositions[axis])
			}
			ropePositions[axis] = repeated
		}
	}
	if !conditioning.Shape.Equal(weights.Modulation.Shape) {
		return result, errors.New("conditioned diffusion block conditioning must be a [6*dim] vector")
	}

	modulation := builder.Add(weights.Modulation, conditioning)
	chunk := func(index uint64) *tensor.Tensor {
		return builder.FlatSlice(modulation, index*dim, dim)
	}
	attentionScale := hostmath.InvSqrt32(headWidth)

	selfIn := builder.AdaptiveShiftScale(
		builder.LayerNorm(input, options.Epsilon),
		chunk(conditionedSelfShift), chunk(conditionedSelfScale),
	)
	result.SelfQueryProjected = buildBiasedProjection(builder, weights.SelfAttention.Query, weights.SelfAttention.QueryBias, selfIn)
	result.SelfKeyProjected = buildBiasedProjection(builder, weights.SelfAttention.Key, weights.SelfAttention.KeyBias, selfIn)
	result.SelfValueProjected = buildBiasedProjection(builder, weights.SelfAttention.Value, weights.SelfAttention.ValueBias, selfIn)
	result.SelfQueryNormed = builder.WeightedRMSNorm(result.SelfQueryProjected, weights.SelfAttention.QueryNorm, options.Epsilon)
	result.SelfKeyNormed = builder.WeightedRMSNorm(result.SelfKeyProjected, weights.SelfAttention.KeyNorm, options.Epsilon)
	query := builder.Reshape(result.SelfQueryNormed, headWidth, heads, totalTokens)
	key := builder.Reshape(result.SelfKeyNormed, headWidth, heads, totalTokens)
	value := builder.Reshape(result.SelfValueProjected, headWidth, heads, totalTokens)
	result.SelfQueryRotated = buildAxisPartitionedRoPE(builder, query, options.AxisChannels, ropePositions, options.RotaryBase)
	result.SelfKeyRotated = buildAxisPartitionedRoPE(builder, key, options.AxisChannels, ropePositions, options.RotaryBase)
	result.SelfValue = value
	attentionQuery, attentionKey, attentionValue := result.SelfQueryRotated, result.SelfKeyRotated, value
	if historyKey != nil || historyValue != nil {
		if batch != 1 {
			return result, errors.New("conditioned diffusion batched block does not support self-attention history")
		}
		if historyKey == nil || historyValue == nil {
			return result, errors.New("conditioned diffusion self history shape is incompatible")
		}
		_, historyAxis, validHistory := tensor.TrailingExtent(historyKey.Shape, headWidth, heads)
		if !validHistory || !historyKey.Shape.Equal(historyValue.Shape) {
			return result, errors.New("conditioned diffusion self history shape is incompatible")
		}
		attentionKey = builder.Concat(historyKey, attentionKey, historyAxis)
		attentionValue = builder.Concat(historyValue, attentionValue, historyAxis)
	}
	result.SelfKeyCache, result.SelfValueCache = attentionKey, attentionValue
	roundStorage := func(x *tensor.Tensor) *tensor.Tensor {
		if options.RoundAttentionStorage && !options.EightBitAttention {
			return builder.BF16Round(x)
		}
		return x
	}
	if batch > 1 {
		attentionQuery = builder.Reshape(attentionQuery, headWidth, heads, tokens, batch)
		attentionKey = builder.Reshape(attentionKey, headWidth, heads, tokens, batch)
		attentionValue = builder.Reshape(attentionValue, headWidth, heads, tokens, batch)
	}
	attention := builder.AttentionWithOptions(
		roundStorage(attentionQuery), roundStorage(attentionKey),
		roundStorage(attentionValue), tensor.AttentionOptions{Scale: attentionScale, Causal: false, EightBit: options.EightBitAttention})

	result.SelfAttention = builder.Reshape(attention, dim, totalTokens)
	result.SelfProjected = buildBiasedProjection(builder, weights.SelfAttention.Output, weights.SelfAttention.OutputBias, result.SelfAttention)
	result.SelfResidual = builder.Add(input, builder.Multiply(result.SelfProjected, chunk(conditionedSelfGate)))

	crossIn := result.SelfResidual
	if weights.CrossNormWeight != nil {
		crossIn = builder.Add(
			builder.Multiply(builder.LayerNorm(result.SelfResidual, options.Epsilon), weights.CrossNormWeight),
			weights.CrossNormBias,
		)
	}
	crossQuery := builder.WeightedRMSNorm(
		buildBiasedProjection(builder, weights.CrossAttention.Query, weights.CrossAttention.QueryBias, crossIn),
		weights.CrossAttention.QueryNorm, options.Epsilon,
	)
	var crossHeads *tensor.Tensor
	if batch > 1 {
		crossHeads = roundStorage(builder.Reshape(crossQuery, headWidth, heads, tokens, batch))
	} else {
		crossHeads = roundStorage(builder.Reshape(crossQuery, headWidth, heads, tokens))
	}
	attend := func(key, value *tensor.Tensor, eightBit bool) *tensor.Tensor {
		return builder.Reshape(builder.AttentionWithOptions(crossHeads, roundStorage(key), roundStorage(value),
			tensor.AttentionOptions{Scale: attentionScale, Causal: false, EightBit: eightBit}), dim, totalTokens)
	}
	result.CrossAttention = attend(crossKey, crossValue, options.EightBitAttention)
	if negativeKey != nil {
		result.CrossAttention = BuildNormalizedAttention(builder, result.CrossAttention, attend(negativeKey, negativeValue, options.EightBitAttention), options.Attention)
	}
	if extraKey != nil {
		// Secondary (CLIP-vision) cross-attention stays full precision (ComfyUI: low_precision_attention=False).
		result.CrossAttention = builder.Add(result.CrossAttention, attend(extraKey, extraValue, false))
	}

	result.CrossProjected = buildBiasedProjection(
		builder, weights.CrossAttention.Output, weights.CrossAttention.OutputBias, result.CrossAttention,
	)
	result.CrossResidual = builder.Add(result.SelfResidual, result.CrossProjected)

	ffnIn := builder.AdaptiveShiftScale(
		builder.LayerNorm(result.CrossResidual, options.Epsilon),
		chunk(conditionedFFNShift), chunk(conditionedFFNScale),
	)
	hidden := builder.GELUTanhExact(buildBiasedProjection(builder, weights.FFNExpand, weights.FFNExpandBias, ffnIn))
	result.FeedForward = buildBiasedProjection(builder, weights.FFNContract, weights.FFNContractBias, hidden)
	result.Output = builder.Add(result.CrossResidual, builder.Multiply(result.FeedForward, chunk(conditionedFFNGate)))
	if err := builder.Err(); err != nil {
		return ConditionedDiffusionBlockResult{}, err
	}
	return result, nil
}

// BuildNormalizedAttention is NAG's Eqs. 7 to 10 (sampling.NormalizedAttention) on an attention's outputs for the
// prompt and the negative prompt, each [dim, tokens], a token's heads together as the norm takes them:
// Z~ = Z+ + phi (Z+ - Z-); each token's L1 ratio R = |Z~|_1 / |Z+|_1; Z^ = min(R, tau) / R Z~;
// Z = alpha Z^ + (1 - alpha) Z+. The absolute value is ReLU(x) + ReLU(-x). Eq. 9's factor min(R, tau) / R is taken as
// min(1, tau |Z+|_1 / |Z~|_1), tau |Z+|_1 over the larger of the two, each held at normFloor or more, so no division
// reads 0 / 0: where the extrapolation cancels, or both norms are 0, the factor is 1 and Z~ is 0 there, where R was 0
// and the factor NaN (SQA-402).
func BuildNormalizedAttention(builder *tensor.Builder, positive, negative *tensor.Tensor, guidance sampling.NormalizedAttention) *tensor.Tensor {
	scale, tau, alpha := float32(guidance.Scale), float32(guidance.Tau), float32(guidance.Alpha)
	extrapolated := builder.Add(builder.Scale(positive, 1+scale), builder.Scale(negative, -scale))
	norm := func(x *tensor.Tensor) *tensor.Tensor {
		return builder.SumRows(builder.Add(builder.ReLU(x), builder.ReLU(builder.Scale(x, -1))))
	}
	bound, reach := builder.Scale(norm(positive), tau), norm(extrapolated)
	// The larger of |Z~|_1 and tau |Z+|_1, as |Z~|_1 + ReLU(tau |Z+|_1 - |Z~|_1).
	larger := builder.Add(reach, builder.ReLU(builder.Add(bound, builder.Scale(reach, -1))))
	factor := builder.Divide(builder.Clamp(bound, normFloor, math.MaxFloat32), builder.Clamp(larger, normFloor, math.MaxFloat32))
	bounded := builder.Multiply(extrapolated, factor)
	return builder.Add(builder.Scale(bounded, alpha), builder.Scale(positive, 1-alpha))
}

// normFloor is the least an L1 norm NAG divides by is held to: far below any norm a token's attention output has, so
// it changes no factor but one whose norms are 0.
const normFloor = 1e-30

// buildConditionedDiffusionHead: final modulated projection. conditioning is
// the [dim] timestep embedding; modulation is the learned [2*dim]
// (shift, scale) pair; output projects each token to its patch values.
func buildConditionedDiffusionHead(
	builder *tensor.Builder,
	input, conditioning *tensor.Tensor,
	modulation, weight, bias *tensor.Tensor,
	epsilon float32,
) (*tensor.Tensor, error) {
	if builder == nil || input == nil || conditioning == nil {
		return nil, errors.New("conditioned diffusion head input is nil")
	}
	required := graphWeights{
		modulation,
		weight,
		bias,
	}
	if err := required.validate("conditioned diffusion head"); err != nil {
		return nil, err
	}
	dim, _, validInput := tensor.MatrixExtents(input.Shape)
	if !validInput || !positiveFinite(epsilon) {
		return nil, errors.New("conditioned diffusion head input shape or epsilon is invalid")
	}
	if !tensor.IsVector(conditioning.Shape, dim) || !tensor.IsVector(modulation.Shape, tensor.PairedExtent*dim) {
		return nil, errors.New("conditioned diffusion head conditioning shape is incompatible")
	}
	shift := builder.Add(builder.FlatSlice(modulation, tensor.FirstOffset, dim), conditioning)
	scale := builder.Add(builder.FlatSlice(modulation, dim, dim), conditioning)
	modulated := builder.AdaptiveShiftScale(builder.LayerNorm(input, epsilon), shift, scale)
	output := buildBiasedProjection(builder, weight, bias, modulated)
	if err := builder.Err(); err != nil {
		return nil, err
	}
	return output, nil
}
