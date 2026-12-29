package model

import "overgo/internal/tensor"

type rotaryGraphKind uint8

const (
	rotaryGraphNone rotaryGraphKind = iota
	rotaryGraphSingle
	rotaryGraphMulti
)

type multiAxisRotaryPolicy uint8

const (
	multiAxisRotaryNone multiAxisRotaryPolicy = iota
	multiAxisRotaryAlways
	multiAxisRotaryWithSections
	multiAxisRotaryInterleaved
)

type rotaryPolicyKind uint8

const (
	rotaryPolicyDefault rotaryPolicyKind = iota
	rotaryPolicyLaguna
	rotaryPolicyNeoXYaRNDense
	rotaryPolicyNormalYaRN
	rotaryPolicyNormal
	rotaryPolicySlidingLinearReset
)

// RotaryUsagePolicy: layer-level RoPE schedule.
type RotaryUsagePolicy uint8

const (
	rotaryUsageStandard RotaryUsagePolicy = iota
	rotaryUsageSlidingMetadata
	rotaryUsageDensePrefixOrSliding
	rotaryUsagePeriodicZeroBased
	rotaryUsageSlidingOnly
)

// rotaryPolicy: architecture-owned rotary selection.
type rotaryPolicy struct {
	Kind                      rotaryPolicyKind
	MultiAxis                 multiAxisRotaryPolicy
	Usage                     RotaryUsagePolicy
	SlidingFrequency          bool
	SlidingScaleReset         bool
	ForceScaleAndSlidingReset bool
	FactorPairs               bool
}

// attentionGraphPolicy: architecture-owned attention controls.
type attentionGraphPolicy struct {
	UseSinks      bool
	ChunkedWindow bool
	GatedDelta    gatedDeltaPolicy
}

type gatedDeltaPolicy uint8

const (
	gatedDeltaNone gatedDeltaPolicy = iota
	gatedDeltaSeparateProjections
	gatedDeltaInterleavedProjections
	gatedDeltaSeparateSigmoid
)

func compileRoPEOptions(
	spec Spec,
	positions []uint32,
	width uint32,
	layout tensor.RoPELayout,
	factors *tensor.Tensor,
	yarn bool,
) tensor.RoPEOptions {
	options := tensor.RoPEOptions{
		Layout: layout, Positions: positions, FrequencyFactors: factors,
		RotaryDimensions: width, FrequencyBase: spec.RopeFrequencyBase,
		FrequencyScale: spec.ropeFrequencyScale(),
	}
	if yarn {
		options.YaRN, options.OriginalContext = true, spec.OriginalContextLength
		options.ExtFactor, options.AttentionFactor = spec.YaRNExtFactor, spec.YaRNAttentionFactor
		options.BetaFast, options.BetaSlow = spec.YaRNBetaFast, spec.YaRNBetaSlow
	}
	return options
}

// The hybrid and post-normalized causal blocks always use unit frequency
// scale, even when another block of the same model uses scaled positions.
func (a AttentionSpec) unitRoPE(positions []uint32, factors *tensor.Tensor) tensor.RoPEOptions {
	return tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: positions,
		FrequencyFactors: factors, RotaryDimensions: a.RopeDimensionCount,
		FrequencyBase: a.RopeFrequencyBase, FrequencyScale: tensor.UnitFrequencyScale}
}

func causalAttention(scale float32, queryStart uint32) tensor.AttentionOptions {
	return tensor.AttentionOptions{Scale: scale, Causal: true, QueryStart: queryStart}
}

func applyRoPEPair(
	builder *tensor.Builder,
	query, key *tensor.Tensor,
	options tensor.RoPEOptions,
) (*tensor.Tensor, *tensor.Tensor) {
	return builder.RoPEWithOptions(query, options), builder.RoPEWithOptions(key, options)
}

// rotaryPlan: compiled per-layer rotary graph.
type rotaryPlan struct {
	nativeBF16          bool
	interleavedSections bool
	kind                rotaryGraphKind
	layout              tensor.RoPELayout
	sections            [tensor.MaxDimensions]int32
	rotaryDimensions    uint32
	frequencyBase       float32
	frequencyScale      float32
	yarn                bool
	originalContext     uint32
	extFactor           float32
	attentionFactor     float32
	betaFast            float32
	betaSlow            float32
	factorPairs         uint32
	outputScale         float32
}

// Apply: shared query/key rotary graph.
func (p rotaryPlan) Apply(
	builder *tensor.Builder,
	query, key *tensor.Tensor,
	positions []uint32,
	multiPositions *[tensor.MaxDimensions][]uint32,
	frequencyFactors *tensor.Tensor,
) (*tensor.Tensor, *tensor.Tensor) {
	frequencyFactors = p.resolveFactors(builder, frequencyFactors)
	query = p.applyOne(builder, query, positions, multiPositions, frequencyFactors)
	key = p.applyOne(builder, key, positions, multiPositions, frequencyFactors)
	return query, key
}

// ApplyOne: single-tensor rotary graph.
func (p rotaryPlan) ApplyOne(
	builder *tensor.Builder,
	input *tensor.Tensor,
	positions []uint32,
	multiPositions *[tensor.MaxDimensions][]uint32,
	frequencyFactors *tensor.Tensor,
) *tensor.Tensor {
	return p.applyOne(
		builder, input, positions, multiPositions,
		p.resolveFactors(builder, frequencyFactors),
	)
}

func (p rotaryPlan) resolveFactors(
	builder *tensor.Builder,
	frequencyFactors *tensor.Tensor,
) *tensor.Tensor {
	var factorCount uint64
	validFactors := false
	if frequencyFactors != nil {
		factorCount, validFactors = tensor.VectorWidth(frequencyFactors.Shape)
	}
	if p.factorPairs > tensor.FirstOffset && frequencyFactors != nil && validFactors && factorCount > uint64(p.factorPairs) {
		return builder.FlatSlice(frequencyFactors, tensor.FirstOffset, uint64(p.factorPairs))
	}
	return frequencyFactors
}

func (p rotaryPlan) applyOne(
	builder *tensor.Builder,
	input *tensor.Tensor,
	positions []uint32,
	multiPositions *[tensor.MaxDimensions][]uint32,
	frequencyFactors *tensor.Tensor,
) *tensor.Tensor {
	switch p.kind {
	case rotaryGraphNone:
		return input
	case rotaryGraphMulti:
		resolved := [tensor.MaxDimensions][]uint32{}
		if multiPositions == nil {
			for axis := range resolved {
				resolved[axis] = positions
			}
		} else {
			resolved = *multiPositions
		}
		input = builder.RoPEWithOptions(input, tensor.RoPEOptions{
			NativeBF16:     p.nativeBF16,
			Layout:         p.layout,
			MultiPositions: &resolved, Sections: p.sections, RotaryDimensions: p.rotaryDimensions,
			FrequencyBase: p.frequencyBase, FrequencyScale: p.frequencyScale,
			InterleavedSections: p.interleavedSections,
		})
	case rotaryGraphSingle:
		options := tensor.RoPEOptions{
			NativeBF16: p.nativeBF16,
			Layout:     p.layout, Positions: positions, FrequencyFactors: frequencyFactors,
			RotaryDimensions: p.rotaryDimensions, FrequencyBase: p.frequencyBase,
			FrequencyScale: p.frequencyScale, YaRN: p.yarn,
			OriginalContext: p.originalContext, ExtFactor: p.extFactor,
			AttentionFactor: p.attentionFactor, BetaFast: p.betaFast, BetaSlow: p.betaSlow,
		}
		input = builder.RoPEWithOptions(input, options)
	}
	if positiveFinite(p.outputScale) && p.outputScale != tensor.UnitScale {
		input = builder.Scale(input, p.outputScale)
	}
	return input
}

func (s Spec) rotaryPlan(profile ArchitectureProfile, layer uint32) rotaryPlan {
	if !s.UsesRoPE(layer) {
		return rotaryPlan{}
	}
	rotaryDimensions := s.KeyLength
	if s.RopeDimensionCount > tensor.FirstOffset {
		rotaryDimensions = s.LayerRopeDimensionCount(layer)
	}
	plan := rotaryPlan{
		nativeBF16: s.Arithmetic.bf16(),
		kind:       rotaryGraphSingle, layout: tensor.RoPELayoutNeoX,
		rotaryDimensions: rotaryDimensions, frequencyBase: s.RopeFrequencyBase,
		frequencyScale: tensor.UnitScale,
	}
	policy := profile.Rotary
	multiAxis := policy.MultiAxis == multiAxisRotaryAlways || policy.MultiAxis == multiAxisRotaryInterleaved ||
		policy.MultiAxis == multiAxisRotaryWithSections &&
			hasLeadingRopeSections(s.RopeSections)
	if multiAxis {
		plan.kind = rotaryGraphMulti
		plan.sections = s.RopeSections
		plan.interleavedSections = policy.MultiAxis == multiAxisRotaryInterleaved
		if s.RopeScalingType == ropeScalingLinear {
			plan.frequencyScale = tensor.UnitScale / s.RopeScalingFactor
		}
		return plan
	}
	setYaRN := func(layout tensor.RoPELayout) {
		plan.layout = layout
		plan.yarn = true
		plan.originalContext = s.OriginalContextLength
		plan.frequencyScale = tensor.UnitScale / s.RopeScalingFactor
		plan.extFactor = s.YaRNExtFactor
		plan.attentionFactor = s.YaRNAttentionFactor
		plan.betaFast = s.YaRNBetaFast
		plan.betaSlow = s.YaRNBetaSlow
	}
	applyStandardLayout := func() {
		plan.layout = tensor.RoPELayoutNormal
		if s.RopeScalingType == ropeScalingLinear {
			plan.frequencyScale = tensor.UnitScale / s.RopeScalingFactor
		}
		if policy.SlidingFrequency && s.IsSlidingLayer(layer) {
			plan.frequencyBase = s.RopeFrequencySWA
		}
	}
	applyDefault := func() {
		if s.RopeScalingType == ropeScalingLinear {
			plan.frequencyScale = tensor.UnitScale / s.RopeScalingFactor
		}
		if policy.SlidingScaleReset && s.IsSlidingLayer(layer) {
			plan.frequencyScale = tensor.UnitScale
		}
		if policy.SlidingFrequency && s.IsSlidingLayer(layer) {
			plan.frequencyBase = s.RopeFrequencySWA
		}
	}
	switch policy.Kind {
	case rotaryPolicyLaguna:
		if !s.IsSlidingLayer(layer) {
			setYaRN(tensor.RoPELayoutNeoX)
			break
		}
		plan.rotaryDimensions = s.RopeDimensionSWA
		plan.frequencyBase = s.RopeFrequencySWA
	case rotaryPolicyNeoXYaRNDense:
		if s.RopeScalingType == ropeScalingYaRN && !s.IsSlidingLayer(layer) {
			setYaRN(tensor.RoPELayoutNeoX)
		} else {
			applyDefault()
		}
	case rotaryPolicyNormalYaRN:
		if s.RopeScalingType == ropeScalingYaRN {
			setYaRN(tensor.RoPELayoutNormal)
		} else {
			applyStandardLayout()
		}
	case rotaryPolicyNormal:
		applyStandardLayout()
	case rotaryPolicySlidingLinearReset:
		if policy.ForceScaleAndSlidingReset || s.RopeScalingType == ropeScalingLinear {
			plan.frequencyScale = tensor.UnitScale / s.RopeScalingFactor
		}
		if s.IsSlidingLayer(layer) {
			plan.frequencyBase = s.RopeFrequencySWA
			if policy.ForceScaleAndSlidingReset {
				plan.frequencyScale = tensor.UnitScale
			}
		}
	default:
		applyDefault()
	}
	if policy.FactorPairs {
		plan.factorPairs = rotaryDimensions / tensor.PairedExtent
	}
	if profile.Has(architectureLongRoPE) && s.RopeScalingType != ropeScalingYaRN &&
		positiveFinite(s.RopeAttentionFactor) && s.RopeAttentionFactor != tensor.UnitScale {
		plan.outputScale = s.RopeAttentionFactor
	}
	return plan
}

// AttentionGraphPlan: compiled per-layer attention graph.
type AttentionGraphPlan struct {
	BlockSize       uint32
	Causal          bool
	UseSinks        bool
	ChunkedWindow   bool
	deltaProjection gatedDeltaPolicy
	Window          uint32
	Softcap         float32
	MaxALiBiBias    float32
	// TensorCores admits the causal attention to the tensor-core prompt kernel, as the profile admits it
	// (Runtime.PromptTensorCores).
	TensorCores bool
	nativeMath  bool
}

// Build: materializes compiled attention controls.
func (p AttentionGraphPlan) Build(
	builder *tensor.Builder,
	query, key, value *tensor.Tensor,
	sinks, blockIDs *tensor.Tensor,
	scale float32,
	queryStart uint32,
) *tensor.Tensor {
	if !p.UseSinks {
		sinks = nil
	}
	if p.Window == tensor.FirstOffset {
		blockIDs = nil
	}
	return builder.AttentionWithOptions(query, key, value, tensor.AttentionOptions{
		Sinks: sinks, BlockIDs: blockIDs, Scale: scale, Softcap: p.Softcap,
		MaxALiBiBias: p.MaxALiBiBias, Causal: p.Causal,
		ChunkedWindow: p.ChunkedWindow, QueryStart: queryStart, Window: p.Window, TensorCores: p.TensorCores, NativeMath: p.nativeMath,
	})
}

func (s Spec) attentionGraphPlan(profile ArchitectureProfile, layer uint32) AttentionGraphPlan {
	policy := profile.AttentionGraph
	plan := AttentionGraphPlan{Causal: !s.NonCausalAttention, deltaProjection: policy.GatedDelta}
	if profile.LayerTopology == layerTopologyGatedHyper && int(layer) < len(s.CompressRatios) {
		plan.BlockSize = s.CompressRatios[layer]
	}
	if s.IsSlidingLayer(layer) {
		plan.Window = s.SlidingWindow
		plan.ChunkedWindow = policy.ChunkedWindow
		plan.Softcap = s.AttentionSoftcap
	} else {
		plan.MaxALiBiBias = s.MaxALiBiBias
		plan.Softcap = s.AttentionSoftcap
	}
	plan.UseSinks = policy.UseSinks
	plan.nativeMath = s.Arithmetic.bf16()
	plan.TensorCores = profile.Runtime.PromptTensorCores && !plan.nativeMath
	return plan
}

// moEGraphPlan: compiled routed-expert controls.
type moEGraphPlan struct {
	TopK                  uint32
	NormalizeTopKProb     bool
	Scale                 float32
	Routing               tensor.MoERouting
	Activation            tensor.MoEActivation
	FusedGateUp           bool
	SelectionBias         bool
	OptionalSelectionBias bool
	ExpertIndexDivisor    uint32
	SwiGLUClamp           float32
}

// moEGraphInputs: routed-expert tensor bindings.
type moEGraphInputs struct {
	RouterInput     *tensor.Tensor
	Gate            *tensor.Tensor
	Up              *tensor.Tensor
	Down            *tensor.Tensor
	SelectionBias   *tensor.Tensor
	ExpertScale     *tensor.Tensor
	SelectedExperts *tensor.Tensor
	Biases          *tensor.MoEBiases
}

// Build: materializes compiled routed-expert controls.
func (p moEGraphPlan) Build(
	builder *tensor.Builder,
	input, router *tensor.Tensor,
	inputs moEGraphInputs,
) *tensor.Tensor {
	return builder.MoEWithOptions(input, router, inputs.Up, inputs.Down, tensor.MoEOptions{
		RouterInput: inputs.RouterInput, Gate: inputs.Gate,
		SelectionBias: inputs.SelectionBias, ExpertScale: inputs.ExpertScale,
		SelectedExperts: inputs.SelectedExperts, Biases: inputs.Biases,
		TopK: p.TopK, NormalizeTopKProb: p.NormalizeTopKProb, Scale: p.Scale,
		Routing: p.Routing, Activation: p.Activation, FusedGateUp: p.FusedGateUp,
		ExpertIndexDivisor: p.ExpertIndexDivisor, SwiGLUClamp: p.SwiGLUClamp,
	})
}

// BuildLayer: standard layer-weight bindings.
func (p moEGraphPlan) BuildLayer(
	builder *tensor.Builder,
	input, routerInput *tensor.Tensor,
	weights LayerGraphWeights,
) *tensor.Tensor {
	if p.OptionalSelectionBias {
		p.SelectionBias = weights.FeedForwardExpertBias != nil
	}
	up := weights.FeedForwardUpExperts
	gate := weights.FeedForwardGateExperts
	if weights.FeedForwardGateUpExperts != nil {
		up = weights.FeedForwardGateUpExperts
		gate = nil
		p.FusedGateUp = true
	}
	var selectionBias *tensor.Tensor
	if p.SelectionBias {
		selectionBias = weights.FeedForwardExpertBias
	}
	var biases *tensor.MoEBiases
	if p.Activation == tensor.MoEActivationSwiGLUOAI {
		biases = &tensor.MoEBiases{
			Router: weights.FeedForwardRouterBias,
			Gate:   weights.FeedForwardGateBias,
			Up:     weights.FeedForwardUpBias,
			Down:   weights.FeedForwardDownBias,
		}
	}
	return p.Build(builder, input, weights.FeedForwardRouter, moEGraphInputs{
		RouterInput: routerInput, Gate: gate, Up: up,
		Down: weights.FeedForwardDownExperts, SelectionBias: selectionBias,
		ExpertScale: weights.FeedForwardDownExpertsScale, Biases: biases,
	})
}

func (s Spec) moeGraphPlan(profile ArchitectureProfile, layer uint32) moEGraphPlan {
	policy := profile.Experts
	routing := tensor.MoERoutingSoftmax
	if s.ExpertGatingFunc == expertGatingSigmoid {
		routing = tensor.MoERoutingSigmoid
	}
	switch policy.Routing {
	case expertRouteSigmoid:
		routing = tensor.MoERoutingSigmoid
	case expertRouteSelectedSoftmax:
		routing = tensor.MoERoutingSelectedSoftmax
	}
	normalize := true
	switch policy.Normalization {
	case expertNormalizeMetadata:
		normalize = s.ExpertWeightsNorm
	case expertNormalizeNever:
		normalize = false
	}
	activation := policy.Activation
	if activation == tensor.MoEActivationNone {
		activation = tensor.MoEActivationSiLU
	}
	var clamp float32
	if policy.ClampSwiGLU {
		clamp = s.LayerExpertSwiGLUClamp(layer)
	}
	return moEGraphPlan{
		TopK: s.ExpertUsedCount, NormalizeTopKProb: normalize,
		Scale: s.ExpertWeightsScale, Routing: routing, Activation: activation,
		SelectionBias: policy.SelectionBias, OptionalSelectionBias: policy.OptionalSelectionBias,
		ExpertIndexDivisor: tensor.SingletonExtent, SwiGLUClamp: clamp,
	}
}
