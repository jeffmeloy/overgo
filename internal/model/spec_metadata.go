package model

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"overgo/internal/gguf"
	"overgo/internal/hostmath"
	"overgo/internal/tensor"
)

const (
	yarnLogFactorStep   = float32(0.1)
	yarnDefaultBetaFast = float32(32)
	yarnDefaultBetaSlow = float32(1)
)

type specMetadata struct {
	values       map[string]gguf.Value
	architecture string
	prefix       string
	profile      ArchitectureProfile
}

type specReadState struct {
	declaredBlockCount uint32
	declaredExperts    bool
}

type metadataCardinality uint8

const (
	metadataScalar metadataCardinality = iota
	metadataLayer
	metadataLayerCompatible
	metadataFixedOne
	metadataFixedZero
	metadataMirrorHeads
	metadataMirrorHeadsOptional
	metadataHybridLayers
)

// metadataShapePolicy: base FFN and attention metadata layout.
type metadataShapePolicy struct {
	FeedForward               metadataCardinality
	Heads                     metadataCardinality
	KVHeads                   metadataCardinality
	PreserveLayerKV           bool
	InferRecurrentFromZeroFFN bool
	GroupNorm                 bool
	MLAHeadLengths            bool
	SWAHeadLengths            bool
	DraftBeforeShape          bool
	PreserveDraftLayers       bool
}

func newSpecMetadataWithProfile(file *gguf.File, resolved *ArchitectureProfile) (specMetadata, error) {
	if file == nil {
		return specMetadata{}, errors.New("model file is nil")
	}
	values := make(map[string]gguf.Value, len(file.Metadata))
	for _, item := range file.Metadata {
		values[item.Key] = item.Value
	}
	architecture, err := required[string](values, "general.architecture", gguf.ValueTypeString)
	if err != nil {
		return specMetadata{}, err
	}
	var profile ArchitectureProfile
	if resolved == nil {
		var supported bool
		profile, supported = LookupArchitecture(architecture)
		if !supported {
			return specMetadata{}, &UnsupportedArchitectureError{Architecture: architecture}
		}
	} else {
		profile = *resolved
		if err := ValidateArchitectureProfile(profile); err != nil {
			return specMetadata{}, err
		}
		if profile.Name == "" || profile.Name != architecture {
			return specMetadata{}, fmt.Errorf(
				"model profile %q does not match architecture %q", profile.Name, architecture,
			)
		}
	}
	return specMetadata{
		values: values, architecture: architecture, prefix: architecture + ".", profile: profile,
	}, nil
}

func (m specMetadata) readBase(spec *Spec) (specReadState, error) {
	values, prefix := m.values, m.prefix
	if _, exists := values["general.source_arithmetic"]; exists {
		value, err := required[string](values, "general.source_arithmetic", gguf.ValueTypeString)
		if err != nil {
			return specReadState{}, err
		}
		spec.Arithmetic = ArithmeticPolicy(value)
		if err = spec.validateArithmetic(m.profile); err != nil {
			return specReadState{}, err
		}
	}
	if m.profile.Validation.Attention == attentionValidationQKNormEpsilon {
		spec.SandwichNorm, _ = optional[bool](values, "chameleon.swin_norm", gguf.ValueTypeBool)
	}
	if value, ok := optional[string](values, "general.name", gguf.ValueTypeString); ok {
		spec.Name = value
	}
	pooling, _ := optional[uint32](values, prefix+"pooling_type", gguf.ValueTypeUint32)
	spec.PoolingType = poolingType(pooling)
	if !spec.PoolingType.Valid() {
		return specReadState{}, fmt.Errorf("metadata %q has unsupported pooling type %d", prefix+"pooling_type", spec.PoolingType)
	}
	if labels, ok, err := optionalArray[string](
		values, prefix+"classifier.output_labels", gguf.ValueTypeString,
	); err != nil {
		return specReadState{}, err
	} else if ok {
		spec.ClassifierLabels = slices.Clone(labels)
	}
	if m.profile.Has(architectureLatentKVLayout) {
		spec.VocabularySize, _ = optional[uint32](values, prefix+"vocab_size", gguf.ValueTypeUint32)
		if tokens, ok := values["tokenizer.ggml.tokens"]; ok && spec.VocabularySize == tensor.FirstOffset {
			if tokens.Type != gguf.ValueTypeArray || tokens.ArrayType != gguf.ValueTypeString {
				return specReadState{}, errors.New(`metadata "tokenizer.ggml.tokens" must be a string array`)
			}
			if tokens.Count() > int(math.MaxUint32) {
				return specReadState{}, errors.New("tokenizer vocabulary exceeds uint32")
			}
			spec.VocabularySize = uint32(tokens.Count())
		}
	}
	state := specReadState{}
	if m.profile.Validation.ExpertMetadata == expertMetadataWhenDeclared {
		count, ok := optional[uint32](values, prefix+"expert_count", gguf.ValueTypeUint32)
		state.declaredExperts = ok && count > tensor.FirstOffset
	}
	var err error
	if spec.BlockCount, err = required[uint32](values, prefix+"block_count", gguf.ValueTypeUint32); err != nil {
		return specReadState{}, err
	}
	state.declaredBlockCount = spec.BlockCount
	if m.profile.Metadata.DraftBeforeShape {
		if err := m.readDraftLayers(spec); err != nil {
			return specReadState{}, err
		}
	}
	if err = readRequiredMetadataFields(
		values, prefix, gguf.ValueTypeUint32,
		metadataDestination("context_length", &spec.ContextLength),
		metadataDestination("embedding_length", &spec.EmbeddingLength),
	); err != nil {
		return specReadState{}, err
	}
	if err := m.readProfileMetadata(spec); err != nil {
		return specReadState{}, err
	}
	return state, nil
}

func (m specMetadata) readAttentionMetadata(spec *Spec, state specReadState) error {
	values, prefix := m.values, m.prefix
	policy := m.profile.Metadata
	var err error
	switch policy.FeedForward {
	case metadataLayer:
		spec.LayerFeedForward, err = requiredLayerUint32(values, prefix+"feed_forward_length", spec.BlockCount)
	case metadataLayerCompatible:
		spec.LayerFeedForward, err = requiredLayerUint32Compatible(values, prefix+"feed_forward_length", spec.BlockCount)
	default:
		key := "feed_forward_length"
		if m.profile.LayerTopology == layerTopologyGatedHyper {
			key = "expert_feed_forward_length"
		}
		spec.FeedForwardLength, err = required[uint32](values, prefix+key, gguf.ValueTypeUint32)
	}
	if err != nil {
		return err
	}
	if len(spec.LayerFeedForward) > tensor.FirstOffset {
		spec.FeedForwardLength = firstPositive(spec.LayerFeedForward)
	}
	switch policy.Heads {
	case metadataFixedOne:
		spec.HeadCount = tensor.SingletonExtent
	case metadataLayer:
		spec.LayerHeadCounts, err = requiredLayerUint32(values, prefix+"attention.head_count", spec.BlockCount)
	case metadataLayerCompatible:
		spec.LayerHeadCounts, err = requiredLayerUint32Compatible(values, prefix+"attention.head_count", state.declaredBlockCount)
	default:
		spec.HeadCount, err = required[uint32](values, prefix+"attention.head_count", gguf.ValueTypeUint32)
	}
	if err != nil {
		return err
	}
	if len(spec.LayerHeadCounts) > tensor.FirstOffset {
		spec.HeadCount = firstPositive(spec.LayerHeadCounts)
	}
	switch policy.KVHeads {
	case metadataFixedOne:
		spec.HeadCountKV = tensor.SingletonExtent
	case metadataFixedZero:
		spec.HeadCountKV = tensor.FirstOffset
	case metadataMirrorHeads, metadataMirrorHeadsOptional:
		spec.HeadCountKV = spec.HeadCount
		if policy.KVHeads == metadataMirrorHeadsOptional {
			spec.HeadCountKV = optionalOr(
				values, prefix+"attention.head_count_kv", gguf.ValueTypeUint32, spec.HeadCount,
			)
		}
	case metadataLayer:
		spec.LayerKVHeadCounts, err = requiredLayerUint32(values, prefix+"attention.head_count_kv", state.declaredBlockCount)
		spec.HeadCountKV = firstPositive(spec.LayerKVHeadCounts)
	case metadataLayerCompatible:
		spec.LayerKVHeadCounts, err = requiredLayerUint32Compatible(values, prefix+"attention.head_count_kv", state.declaredBlockCount)
		spec.HeadCountKV = firstPositive(spec.LayerKVHeadCounts)
		if policy.InferRecurrentFromZeroFFN && err == nil {
			spec.RecurrentLayers = make([]bool, spec.BlockCount)
			for block := uint32(tensor.FirstOffset); block < spec.BlockCount; block++ {
				spec.RecurrentLayers[block] = spec.LayerKVHeadCounts[block] == tensor.FirstOffset &&
					spec.LayerFeedForward[block] == tensor.FirstOffset
			}
		}
	case metadataHybridLayers:
		var counts []uint32
		counts, err = requiredArray[uint32](values, prefix+"attention.head_count_kv", gguf.ValueTypeUint32)
		if err == nil && len(counts) != int(spec.BlockCount) {
			return fmt.Errorf("metadata %q has %d values, need %d", prefix+"attention.head_count_kv", len(counts), spec.BlockCount)
		}
		if err == nil {
			spec.RecurrentLayers = make([]bool, len(counts))
			if policy.PreserveLayerKV {
				spec.LayerKVHeadCounts = slices.Clone(counts)
			}
			for index, count := range counts {
				if count == tensor.FirstOffset {
					spec.RecurrentLayers[index] = true
					continue
				}
				if spec.HeadCountKV == tensor.FirstOffset {
					spec.HeadCountKV = count
				} else if spec.HeadCountKV != count {
					return errors.New("hybrid attention layers use differing positive KV head counts")
				}
			}
		}
	default:
		spec.HeadCountKV, err = required[uint32](values, prefix+"attention.head_count_kv", gguf.ValueTypeUint32)
	}
	if err != nil {
		return err
	}
	if policy.GroupNorm {
		if spec.GroupNormEpsilon, err = required[float32](values, prefix+"attention.group_norm_epsilon", gguf.ValueTypeFloat32); err != nil {
			return err
		}
		if spec.GroupNormGroups, err = required[uint32](values, prefix+"attention.group_norm_groups", gguf.ValueTypeUint32); err != nil {
			return err
		}
	}
	spec.KeyLength, _ = optional[uint32](values, prefix+"attention.key_length", gguf.ValueTypeUint32)
	spec.ValueLength, _ = optional[uint32](values, prefix+"attention.value_length", gguf.ValueTypeUint32)
	if policy.GroupNorm {
		spec.KeyLength, spec.ValueLength = spec.PosNetEmbeddingLength, spec.PosNetEmbeddingLength
	}
	if policy.MLAHeadLengths {
		if value, ok := optional[uint32](values, prefix+"attention.key_length_mla", gguf.ValueTypeUint32); ok {
			spec.KeyLength = value
		}
		if value, ok := optional[uint32](values, prefix+"attention.value_length_mla", gguf.ValueTypeUint32); ok {
			spec.ValueLength = value
		}
	}
	if spec.HeadCount > tensor.FirstOffset &&
		(spec.KeyLength == tensor.FirstOffset || spec.ValueLength == tensor.FirstOffset) {
		if spec.EmbeddingLength%spec.HeadCount != tensor.FirstOffset {
			return errors.New("embedding length is not divisible by attention head count")
		}
		headLength := spec.EmbeddingLength / spec.HeadCount
		if spec.KeyLength == tensor.FirstOffset {
			spec.KeyLength = headLength
		}
		if spec.ValueLength == tensor.FirstOffset {
			spec.ValueLength = headLength
		}
	}
	if policy.SWAHeadLengths {
		if err = readRequiredMetadataFields(
			values, prefix, gguf.ValueTypeUint32,
			metadataDestination("attention.key_length_swa", &spec.KeyLengthSWA),
			metadataDestination("attention.value_length_swa", &spec.ValueLengthSWA),
		); err != nil {
			return err
		}
	}
	return nil
}

func (m specMetadata) readPosition(spec *Spec) error {
	values, architecture, prefix, profile := m.values, m.architecture, m.prefix, m.profile
	validation := profile.Validation
	if !spec.RopeDisabled && profile.Forward.Operation != ForwardOperationEncoder {
		optionalBase := validation.optionalRopeBase()
		if optionalBase {
			spec.RopeFrequencyBase = optionalOr(
				values, prefix+"rope.freq_base", gguf.ValueTypeFloat32, profile.MetadataDefaults.RopeFrequencyBase,
			)
		} else if value, err := required[float32](values, prefix+"rope.freq_base", gguf.ValueTypeFloat32); err != nil {
			return err
		} else {
			spec.RopeFrequencyBase = value
		}
		if scalingType, ok := optional[string](values, prefix+"rope.scaling.type", gguf.ValueTypeString); ok &&
			scalingType != "" && scalingType != "none" {
			kind := ropeScalingKind(scalingType)
			gatedDeltaMulti := profile.Attention == AttentionGatedDelta && profile.Has(architectureMultiAxisPositions)
			longRoPE := profile.Has(architectureLongRoPE) && kind == ropeScalingLongRoPE
			yarn := kind == ropeScalingYaRN && (profile.Has(architectureLatentKVLayout) ||
				validation.MLA == mlaValidationCompressedHyper || validation.supportsYaRN())
			if gatedDeltaMulti || kind != ropeScalingLinear && !longRoPE && !yarn {
				return fmt.Errorf("model architecture %q uses unsupported RoPE scaling type %q", architecture, scalingType)
			}
			spec.RopeScalingType = kind
			if kind == ropeScalingLinear || kind == ropeScalingYaRN {
				value, err := required[float32](values, prefix+"rope.scaling.factor", gguf.ValueTypeFloat32)
				if err != nil {
					return err
				}
				spec.RopeScalingFactor = value
			}
			if kind == ropeScalingYaRN {
				value, err := required[uint32](values, prefix+"rope.scaling.original_context_length", gguf.ValueTypeUint32)
				if err != nil {
					return err
				}
				spec.OriginalContextLength = value
				spec.YaRNExtFactor = tensor.UnitScale
				spec.YaRNAttentionFactor =
					tensor.UnitScale / (tensor.UnitScale + yarnLogFactorStep*float32(math.Log(float64(spec.RopeScalingFactor))))
				spec.YaRNBetaFast, spec.YaRNBetaSlow = yarnDefaultBetaFast, yarnDefaultBetaSlow
				if positiveFinite(profile.MetadataDefaults.YaRNBetaFast) {
					spec.YaRNBetaFast = profile.MetadataDefaults.YaRNBetaFast
				}
				for _, field := range []metadataField[float32]{
					metadataDestination("rope.scaling.yarn_ext_factor", &spec.YaRNExtFactor),
					metadataDestination("rope.scaling.yarn_attn_factor", &spec.YaRNAttentionFactor),
					metadataDestination("rope.scaling.yarn_beta_fast", &spec.YaRNBetaFast),
					metadataDestination("rope.scaling.yarn_beta_slow", &spec.YaRNBetaSlow),
				} {
					if value, ok := optional[float32](
						values, prefix+field.key, gguf.ValueTypeFloat32,
					); ok {
						*field.destination = value
					}
				}
			}
		}
	}
	if profile.readsMetadata(metadataReadALiBi) || profile.EncoderOperator.usesALiBiQKNorm() {
		if !profile.readsMetadata(metadataReadZeroALiBiDefault) {
			spec.MaxALiBiBias = profile.MetadataDefaults.MaxALiBiBias
		}
		if !profile.EncoderOperator.usesALiBiQKNorm() {
			if value, ok := optional[float32](values, prefix+"attention.max_alibi_bias", gguf.ValueTypeFloat32); ok {
				spec.MaxALiBiBias = value
			}
		}
	}
	if profile.DenseWeights.AllowActivationScale {
		spec.AttentionClamp, _ = optional[float32](values, prefix+"attention.clamp_kqv", gguf.ValueTypeFloat32)
	}
	if validation.Hybrid == hybridValidationModelFeedForwardExperts {
		value, err := required[float32](values, prefix+"attention.clamp_kqv", gguf.ValueTypeFloat32)
		if err != nil {
			return err
		}
		spec.AttentionClamp = value
	}
	return nil
}

func (m specMetadata) readDraftLayers(spec *Spec) error {
	if m.profile.DraftKind == draftNone {
		return nil
	}
	key := m.prefix + "nextn_predict_layers"
	nextN, _ := optional[uint32](m.values, key, gguf.ValueTypeUint32)
	if nextN == tensor.FirstOffset {
		return nil
	}
	if nextN >= spec.BlockCount ||
		(m.profile.DraftKind == draftSingleCatalog || m.profile.DraftKind == draftOptionalSingleCatalog) &&
			nextN != singleDraftHeadCount {
		return errors.New("draft layer count is invalid")
	}
	spec.NextNPredictLayers = nextN
	spec.BlockCount -= nextN
	if limit := int(spec.BlockCount); !m.profile.Metadata.PreserveDraftLayers && len(spec.LayerKVHeadCounts) > limit {
		spec.LayerKVHeadCounts = spec.LayerKVHeadCounts[:limit]
	}
	return nil
}

// metadataReadMode: missing-key handling for one compiled scalar read.
type metadataReadMode uint8

const (
	metadataReadRequired metadataReadMode = iota
	metadataReadAssignZero
	metadataReadKeepCurrent
	metadataReadKeepNonZero
)

// metadataOpKind: shape of one compiled metadata operation.
type metadataOpKind uint8

const (
	metadataOpUint32 metadataOpKind = iota
	metadataOpFloat32
	metadataOpBool
	metadataOpSetUint32
	metadataOpSetBool
	metadataOpDefaults
	metadataOpInverseKeyScale
	metadataOpEpsilonEither
	metadataOpRopeSections
	metadataOpSlidingPatternType
	metadataOpHalveFeedForward
	metadataOpExpertFeedForwardFromModel
	metadataOpExpertFeedForwardOptionalModel
	metadataOpSharedFeedForwardFromModel
	metadataOpSharedFeedForwardFromExpert
	metadataOpSharedFeedForwardScale
	metadataOpSharedFeedForwardPolicy
	metadataOpKeyedDeltaDimensions
	metadataOpSlidingSchedule
	metadataOpAttentionScaleFromValueWidth
	metadataOpHiddenActivation
	metadataOpLayerFloat32
	metadataOpDecoderMetadata
	metadataOpRecurrentLayers
	metadataOpRotaryAlpha
	metadataOpBlockCountVariant
	metadataOpSetFloat32
	metadataOpCopyUint32
	metadataOpLongRoPE
	metadataOpYaRNAttentionFactor
	metadataOpVocabulary
	metadataOpSharedFeedForwardScaleChecked
	metadataOpLatentRuntimeDefaults
	metadataOpIndexerLayers
	metadataOpCompressRatios
	metadataOpLayerClampPair
)

type slidingMetadataPolicy uint8

const (
	slidingTargetLayer slidingMetadataPolicy = iota + 1
	slidingRequiredMixed
	slidingRequiredCompatible
	slidingSharedKV
	slidingDefaultMixed
	slidingOptionalMixed
	slidingDualExpert
	slidingRuntimeOptional
	slidingRuntimeDual
	slidingRuntimeRotary
	slidingRuntimeRotaryExperts
)

// metadataOp: one compiled read/derive/validate/bind operation. field names
// a Spec destination resolved through the exported field set.
type metadataOp struct {
	kind       metadataOpKind
	key        string
	u32        func(*Spec) *uint32
	f32        func(*Spec) *float32
	boolean    func(*Spec) *bool
	f32s       func(*Spec) *[]float32
	sourceU32  func(*Spec) *uint32
	mode       metadataReadMode
	value      uint32
	floatValue float32
	flag       bool
	slide      slidingMetadataPolicy
	absolute   bool
}

func setU32(destination func(*Spec) *uint32, value uint32) metadataOp {
	return metadataOp{kind: metadataOpSetUint32, u32: destination, value: value}
}

type u32MetadataOp metadataOp
type f32MetadataOp metadataOp
type boolMetadataOp metadataOp

func (o u32MetadataOp) at(key string, destination func(*Spec) *uint32) metadataOp {
	result := metadataOp(o)
	result.key, result.u32 = key, destination
	return result
}

func (o f32MetadataOp) at(key string, destination func(*Spec) *float32) metadataOp {
	result := metadataOp(o)
	result.key, result.f32 = key, destination
	return result
}

func (o boolMetadataOp) at(key string, destination func(*Spec) *bool) metadataOp {
	result := metadataOp(o)
	result.key, result.boolean = key, destination
	return result
}

// scalar-read templates: kind and missing-key mode without a binding.
var (
	opReqU32     = u32MetadataOp{kind: metadataOpUint32}
	opZeroU32    = u32MetadataOp{kind: metadataOpUint32, mode: metadataReadAssignZero}
	opKeepU32    = u32MetadataOp{kind: metadataOpUint32, mode: metadataReadKeepCurrent}
	opNonzeroU32 = u32MetadataOp{kind: metadataOpUint32, mode: metadataReadKeepNonZero}
	opReqF32     = f32MetadataOp{kind: metadataOpFloat32}
	opZeroF32    = f32MetadataOp{kind: metadataOpFloat32, mode: metadataReadAssignZero}
	opKeepF32    = f32MetadataOp{kind: metadataOpFloat32, mode: metadataReadKeepCurrent}
	opReqBool    = boolMetadataOp{kind: metadataOpBool}
	opZeroBool   = boolMetadataOp{kind: metadataOpBool, mode: metadataReadAssignZero}
)

var (
	ropeDimensionRequired     = metadataOp{kind: metadataOpUint32, key: "rope.dimension_count", u32: func(spec *Spec) *uint32 { return &spec.RopeDimensionCount }}
	ropeDimensionAssigned     = metadataOp{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "rope.dimension_count", u32: func(spec *Spec) *uint32 { return &spec.RopeDimensionCount }}
	expertFeedForwardRequired = metadataOp{kind: metadataOpUint32, key: "expert_feed_forward_length", u32: func(spec *Spec) *uint32 { return &spec.ExpertFeedForward }}
	expertGatingRequired      = metadataOp{kind: metadataOpUint32, key: "expert_gating_func", u32: func(spec *Spec) *uint32 { return &spec.ExpertGatingFunc }}
	sharedWidthOptional       = metadataOp{kind: metadataOpUint32, mode: metadataReadKeepCurrent, key: "expert_shared_feed_forward_length", u32: func(spec *Spec) *uint32 { return &spec.SharedExpertFF }}
	leadingDenseOptional      = metadataOp{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "leading_dense_block_count", u32: func(spec *Spec) *uint32 { return &spec.LeadingDenseBlocks }}
	expertNormAlways          = metadataOp{kind: metadataOpSetBool, boolean: func(spec *Spec) *bool { return &spec.ExpertWeightsNorm }, flag: true}
	expertNormOptional        = metadataOp{kind: metadataOpBool, mode: metadataReadAssignZero, key: "expert_weights_norm", boolean: func(spec *Spec) *bool { return &spec.ExpertWeightsNorm }}
	sectionsRequired          = metadataOp{kind: metadataOpRopeSections, key: "rope.dimension_sections"}
	sectionsOptional          = metadataOp{kind: metadataOpRopeSections, key: "rope.dimension_sections", mode: metadataReadKeepCurrent}
)

// cohere2CoreProgram: shared Cohere2 and Cohere2-MoE core reads.
var cohere2CoreProgram = []metadataOp{
	{kind: metadataOpFloat32, key: "logit_scale", f32: func(spec *Spec) *float32 { return &spec.LogitScale }},
	ropeDimensionRequired,
	{kind: metadataOpSlidingPatternType, key: "attention.sliding_window_pattern"},
}

// coreAttentionPrograms: architecture-core reads keyed by attention contract.
var coreAttentionPrograms = map[AttentionValidationPolicy][]metadataOp{
	attentionValidationScaledWindow:                 {{kind: metadataOpFloat32, key: "logit_scale", f32: func(spec *Spec) *float32 { return &spec.LogitScale }}},
	attentionValidationFullRotary:                   {{kind: metadataOpFloat32, key: "logit_scale", f32: func(spec *Spec) *float32 { return &spec.LogitScale }}},
	attentionValidationRequiredSlidingRotary:        cohere2CoreProgram,
	attentionValidationRequiredSlidingRotaryExperts: cohere2CoreProgram,
	attentionValidationPartialRotaryRequired:        {ropeDimensionRequired},
	attentionValidationPartialRotaryFixed:           {ropeDimensionRequired},
	attentionValidationScaledPartialRotary: {
		ropeDimensionRequired,
		{kind: metadataOpUint32, key: "rope.scaling.original_context_length", u32: func(spec *Spec) *uint32 { return &spec.OriginalContextLength }},
	},
	attentionValidationSlidingRotaryEmbeddingProjection: {
		{kind: metadataOpUint32, key: "attention.sliding_window", u32: func(spec *Spec) *uint32 { return &spec.SlidingWindow }},
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "dense_2_feat_in", u32: func(spec *Spec) *uint32 { return &spec.Dense2FeatureIn }},
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "dense_2_feat_out", u32: func(spec *Spec) *uint32 { return &spec.Dense2FeatureOut }},
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "dense_3_feat_in", u32: func(spec *Spec) *uint32 { return &spec.Dense3FeatureIn }},
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "dense_3_feat_out", u32: func(spec *Spec) *uint32 { return &spec.Dense3FeatureOut }},
	},
	attentionValidationOptionalRotaryBase: {
		ropeDimensionAssigned,
		{kind: metadataOpBool, key: "use_parallel_residual", boolean: func(spec *Spec) *bool { return &spec.ParallelResidual }},
	},
	attentionValidationHalvedFeedForward:           {{kind: metadataOpHalveFeedForward}},
	attentionValidationOptionalRopeSections:        {sectionsOptional},
	attentionValidationOptionalRopeSectionsExperts: {sectionsOptional},
	attentionValidationOptionalRotaryBaseGQA:       {ropeDimensionAssigned},
	attentionValidationSharedKVAttention:           {{kind: metadataOpSlidingSchedule, slide: slidingSharedKV}},
	attentionValidationFullHeadSlidingRotary: {
		{kind: metadataOpUint32, mode: metadataReadKeepCurrent, key: "attention.sliding_window", u32: func(spec *Spec) *uint32 { return &spec.SlidingWindow }},
		{kind: metadataOpHiddenActivation},
	},
	attentionValidationFullScaledRotaryXIELU: {
		{kind: metadataOpLayerFloat32, key: "xielu.alpha_n", f32s: func(spec *Spec) *[]float32 { return &spec.XIELUAlphaN }},
		{kind: metadataOpLayerFloat32, key: "xielu.alpha_p", f32s: func(spec *Spec) *[]float32 { return &spec.XIELUAlphaP }},
		{kind: metadataOpLayerFloat32, key: "xielu.beta", f32s: func(spec *Spec) *[]float32 { return &spec.XIELUBeta }},
		{kind: metadataOpLayerFloat32, key: "xielu.eps", f32s: func(spec *Spec) *[]float32 { return &spec.XIELUEpsilon }},
	},
	attentionValidationLayerwiseQKNorm: {
		sectionsOptional,
		{kind: metadataOpRotaryAlpha},
	},
}

// coreFlagPrograms: architecture-core reads keyed by metadata-read facts.
var coreFlagPrograms = []struct {
	flag    MetadataReadPolicy
	program []metadataOp
}{
	{metadataReadGPTJRotary, []metadataOp{ropeDimensionRequired}},
	{metadataReadCommandRLogits, []metadataOp{{kind: metadataOpFloat32, mode: metadataReadAssignZero, key: "logit_scale", f32: func(spec *Spec) *float32 { return &spec.LogitScale }}}},
	{metadataReadVisualSections, []metadataOp{sectionsRequired}},
	{metadataReadQwen3VLDeepstack, []metadataOp{{kind: metadataOpUint32, mode: metadataReadKeepCurrent, key: "n_deepstack_layers", u32: func(spec *Spec) *uint32 { return &spec.DeepstackLayerCount }}}},
	{metadataReadOLMoClamp, []metadataOp{{kind: metadataOpFloat32, mode: metadataReadKeepCurrent, key: "attention.clamp_kqv", f32: func(spec *Spec) *float32 { return &spec.AttentionClamp }}}},
}

// expertProductProgram: shared-product MoE width reads with optional gating
// and weights-norm overrides.
func expertProductProgram(gating, norm bool) []metadataOp {
	program := []metadataOp{expertFeedForwardRequired, opReqU32.at("expert_shared_count", func(spec *Spec) *uint32 { return &spec.SharedExpertCount })}
	if gating {
		program = append(program, expertGatingRequired)
	}
	program = append(program, metadataOp{kind: metadataOpSharedFeedForwardFromExpert}, metadataOp{kind: metadataOpSharedFeedForwardScale})
	if norm {
		program = append(program, expertNormOptional)
	}
	return append(program, leadingDenseOptional)
}

// expertHybridPrograms: expert-stage reads keyed by hybrid contract, compiled at their first use.
var expertHybridPrograms = sync.OnceValue(func() map[HybridValidationPolicy][]metadataOp {
	return map[HybridValidationPolicy][]metadataOp{
		hybridValidationSigmoidExperts:            {{kind: metadataOpSetUint32, u32: func(spec *Spec) *uint32 { return &spec.ExpertGatingFunc }, value: expertGatingSigmoid}, expertNormAlways},
		hybridValidationRequiredExpertFeedForward: {expertFeedForwardRequired, expertNormAlways},
		hybridValidationSharedExpertProduct: {
			expertFeedForwardRequired,
			{kind: metadataOpSharedFeedForwardPolicy},
			expertNormAlways,
		},
		hybridValidationModelFeedForwardExperts: {{kind: metadataOpExpertFeedForwardFromModel}, expertNormAlways},
		hybridValidationDualExpertProduct: {
			{kind: metadataOpExpertFeedForwardFromModel},
			expertNormAlways,
			expertGatingRequired,
		},
		hybridValidationWeightedExpertProduct:              expertProductProgram(true, true),
		hybridValidationProductSharedExperts:               expertProductProgram(false, true),
		hybridValidationProductExperts:                     expertProductProgram(false, false),
		hybridValidationAlternatingShortConvolutionExperts: {expertFeedForwardRequired, expertGatingRequired, leadingDenseOptional},
		hybridValidationScaledSharedExperts: {
			expertFeedForwardRequired,
			{kind: metadataOpUint32, key: "expert_shared_count", u32: func(spec *Spec) *uint32 { return &spec.SharedExpertCount }},
			{kind: metadataOpSharedFeedForwardFromExpert},
			sharedWidthOptional,
			{kind: metadataOpSharedFeedForwardScale},
			expertGatingRequired,
			expertNormOptional,
			leadingDenseOptional,
		},
		hybridValidationNormalizedSharedExperts: {
			{kind: metadataOpExpertFeedForwardFromModel, flag: true},
			{kind: metadataOpSetUint32, u32: func(spec *Spec) *uint32 { return &spec.SharedExpertCount }, value: tensor.SingletonExtent},
			{kind: metadataOpSharedFeedForwardFromModel},
			sharedWidthOptional,
		},
		hybridValidationSharedExpertNorm: {
			{kind: metadataOpExpertFeedForwardOptionalModel},
			expertNormAlways,
		},
		hybridValidationMultiHeadDraft: {
			expertFeedForwardRequired,
			{kind: metadataOpSharedFeedForwardPolicy},
			{kind: metadataOpSetUint32, u32: func(spec *Spec) *uint32 { return &spec.ExpertGatingFunc }, value: expertGatingSigmoid},
			{kind: metadataOpUint32, mode: metadataReadKeepNonZero, key: "expert_gating_func", u32: func(spec *Spec) *uint32 { return &spec.ExpertGatingFunc }},
			expertNormOptional,
		},
		hybridValidationSlidingSharedExperts: {
			expertFeedForwardRequired,
			{kind: metadataOpSharedFeedForwardFromExpert},
			sharedWidthOptional,
			{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "expert_shared_count", u32: func(spec *Spec) *uint32 { return &spec.SharedExpertCount }},
			leadingDenseOptional,
			expertGatingRequired,
			expertNormOptional,
		},
	}
})

// expertAttentionPrograms: expert-stage reads keyed by attention contract.
var expertAttentionPrograms = map[AttentionValidationPolicy][]metadataOp{
	attentionValidationPeriodicExperts: {
		expertFeedForwardRequired,
		{kind: metadataOpUint32, key: "interleave_moe_layer_step", u32: func(spec *Spec) *uint32 { return &spec.MoELayerStep }},
		leadingDenseOptional,
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "expert_shared_feed_forward_length", u32: func(spec *Spec) *uint32 { return &spec.SharedExpertFF }},
		expertNormAlways,
	},
}

var rwkv6Reads = []metadataOp{
	{kind: metadataOpUint32, key: "time_mix_extra_dim", u32: func(spec *Spec) *uint32 { return &spec.TimeMixExtraDim }},
	{kind: metadataOpUint32, key: "time_decay_extra_dim", u32: func(spec *Spec) *uint32 { return &spec.TimeDecayExtraDim }},
	{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "rescale_every_n_layers", u32: func(spec *Spec) *uint32 { return &spec.RescaleEvery }},
}

var rwkv7Reads = []metadataOp{
	{kind: metadataOpUint32, key: "attention.decay_lora_rank", u32: func(spec *Spec) *uint32 { return &spec.DecayLoRARank }},
	{kind: metadataOpUint32, key: "attention.iclr_lora_rank", u32: func(spec *Spec) *uint32 { return &spec.ICLRLoRARank }},
	{kind: metadataOpUint32, key: "attention.value_residual_mix_lora_rank", u32: func(spec *Spec) *uint32 { return &spec.ValueMixLoRARank }},
	{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "attention.gate_lora_rank", u32: func(spec *Spec) *uint32 { return &spec.GateLoRARank }},
}

// tokenShiftProgram: WKV reads plus token-shift default.
func tokenShiftProgram(reads []metadataOp, shift uint32) []metadataOp {
	program := append([]metadataOp{opReqU32.at("wkv.head_size", func(spec *Spec) *uint32 { return &spec.WKVHeadSize })}, reads...)
	return append(program, setU32(func(spec *Spec) *uint32 { return &spec.TokenShiftCount }, shift), opKeepU32.at("token_shift_count", func(spec *Spec) *uint32 { return &spec.TokenShiftCount }))
}

// ssmProgram: state-space reads; grouped layouts include group count.
func ssmProgram(grouped bool) []metadataOp {
	program := []metadataOp{
		opReqU32.at("ssm.conv_kernel", func(spec *Spec) *uint32 { return &spec.SSMConvKernel }),
		opReqU32.at("ssm.inner_size", func(spec *Spec) *uint32 { return &spec.SSMInnerSize }),
		opReqU32.at("ssm.state_size", func(spec *Spec) *uint32 { return &spec.SSMStateSize }),
		opReqU32.at("ssm.time_step_rank", func(spec *Spec) *uint32 { return &spec.SSMTimeStepRank }),
	}
	if grouped {
		return append(program, opReqU32.at("ssm.group_count", func(spec *Spec) *uint32 { return &spec.SSMGroupCount }))
	}
	return append(program, setU32(func(spec *Spec) *uint32 { return &spec.SSMGroupCount }, tensor.SingletonExtent), opZeroBool.at("ssm.dt_b_c_rms", func(spec *Spec) *bool { return &spec.SSMDtBCNorm }))
}

// coreRecurrentPrograms: architecture-core reads keyed by recurrent contract, compiled at their first use.
var coreRecurrentPrograms = sync.OnceValue(func() map[RecurrentValidationPolicy][]metadataOp {
	return map[RecurrentValidationPolicy][]metadataOp{
		recurrentValidationTargetLayerBlock:                 {{kind: metadataOpSlidingSchedule, slide: slidingTargetLayer}},
		recurrentValidationTimeMixV6:                        tokenShiftProgram(rwkv6Reads, tensor.PairedExtent),
		recurrentValidationTimeMixV6SharedKV:                tokenShiftProgram(rwkv6Reads, tensor.SingletonExtent),
		recurrentValidationTimeMixV7Gated:                   tokenShiftProgram(rwkv7Reads, tensor.PairedExtent),
		recurrentValidationTimeMixV7:                        tokenShiftProgram(rwkv7Reads, tensor.SingletonExtent),
		recurrentValidationUngroupedStateSpace:              ssmProgram(false),
		recurrentValidationStateSpaceAttentionExperts:       ssmProgram(false),
		recurrentValidationGroupedStateSpace:                ssmProgram(true),
		recurrentValidationGroupedStateSpaceOptionalExperts: ssmProgram(true),
		recurrentValidationUngroupedScheduledStateSpace: append(
			ssmProgram(true), metadataOp{kind: metadataOpAttentionScaleFromValueWidth},
		),
		recurrentValidationScheduledStateSpaceDense:   ssmProgram(true),
		recurrentValidationScheduledStateSpaceExperts: ssmProgram(true),
		recurrentValidationGroupedStateSpaceAttention: ssmProgram(true),
	}
})

// coreHybridPrograms: architecture-core reads keyed by hybrid contract, compiled at their first use; the gated-delta
// layouts read the grouped state-space program, the rotary ones after the rope dimension and sections.
var coreHybridPrograms = sync.OnceValue(func() map[HybridValidationPolicy][]metadataOp {
	gatedDeltaCoreProgram := ssmProgram(true)
	gatedDeltaRotaryCoreProgram := append(
		[]metadataOp{ropeDimensionRequired, sectionsRequired}, gatedDeltaCoreProgram...,
	)
	return map[HybridValidationPolicy][]metadataOp{
		hybridValidationAlternatingGatedDelta:        gatedDeltaCoreProgram,
		hybridValidationAlternatingGatedDeltaHybrid:  gatedDeltaRotaryCoreProgram,
		hybridValidationAlternatingGatedDeltaExperts: gatedDeltaRotaryCoreProgram,
		hybridValidationSigmoidExperts:               {{kind: metadataOpSlidingSchedule, slide: slidingRequiredMixed}},
		hybridValidationCompressedHyperDraft:         {{kind: metadataOpSlidingSchedule, slide: slidingRequiredCompatible}},
		hybridValidationSlidingSharedExperts:         {{kind: metadataOpSlidingSchedule, slide: slidingDefaultMixed}},
		hybridValidationDualExpertProduct:            {{kind: metadataOpSlidingSchedule, slide: slidingDualExpert}},
	}
})

var coreMLAPrograms = map[MLAValidationPolicy][]metadataOp{
	mlaValidationHybridLinearAttention: {
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "attention.q_lora_rank", u32: func(spec *Spec) *uint32 { return &spec.QLoRARank }},
		{kind: metadataOpUint32, key: "attention.kv_lora_rank", u32: func(spec *Spec) *uint32 { return &spec.KVLoRARank }},
		ropeDimensionRequired,
		{kind: metadataOpUint32, key: "ssm.conv_kernel", u32: func(spec *Spec) *uint32 { return &spec.SSMConvKernel }},
		{kind: metadataOpUint32, key: "kda.head_dim", u32: func(spec *Spec) *uint32 { return &spec.KDAHeadDim }},
		{kind: metadataOpKeyedDeltaDimensions},
	},
}

// lfm2RuntimeProgram: short-convolution cache and sliding-window reads.
var lfm2RuntimeProgram = []metadataOp{
	{kind: metadataOpUint32, key: "shortconv.l_cache", u32: func(spec *Spec) *uint32 { return &spec.ShortConvCacheLength }},
	{kind: metadataOpUint32, mode: metadataReadKeepCurrent, key: "attention.sliding_window", u32: func(spec *Spec) *uint32 { return &spec.SlidingWindow }},
}

var runtimeAttentionPrograms = map[AttentionValidationPolicy][]metadataOp{
	attentionValidationRequiredSlidingFrequency:     {{kind: metadataOpSlidingSchedule, slide: slidingRuntimeOptional}},
	attentionValidationScaledSlidingAttention:       {{kind: metadataOpSlidingSchedule, slide: slidingRuntimeOptional}},
	attentionValidationSharedKVAlternatingState:     {{kind: metadataOpSlidingSchedule, slide: slidingRuntimeOptional}},
	attentionValidationOptionalSlidingFrequency:     {{kind: metadataOpSlidingSchedule, slide: slidingRuntimeOptional}},
	attentionValidationScaledWindow:                 {{kind: metadataOpSlidingSchedule, slide: slidingDefaultMixed}},
	attentionValidationRequiredSlidingRotary:        {{kind: metadataOpSlidingSchedule, slide: slidingRuntimeRotary}},
	attentionValidationRequiredSlidingRotaryExperts: {{kind: metadataOpSlidingSchedule, slide: slidingRuntimeRotaryExperts}},
	attentionValidationPerLayerDualRotaryAttention: {
		{kind: metadataOpSlidingSchedule, slide: slidingRuntimeDual},
		{kind: metadataOpUint32, key: "rope.dimension_count", u32: func(spec *Spec) *uint32 { return &spec.RopeDimensionCount }},
		{kind: metadataOpUint32, key: "rope.dimension_count_swa", u32: func(spec *Spec) *uint32 { return &spec.RopeDimensionSWA }},
		{kind: metadataOpUint32, key: "embedding_length_per_layer_input", u32: func(spec *Spec) *uint32 { return &spec.EmbeddingPerLayer }},
		{kind: metadataOpUint32, mode: metadataReadAssignZero, key: "attention.shared_kv_layers", u32: func(spec *Spec) *uint32 { return &spec.SharedKVLayers }},
		{kind: metadataOpSetFloat32, f32: func(spec *Spec) *float32 { return &spec.AttentionScale }, floatValue: tensor.UnitScale},
	},
	attentionValidationTargetHiddenDualRotaryAttention: {
		{kind: metadataOpSlidingSchedule, slide: slidingRuntimeDual},
		{kind: metadataOpCopyUint32, sourceU32: func(spec *Spec) *uint32 { return &spec.KeyLengthSWA }, u32: func(spec *Spec) *uint32 { return &spec.RopeDimensionSWA }},
		{kind: metadataOpSetFloat32, f32: func(spec *Spec) *float32 { return &spec.AttentionScale }, floatValue: tensor.UnitScale},
	},
}

// compileRuntimeProgram: ordered runtime metadata operations from a profile.
func compileRuntimeProgram(profile ArchitectureProfile) []metadataOp {
	var program []metadataOp
	switch profile.Validation.Hybrid {
	case hybridValidationAlternatingShortConvolution, hybridValidationAlternatingShortConvolutionExperts:
		program = append(program, lfm2RuntimeProgram...)
	case hybridValidationSelectedSoftmaxExperts:
		program = append(program, opReqU32.at("attention.sliding_window", func(spec *Spec) *uint32 { return &spec.SlidingWindow }))
	}
	program = append(program, runtimeAttentionPrograms[profile.Validation.Attention]...)
	if profile.Attention == attentionLatent || profile.Attention == AttentionSparseLatent {
		if profile.Validation.MLA == mlaValidationScaledLatent {
			program = append(program, opReqU32.at("attention.q_lora_rank", func(spec *Spec) *uint32 { return &spec.QLoRARank }))
		}
		if profile.Has(architectureLatentKVLayout) {
			qRank := opReqU32
			if profile.Validation.QLoRARankOptional {
				qRank = opZeroU32
			}
			program = append(program, qRank.at("attention.q_lora_rank", func(spec *Spec) *uint32 { return &spec.QLoRARank }))
		}
		program = append(program,
			opReqU32.at("attention.kv_lora_rank", func(spec *Spec) *uint32 { return &spec.KVLoRARank }),
			ropeDimensionRequired,
		)
		if profile.Has(architectureLatentKVLayout) {
			program = append(program,
				leadingDenseOptional,
				opReqU32.at("expert_shared_count", func(spec *Spec) *uint32 { return &spec.SharedExpertCount }),
				metadataOp{kind: metadataOpSharedFeedForwardScaleChecked},
				metadataOp{kind: metadataOpLatentRuntimeDefaults},
			)
		}
	}
	if profile.Attention == AttentionSparseLatent {
		program = append(program,
			sectionsOptional,
			opReqU32.at("attention.indexer.head_count", func(spec *Spec) *uint32 { return &spec.IndexerHeadCount }),
			opReqU32.at("attention.indexer.key_length", func(spec *Spec) *uint32 { return &spec.IndexerKeyLength }),
			opReqU32.at("attention.indexer.top_k", func(spec *Spec) *uint32 { return &spec.IndexerTopK }),
			metadataOp{kind: metadataOpIndexerLayers},
		)
	}
	if profile.LayerTopology == layerTopologyGatedHyper {
		program = append(program,
			opReqU32.at("hyper_connection.count", func(spec *Spec) *uint32 { return &spec.HyperConnectionCount }),
			opReqU32.at("hyper_connection.low_rank", func(spec *Spec) *uint32 { return &spec.HyperConnectionRank }),
			opReqU32.at("attention.indexer.head_count", func(spec *Spec) *uint32 { return &spec.IndexerHeadCount }),
			opReqU32.at("attention.indexer.key_length", func(spec *Spec) *uint32 { return &spec.IndexerKeyLength }),
			opReqU32.at("attention.indexer.top_k", func(spec *Spec) *uint32 { return &spec.IndexerTopK }),
			metadataOp{kind: metadataOpCompressRatios},
		)
	}
	if profile.Validation.MLA == mlaValidationCompressedHyper {
		program = append(program,
			opReqU32.at("attention.q_lora_rank", func(spec *Spec) *uint32 { return &spec.QLoRARank }),
			ropeDimensionRequired,
			opReqU32.at("attention.sliding_window", func(spec *Spec) *uint32 { return &spec.SlidingWindow }),
			opReqU32.at("attention.indexer.head_count", func(spec *Spec) *uint32 { return &spec.IndexerHeadCount }),
			opReqU32.at("attention.indexer.key_length", func(spec *Spec) *uint32 { return &spec.IndexerKeyLength }),
			opReqU32.at("attention.indexer.top_k", func(spec *Spec) *uint32 { return &spec.IndexerTopK }),
			opReqU32.at("attention.output_group_count", func(spec *Spec) *uint32 { return &spec.AttentionOutputGroups }),
			opReqU32.at("attention.output_lora_rank", func(spec *Spec) *uint32 { return &spec.AttentionOutputRank }),
			opReqU32.at("hyper_connection.count", func(spec *Spec) *uint32 { return &spec.HyperConnectionCount }),
			opReqU32.at("hyper_connection.sinkhorn_iterations", func(spec *Spec) *uint32 { return &spec.HyperSinkhornIters }),
			opReqU32.at("hash_layer_count", func(spec *Spec) *uint32 { return &spec.HashLayerCount }),
			opReqU32.at("expert_count", func(spec *Spec) *uint32 { return &spec.ExpertCount }),
			opReqU32.at("expert_used_count", func(spec *Spec) *uint32 { return &spec.ExpertUsedCount }),
			expertFeedForwardRequired,
			opReqU32.at("expert_shared_count", func(spec *Spec) *uint32 { return &spec.SharedExpertCount }),
			expertGatingRequired,
			opReqF32.at("attention.compress_rope_freq_base", func(spec *Spec) *float32 { return &spec.CompressRopeBase }),
			opReqF32.at("hyper_connection.epsilon", func(spec *Spec) *float32 { return &spec.HyperConnectionEps }),
			opReqF32.at("expert_weights_scale", func(spec *Spec) *float32 { return &spec.ExpertWeightsScale }),
			opReqBool.at("expert_weights_norm", func(spec *Spec) *bool { return &spec.ExpertWeightsNorm }),
			metadataOp{kind: metadataOpCompressRatios},
			metadataOp{kind: metadataOpLayerClampPair},
			metadataOp{kind: metadataOpSharedFeedForwardScaleChecked},
		)
	}
	if profile.Has(architectureLongRoPE) {
		program = append(program, metadataOp{kind: metadataOpLongRoPE})
	}
	if profile.Validation.Hybrid == hybridValidationOptionalExperts ||
		profile.Validation.Hybrid == hybridValidationExtendedRotary && profile.Validation.MLA == mlaValidationNone {
		program = append(program, metadataOp{kind: metadataOpYaRNAttentionFactor})
	}
	if profile.Validation.encoderOneOf(
		encoderValidationTokenTypesMatchingHeads,
		encoderValidationTokenTypesALiBi,
		encoderValidationRotaryOptionalExperts,
		encoderValidationRotary,
		encoderValidationRotaryPeriodicExperts,
	) {
		read := opReqU32.at("tokenizer.ggml.token_type_count", func(spec *Spec) *uint32 { return &spec.TokenTypeCount })
		read.absolute = true
		program = append(program, read)
	}
	return append(program, metadataOp{kind: metadataOpVocabulary})
}

// compileArchitectureCoreProgram: ordered core metadata operations from a profile.
func compileArchitectureCoreProgram(profile ArchitectureProfile) []metadataOp {
	validation := profile.Validation
	var program []metadataOp
	switch {
	case validation.Attention == attentionValidationRequiredSlidingRotaryExperts:
		program = append(program, metadataOp{kind: metadataOpEpsilonEither})
	case profile.Normalization == normalizationLayer,
		profile.Normalization == NormalizationUnweightedLayer,
		profile.Normalization == normalizationWeightOnlyLayer:
		program = append(program, opReqF32.at("attention.layer_norm_epsilon", func(spec *Spec) *float32 { return &spec.LayerNormEpsilon }))
	default:
		program = append(program, opReqF32.at("attention.layer_norm_rms_epsilon", func(spec *Spec) *float32 { return &spec.RMSNormEpsilon }))
	}
	program = append(program,
		opZeroF32.at("final_logit_softcapping", func(spec *Spec) *float32 { return &spec.FinalLogitSoftcap }),
		opZeroF32.at("attn_logit_softcapping", func(spec *Spec) *float32 { return &spec.AttentionSoftcap }),
	)
	if profile.readsMetadata(metadataReadJaisScale) {
		program = append(program, metadataOp{kind: metadataOpInverseKeyScale})
	}
	program = append(program, opKeepF32.at("attention.scale", func(spec *Spec) *float32 { return &spec.AttentionScale }), metadataOp{kind: metadataOpDefaults})
	program = append(program, coreAttentionPrograms[validation.Attention]...)
	if profile.LayerTopology == layerTopologyLoop {
		program = append(program, ssmProgram(true)...)
	}
	for _, entry := range coreFlagPrograms {
		if profile.readsMetadata(entry.flag) {
			program = append(program, entry.program...)
		}
	}
	if profile.readsMetadata(metadataReadBaichuanBlocks) {
		program = append(program, metadataOp{kind: metadataOpBlockCountVariant})
	}
	if profile.Forward.Session == ForwardSessionEncoderDecoder || profile.Forward.Operation == ForwardOperationEncoder {
		program = append(program, opReqU32.at("attention.relative_buckets_count", func(spec *Spec) *uint32 { return &spec.RelativeBuckets }))
		if profile.Forward.Session == ForwardSessionEncoderDecoder {
			program = append(program, metadataOp{kind: metadataOpDecoderMetadata})
		}
	}
	if profile.MetadataDefaults.NoRopeLayerStep > tensor.FirstOffset {
		program = append(program, setU32(func(spec *Spec) *uint32 { return &spec.NoRopeLayerStep }, profile.MetadataDefaults.NoRopeLayerStep))
	}
	program = append(program, coreRecurrentPrograms()[validation.Recurrent]...)
	program = append(program, coreHybridPrograms()[validation.Hybrid]...)
	if validation.hybridOneOf(
		hybridValidationAlternatingGatedDelta,
		hybridValidationAlternatingGatedDeltaHybrid,
		hybridValidationAlternatingGatedDeltaExperts,
	) {
		program = append(program, metadataOp{kind: metadataOpRecurrentLayers})
	}
	if validation.Hybrid == hybridValidationRequiredExpertFeedForward ||
		validation.Attention == attentionValidationPerLayerSlidingAttention {
		program = append(program, metadataOp{kind: metadataOpSlidingSchedule, slide: slidingOptionalMixed})
	}
	return append(program, coreMLAPrograms[validation.MLA]...)
}

// compileExpertProgram: ordered expert metadata operations from a profile.
func compileExpertProgram(profile ArchitectureProfile) []metadataOp {
	validation := profile.Validation
	program := append([]metadataOp(nil), expertHybridPrograms()[validation.Hybrid]...)
	program = append(program, expertAttentionPrograms[validation.Attention]...)
	if validation.Encoder == encoderValidationRotaryPeriodicExperts {
		program = append(program, opReqU32.at("moe_every_n_layers", func(spec *Spec) *uint32 { return &spec.MoELayerStep }))
	}
	if validation.Hybrid == hybridValidationCompressedHyperDraft {
		program = append(program,
			expertFeedForwardRequired,
			sharedWidthOptional,
			leadingDenseOptional,
			setU32(func(spec *Spec) *uint32 { return &spec.MoELayerStep }, profile.MetadataDefaults.MoELayerStep),
			opKeepU32.at("moe_every_n_layers", func(spec *Spec) *uint32 { return &spec.MoELayerStep }),
			setU32(func(spec *Spec) *uint32 { return &spec.ExpertGatingFunc }, expertGatingSigmoid),
			opNonzeroU32.at("expert_gating_func", func(spec *Spec) *uint32 { return &spec.ExpertGatingFunc }),
			expertNormOptional,
		)
	}
	return program
}

func runMetadataRead[T any](
	values map[string]gguf.Value, key string, valueType gguf.ValueType,
	mode metadataReadMode, destination *T,
) error {
	switch mode {
	case metadataReadRequired:
		value, err := required[T](values, key, valueType)
		if err != nil {
			return err
		}
		*destination = value
	case metadataReadAssignZero:
		*destination, _ = optional[T](values, key, valueType)
	default:
		if value, ok := optional[T](values, key, valueType); ok {
			*destination = value
		}
	}
	return nil
}

func (m specMetadata) readSectionsOp(spec *Spec, op metadataOp) error {
	key := m.prefix + op.key
	var sections []int32
	var err error
	if op.mode == metadataReadRequired {
		sections, err = requiredArray[int32](m.values, key, gguf.ValueTypeInt32)
	} else {
		var present bool
		sections, present, err = optionalArray[int32](m.values, key, gguf.ValueTypeInt32)
		if err == nil && !present {
			return nil
		}
	}
	if err != nil {
		return err
	}
	if len(sections) != len(spec.RopeSections) {
		return fmt.Errorf("metadata %q has %d values, need %d", key, len(sections), len(spec.RopeSections))
	}
	copy(spec.RopeSections[:], sections)
	return nil
}

func (m specMetadata) readSlidingLayers(spec *Spec, state specReadState, required, compatible bool) error {
	key := m.prefix + "attention.sliding_window_pattern"
	if value, ok := optional[uint32](m.values, key, gguf.ValueTypeUint32); ok {
		spec.SlidingPattern = value
		return nil
	}
	var layers []bool
	var present bool
	var err error
	if compatible {
		layers, err = requiredLayerBoolCompatible(m.values, key, state.declaredBlockCount)
		present = err == nil
	} else {
		layers, present, err = optionalArray[bool](m.values, key, gguf.ValueTypeBool)
	}
	if err != nil {
		return err
	}
	if !present {
		if required {
			return fmt.Errorf("required metadata %q is missing", key)
		}
		return nil
	}
	if !compatible && len(layers) != int(spec.BlockCount) {
		return fmt.Errorf("metadata %q has %d values, need %d", key, len(layers), spec.BlockCount)
	}
	if compatible && len(layers) > int(spec.BlockCount) {
		layers = layers[:spec.BlockCount]
	}
	spec.SlidingLayers = slices.Clone(layers)
	return nil
}

func (m specMetadata) readSlidingSchedule(spec *Spec, state specReadState, policy slidingMetadataPolicy) error {
	key := m.prefix + "attention.sliding_window"
	requiredWindow := policy == slidingRequiredMixed || policy == slidingRequiredCompatible || policy == slidingDefaultMixed
	window, present := optional[uint32](m.values, key, gguf.ValueTypeUint32)
	if requiredWindow && !present {
		return fmt.Errorf("required metadata %q is missing", key)
	}
	if present && (policy != slidingTargetLayer && policy != slidingDualExpert || window > tensor.FirstOffset) {
		spec.SlidingWindow = window
	}
	switch policy {
	case slidingTargetLayer:
		if !present || window == tensor.FirstOffset {
			return nil
		}
		spec.RopeFrequencySWA = spec.RopeFrequencyBase
		return m.readSlidingLayers(spec, state, false, false)
	case slidingRequiredMixed:
		if err := m.readSlidingLayers(spec, state, true, true); err != nil {
			return err
		}
		if value, ok := optional[float32](m.values, m.prefix+"attention.value_scale", gguf.ValueTypeFloat32); ok && value != tensor.UnitScale {
			spec.AttentionValueScale = value
		}
	case slidingRequiredCompatible:
		layers, err := requiredLayerBoolCompatible(m.values, m.prefix+"attention.sliding_window_pattern", state.declaredBlockCount)
		if err != nil {
			return err
		}
		spec.SlidingLayers = layers
	case slidingSharedKV:
		if spec.SlidingWindow > tensor.FirstOffset {
			if value, ok := optional[uint32](m.values, m.prefix+"attention.sliding_window_pattern", gguf.ValueTypeUint32); ok {
				spec.SlidingPattern = value
			}
			spec.NoRopeLayerStep = spec.SlidingPattern
		}
	case slidingDefaultMixed:
		spec.SlidingPattern = m.profile.MetadataDefaults.SlidingPattern
		return m.readSlidingLayers(spec, state, false, false)
	case slidingOptionalMixed:
		if spec.SlidingWindow > tensor.FirstOffset {
			return m.readSlidingLayers(spec, state, false, false)
		}
	case slidingDualExpert:
		spec.NoRopeLayerStep = spec.BlockCount
		if present && window > tensor.FirstOffset {
			spec.SlidingWindow = window
			spec.NoRopeLayerStep = spec.SlidingPattern
		}
	case slidingRuntimeOptional, slidingRuntimeDual, slidingRuntimeRotary, slidingRuntimeRotaryExperts:
		if spec.SlidingWindow == tensor.FirstOffset {
			return nil
		}
		patternKey := m.prefix + "attention.sliding_window_pattern"
		if policy == slidingRuntimeDual {
			layers, err := requiredLayerBoolCompatible(m.values, patternKey, spec.BlockCount)
			if err != nil {
				return err
			}
			spec.SlidingLayers = layers
		}
		if value, ok := optional[uint32](m.values, patternKey, gguf.ValueTypeUint32); ok {
			spec.SlidingPattern = value
		}
		if policy == slidingRuntimeRotary || policy == slidingRuntimeRotaryExperts {
			if value, ok := m.values[patternKey]; ok && value.Type == gguf.ValueTypeArray {
				layers, err := requiredLayerBoolCompatible(m.values, patternKey, spec.BlockCount)
				if err != nil {
					return err
				}
				spec.SlidingLayers = layers
			}
		}
		if policy == slidingRuntimeRotary && len(spec.SlidingLayers) == tensor.FirstOffset {
			spec.NoRopeLayerStep = spec.SlidingPattern
		}
	}
	return nil
}

func (m specMetadata) readVocabulary(spec *Spec) error {
	spec.VocabularySize, _ = optional[uint32](m.values, m.prefix+"vocab_size", gguf.ValueTypeUint32)
	if tokens, ok := m.values["tokenizer.ggml.tokens"]; ok && spec.VocabularySize == tensor.FirstOffset {
		if tokens.Type != gguf.ValueTypeArray || tokens.ArrayType != gguf.ValueTypeString {
			return errors.New(`metadata "tokenizer.ggml.tokens" must be a string array`)
		}
		if tokens.Count() > int(math.MaxUint32) {
			return errors.New("tokenizer vocabulary exceeds uint32")
		}
		spec.VocabularySize = uint32(tokens.Count())
	}
	return nil
}

func (m specMetadata) readIndexerLayers(spec *Spec) error {
	spec.IndexerFullLayers = make([]bool, spec.BlockCount)
	for index := range spec.IndexerFullLayers {
		spec.IndexerFullLayers[index] = m.profile.Cadence.fullIndexer(spec.ContextLength, uint32(index))
	}
	key := m.prefix + "attention.indexer.types"
	if value, present := m.values[key]; present && value.Type == gguf.ValueTypeUint32 {
		typeValue, valid := value.Data.(uint32)
		if !valid || typeValue > tensor.SingletonExtent {
			return fmt.Errorf("metadata %q must be 0 or 1", key)
		}
		for index := range spec.IndexerFullLayers {
			spec.IndexerFullLayers[index] = typeValue == tensor.SingletonExtent
		}
		return nil
	}
	types, ok, err := optionalArray[uint32](m.values, key, gguf.ValueTypeUint32)
	if err != nil || !ok {
		return err
	}
	if len(types) != int(spec.BlockCount) {
		return fmt.Errorf("metadata %q has %d values, need %d", key, len(types), spec.BlockCount)
	}
	for index, typeValue := range types {
		if typeValue > tensor.SingletonExtent {
			return fmt.Errorf("metadata %q value %d is not 0 or 1", key, typeValue)
		}
		spec.IndexerFullLayers[index] = typeValue == tensor.SingletonExtent
	}
	return nil
}

func (m specMetadata) readHiddenActivation(spec *Spec) error {
	value := optionalOr(m.values, m.prefix+"hidden_activation", gguf.ValueTypeString, "geglu")
	switch value {
	case "gelu", "geglu":
		spec.HiddenActivation = "geglu"
	case "silu", "swish", "swiglu":
		spec.HiddenActivation = "swiglu"
	case "reglu":
		spec.HiddenActivation = "reglu"
	default:
		return fmt.Errorf("ModernBERT hidden activation %q is unsupported", value)
	}
	return nil
}

func (m specMetadata) readRecurrentLayers(spec *Spec, state specReadState) error {
	spec.FullAttentionInterval = m.profile.MetadataDefaults.uint(
		m.values, m.prefix, "full_attention_interval", m.profile.MetadataDefaults.FullAttentionInterval,
	)
	recurrent, ok, err := optionalArray[bool](m.values, m.prefix+"attention.recurrent_layers", gguf.ValueTypeBool)
	if err != nil || !ok {
		return err
	}
	if len(recurrent) != int(spec.BlockCount) && len(recurrent) != int(state.declaredBlockCount) {
		return fmt.Errorf(
			"metadata %q has %d values, need %d or %d",
			m.prefix+"attention.recurrent_layers", len(recurrent), spec.BlockCount, state.declaredBlockCount,
		)
	}
	spec.RecurrentLayers = slices.Clone(recurrent[:spec.BlockCount])
	return nil
}

// runMetadataProgram: neutral executor for compiled metadata operations.
func (m specMetadata) runMetadataProgram(spec Spec, state specReadState, program []metadataOp) (Spec, error) {
	values, prefix := m.values, m.prefix
	for _, op := range program {
		var err error
		switch op.kind {
		case metadataOpUint32:
			destination := op.u32(&spec)
			key := prefix + op.key
			if op.absolute {
				key = op.key
			}
			if op.mode == metadataReadKeepNonZero {
				if value, ok := optional[uint32](values, key, gguf.ValueTypeUint32); ok && value != tensor.FirstOffset {
					*destination = value
				}
			} else {
				err = runMetadataRead(values, key, gguf.ValueTypeUint32, op.mode, destination)
			}
		case metadataOpFloat32:
			err = runMetadataRead(values, prefix+op.key, gguf.ValueTypeFloat32, op.mode, op.f32(&spec))
		case metadataOpBool:
			err = runMetadataRead(values, prefix+op.key, gguf.ValueTypeBool, op.mode, op.boolean(&spec))
		case metadataOpSetUint32:
			*op.u32(&spec) = op.value
		case metadataOpSetBool:
			*op.boolean(&spec) = op.flag
		case metadataOpDefaults:
			m.profile.MetadataDefaults.read(values, prefix, &spec)
		case metadataOpInverseKeyScale:
			spec.AttentionScale = tensor.UnitScale / float32(spec.KeyLength)
		case metadataOpEpsilonEither:
			if value, ok := optional[float32](values, prefix+"attention.layer_norm_rms_epsilon", gguf.ValueTypeFloat32); ok {
				spec.RMSNormEpsilon = value
				spec.profile.Normalization = NormalizationRMS
			} else if value, ok := optional[float32](values, prefix+"attention.layer_norm_epsilon", gguf.ValueTypeFloat32); ok {
				spec.LayerNormEpsilon = value
			} else {
				err = errors.New("Cohere2-MoE norm epsilon is missing")
			}
		case metadataOpRopeSections:
			err = m.readSectionsOp(&spec, op)
		case metadataOpSlidingPatternType:
			if pattern, ok := values[prefix+op.key]; ok && pattern.Type != gguf.ValueTypeUint32 &&
				(pattern.Type != gguf.ValueTypeArray || pattern.ArrayType != gguf.ValueTypeBool) {
				err = errors.New("Cohere2 sliding attention pattern has an invalid type")
			}
		case metadataOpHalveFeedForward:
			if spec.FeedForwardLength == tensor.FirstOffset || spec.FeedForwardLength%tensor.PairedExtent != tensor.FirstOffset {
				err = errors.New("Qwen feed-forward length must be positive and even")
			} else {
				spec.FeedForwardLength /= tensor.PairedExtent
			}
		case metadataOpExpertFeedForwardFromModel:
			if !op.flag || spec.ExpertFeedForward == tensor.FirstOffset {
				spec.ExpertFeedForward = spec.FeedForwardLength
			}
		case metadataOpExpertFeedForwardOptionalModel:
			if value, ok := optional[uint32](values, prefix+"expert_feed_forward_length", gguf.ValueTypeUint32); ok {
				spec.ExpertFeedForward = value
			} else {
				spec.ExpertFeedForward = spec.FeedForwardLength
			}
		case metadataOpSharedFeedForwardFromModel:
			spec.SharedExpertFF = spec.FeedForwardLength
		case metadataOpSharedFeedForwardFromExpert:
			spec.SharedExpertFF = spec.ExpertFeedForward
		case metadataOpSharedFeedForwardScale:
			spec.SharedExpertFF *= spec.SharedExpertCount
		case metadataOpSharedFeedForwardPolicy:
			spec.SharedExpertFF, err = m.profile.MetadataDefaults.readSharedExpertFeedForward(values, prefix, spec)
		case metadataOpKeyedDeltaDimensions:
			spec.SSMInnerSize = spec.HeadCount * spec.KDAHeadDim
			spec.SSMStateSize = spec.KDAHeadDim
			spec.SSMTimeStepRank = spec.HeadCount
			spec.SSMGroupCount = spec.HeadCount
		case metadataOpSlidingSchedule:
			err = m.readSlidingSchedule(&spec, state, op.slide)
		case metadataOpAttentionScaleFromValueWidth:
			spec.AttentionScale = hostmath.InvSqrt32(uint64(spec.ValueLength))
		case metadataOpHiddenActivation:
			err = m.readHiddenActivation(&spec)
		case metadataOpLayerFloat32:
			*op.f32s(&spec), err = requiredLayerFloat32(
				values, prefix+op.key, spec.BlockCount,
			)
		case metadataOpDecoderMetadata:
			spec.DecoderBlockCount = m.profile.MetadataDefaults.uint(
				values, prefix, "decoder_block_count", spec.BlockCount,
			)
			spec.DecoderStartTokenID, _ = optional[uint32](values, prefix+"decoder_start_token_id", gguf.ValueTypeUint32)
		case metadataOpRecurrentLayers:
			err = m.readRecurrentLayers(&spec, state)
		case metadataOpRotaryAlpha:
			if alpha, ok := optional[float32](values, prefix+"rope.scaling.alpha", gguf.ValueTypeFloat32); ok && alpha != tensor.FirstOffset {
				if alpha < tensor.FirstOffset || spec.KeyLength <= tensor.PairedExtent || !finite(alpha) {
					err = errors.New("Hunyuan-Dense XDRoPE alpha is invalid")
				} else {
					exponent := float64(spec.KeyLength) / float64(spec.KeyLength-tensor.PairedExtent)
					spec.RopeFrequencyBase *= float32(math.Pow(float64(alpha), exponent))
				}
			}
		case metadataOpBlockCountVariant:
			validation := m.profile.Validation
			if spec.BlockCount != validation.RequiredBlockCount && spec.BlockCount != validation.AlternateBlockCount {
				err = fmt.Errorf(
					"metadata block count must select profile variant %d or %d",
					validation.RequiredBlockCount, validation.AlternateBlockCount,
				)
			}
		case metadataOpSetFloat32:
			*op.f32(&spec) = op.floatValue
		case metadataOpCopyUint32:
			*op.u32(&spec) = *op.sourceU32(&spec)
		case metadataOpLongRoPE:
			if spec.RopeScalingType == ropeScalingLongRoPE {
				spec.RopeDimensionCount = spec.KeyLength
				spec.OriginalContextLength = optionalOr(
					values, prefix+"rope.scaling.original_context_length", gguf.ValueTypeUint32, spec.ContextLength,
				)
				spec.RopeAttentionFactor = optionalOr(
					values, prefix+"rope.scaling.attn_factor", gguf.ValueTypeFloat32, tensor.UnitScale,
				)
			}
		case metadataOpYaRNAttentionFactor:
			if spec.RopeScalingType == ropeScalingYaRN {
				spec.YaRNAttentionFactor = optionalOr(
					values, prefix+"rope.scaling.attn_factor", gguf.ValueTypeFloat32, tensor.UnitScale,
				)
			}
		case metadataOpVocabulary:
			err = m.readVocabulary(&spec)
		case metadataOpSharedFeedForwardScaleChecked:
			if spec.ExpertFeedForward > tensor.FirstOffset && spec.SharedExpertCount > math.MaxUint32/spec.ExpertFeedForward {
				err = errors.New("shared expert feed-forward extent overflows")
			} else {
				spec.SharedExpertFF = spec.ExpertFeedForward * spec.SharedExpertCount
			}
		case metadataOpLatentRuntimeDefaults:
			if value, ok := optional[float32](values, prefix+"rope.scaling.yarn_log_multiplier", gguf.ValueTypeFloat32); ok {
				spec.RopeYaRNLogMultiplier = value / yarnLogFactorStep
			}
			if spec.RopeScalingType == ropeScalingYaRN && positiveFinite(spec.RopeScalingFactor) {
				raw := optionalOr(values, prefix+"rope.scaling.attn_factor", gguf.ValueTypeFloat32, tensor.UnitScale)
				spec.YaRNAttentionFactor = raw /
					(tensor.UnitScale + yarnLogFactorStep*float32(math.Log(float64(spec.RopeScalingFactor))))
			}
			spec.AttentionTempScale, _ = optional[float32](values, prefix+"attention.temperature_scale", gguf.ValueTypeFloat32)
			spec.AttentionTempFloor, _ = optional[uint32](values, prefix+"attention.temperature_length", gguf.ValueTypeUint32)
		case metadataOpIndexerLayers:
			err = m.readIndexerLayers(&spec)
		case metadataOpCompressRatios:
			if m.profile.LayerTopology == layerTopologyGatedHyper {
				// The schedule covers every declared block, an embedded draft layer's too (Qwen4's blk.40); the trunk keeps its own.
				spec.CompressRatios, err = requiredLayerUint32Compatible(values, prefix+"attention.compress_ratios", spec.BlockCount+spec.NextNPredictLayers)
				spec.CompressRatios = spec.CompressRatios[:min(len(spec.CompressRatios), int(spec.BlockCount))]
				break
			}
			spec.CompressRatios, err = requiredArray[uint32](values, prefix+"attention.compress_ratios", gguf.ValueTypeUint32)
			if err == nil && len(spec.CompressRatios) < int(spec.BlockCount) {
				err = errors.New("compression schedule is shorter than block count")
			} else if err == nil {
				spec.CompressRatios = spec.CompressRatios[:spec.BlockCount]
			}
		case metadataOpLayerClampPair:
			spec.LayerSwiGLUClamp, err = optionalLayerFloat32(values, prefix+"swiglu_clamp_exp", spec.BlockCount)
			if err == nil && len(spec.LayerSwiGLUClamp) == tensor.FirstOffset {
				err = errors.New("expert SwiGLU clamp is missing")
			}
			if err == nil {
				spec.LayerSharedSwiGLUClamp, err = optionalLayerFloat32(values, prefix+"swiglu_clamp_shexp", spec.BlockCount)
			}
			if err == nil && len(spec.LayerSharedSwiGLUClamp) == tensor.FirstOffset {
				spec.LayerSharedSwiGLUClamp = slices.Clone(spec.LayerSwiGLUClamp)
			}
		}
		if err != nil {
			return Spec{}, err
		}
	}
	return spec, nil
}

func (m specMetadata) readProfileMetadata(spec *Spec) error {
	values, prefix := m.values, m.prefix
	validation := m.profile.Validation
	defaults := m.profile.MetadataDefaults
	var err error
	switch {
	case m.profile.Forward.Session == ForwardSessionPairedProjection:
		if spec.TargetHiddenSize, err = required[uint32](values, prefix+"embedding_length_out", gguf.ValueTypeUint32); err != nil {
			return err
		}
		nextN, nextErr := required[uint32](values, prefix+"nextn_predict_layers", gguf.ValueTypeUint32)
		if nextErr != nil {
			return nextErr
		}
		if nextN != spec.BlockCount {
			return errors.New("paired-projection layer count must match block count")
		}
	case validation.Attention == attentionValidationSharedKVAlternatingState:
		spec.AltUpCount = defaults.AlternateStateCount
		spec.LaurelRank = defaults.LowRankResidualWidth
		spec.EmbeddingPerLayer = defaults.PerLayerEmbeddingWidth
		spec.KVFromStart = defaults.SharedKVStartLayer
		spec.SparseLayerCount = defaults.SparseLayerCount
		spec.SparsityStdMultiplier = defaults.SparsityStdMultiplier
		if spec.BlockCount >= spec.KVFromStart {
			spec.SharedKVLayers = spec.BlockCount - spec.KVFromStart
		}
	case m.profile.Forward.Operation == ForwardOperationAudioTokens:
		spec.OutputEmbeddingLength = spec.EmbeddingLength
		if err = readRequiredMetadataFields(
			values, prefix, gguf.ValueTypeUint32,
			metadataDestination("features_length", &spec.EmbeddingLength),
			metadataDestination("posnet.embedding_length", &spec.PosNetEmbeddingLength),
			metadataDestination("posnet.block_count", &spec.PosNetBlockCount),
			metadataDestination("convnext.embedding_length", &spec.ConvNextEmbeddingLength),
			metadataDestination("convnext.block_count", &spec.ConvNextBlockCount),
		); err != nil {
			return err
		}
	case validation.Recurrent == recurrentValidationTargetLayerBlock:
		if spec.TargetLayers, err = requiredArray[int32](values, prefix+"target_layers", gguf.ValueTypeInt32); err != nil {
			return err
		}
		spec.DFlashBlockSize = optionalOr(
			values, prefix+"block_size", gguf.ValueTypeUint32, defaults.DraftBlockSize,
		)
	case validation.Recurrent == recurrentValidationSingleBlockTarget:
		if spec.TargetLayers, err = requiredArray[int32](values, prefix+"target_layers", gguf.ValueTypeInt32); err != nil {
			return err
		}
		if spec.TargetHiddenSize, err = required[uint32](values, prefix+"target_hidden_size", gguf.ValueTypeUint32); err != nil {
			return err
		}
		spec.NormBeforeResidual, _ = optional[bool](values, prefix+"norm_before_residual", gguf.ValueTypeBool)
	}
	return nil
}
