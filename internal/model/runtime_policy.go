package model

import (
	"cmp"

	"overgo/internal/hostmath"
	"overgo/internal/tensor"
)

// EmbeddingScalePolicy: default input scaling.
type EmbeddingScalePolicy uint8

const (
	embeddingScaleIdentity EmbeddingScalePolicy = iota
	embeddingScaleSqrtWidth
)

// LogitScalePolicy: metadata scale direction.
type LogitScalePolicy uint8

const (
	logitScaleReciprocal LogitScalePolicy = iota
	logitScaleDirect
)

// NormalizationPlacementPolicy: block normalization placement.
type NormalizationPlacementPolicy uint8

const (
	normalizationPlacementCapabilities NormalizationPlacementPolicy = iota
	normalizationPlacementPostOnly
)

// NormalizationBiasPolicy: affine bias selection.
type NormalizationBiasPolicy uint8

const (
	normalizationBiasAutomatic NormalizationBiasPolicy = iota
	normalizationBiasNever
	normalizationBiasAlways
)

// runtimePolicy: scalar and normalization runtime decisions.
type runtimePolicy struct {
	// llama.cpp b13584, src/models/muse-glimmer.cpp lines 64 and 70.
	EmbeddingRMS    bool    `json:",omitempty"`
	PostNormEpsilon float32 `json:",omitempty"`
	// MMQ pairs quantized prompt products with their normalization, rotary and attention arithmetic.
	MMQ                     bool `json:",omitempty"`
	EmbeddingScale          EmbeddingScalePolicy
	LogitScale              LogitScalePolicy
	NormalizationPlacement  NormalizationPlacementPolicy
	NormalizationBias       NormalizationBiasPolicy
	Recurrent               recurrentRuntimePolicy
	ActivationResidualScale float32
	// PromptTensorCores admits the architecture's dense causal attention to the tensor-core prompt kernel, whose FP16
	// products split each operand into its rounding and the remainder, for an architecture whose held-out quality held
	// with it (internal/evaluation TestPromptTensorCoresHoldHeldOut); off, the F32 paths, as for every architecture after
	// gemma-4-12B-it-fp8's BBH fell under the kernel's single rounding. Omitted when off, so a profile document written
	// before it encodes as it was written.
	PromptTensorCores bool `json:",omitempty"`
}

// recurrentRuntimePolicy: recurrent scalar contract.
type recurrentRuntimePolicy struct {
	HeadNormEpsilon       float32
	KeyNormEpsilon        float32
	PeriodicResidualScale float32
	TokenShiftCount       uint32
	InnerWidthMultiplier  uint32
}

func (p recurrentRuntimePolicy) validInnerWidth(spec Spec) bool {
	return p.InnerWidthMultiplier == tensor.FirstOffset ||
		uint64(spec.SSMInnerSize) == uint64(p.InnerWidthMultiplier)*uint64(spec.EmbeddingLength)
}

func (p runtimePolicy) inputEmbeddingScale(spec Spec) float32 {
	if positiveFinite(spec.EmbeddingScale) {
		return spec.EmbeddingScale
	}
	if p.EmbeddingScale == embeddingScaleSqrtWidth {
		return hostmath.Sqrt32(uint64(spec.EmbeddingLength))
	}
	return tensor.UnitScale
}

func (p runtimePolicy) outputLogitMultiplier(spec Spec) float32 {
	if !positiveFinite(spec.LogitScale) {
		return tensor.UnitScale
	}
	if p.LogitScale == logitScaleDirect {
		return spec.LogitScale
	}
	return tensor.UnitScale / spec.LogitScale
}

func (s Spec) resolvedAttentionScale(keyLength uint64) float32 {
	if positiveFinite(s.AttentionScale) {
		return s.AttentionScale
	}
	return hostmath.InvSqrt32(keyLength)
}

func (p runtimePolicy) normalizationPlan(spec Spec, profile ArchitectureProfile) normalizationPlan {
	operation := profile.Normalization
	pre := !profile.Has(architecturePostOnlyNorm)
	post := profile.Has(architecturePostNorm)
	if p.NormalizationPlacement == normalizationPlacementPostOnly {
		pre, post = false, true
	}
	bias := operation == normalizationLayer
	epsilon := spec.RMSNormEpsilon
	if operation == normalizationLayer || operation == NormalizationUnweightedLayer || operation == normalizationWeightOnlyLayer {
		epsilon = spec.LayerNormEpsilon
	}
	switch p.NormalizationBias {
	case normalizationBiasNever:
		bias = false
	case normalizationBiasAlways:
		bias = true
	}
	return normalizationPlan{
		Arithmetic:   spec.Arithmetic,
		EmbeddingRMS: p.EmbeddingRMS || operation == NormalizationUnweightedRMS,
		PostEpsilon:  cmp.Or(p.PostNormEpsilon, spec.RMSNormEpsilon),
		Operation:    operation, PreAttention: pre, PreFeedForward: pre,
		PostAttention: post, PostFeedForward: post, Bias: bias,
		RMSBias:        profile.DenseWeights.RMSNormBias,
		Epsilon:        epsilon,
		PostNormLayout: profile.PostNormLayout, FeedForwardLayout: profile.FFNNormLayout,
	}
}
