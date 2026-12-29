package tensor

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"overgo/internal/tensor/dtype"
)

// UnitFrequencyScale: unscaled rotary positions.
const UnitFrequencyScale = float32(1)

type ropeOptions struct {
	mmq                           bool
	nativeBF16                    bool
	operation                     Op
	name                          string
	positions                     []uint32
	frequencyFactors              *Tensor
	rotaryDimensions              uint32
	frequencyBase, frequencyScale float32
	yarn                          bool
	originalContext               uint32
	extFactor, attentionFactor    float32
	betaFast, betaSlow            float32
	reverse                       bool
}

// RoPELayout: rotary channel pairing.
type RoPELayout uint8

const (
	RoPELayoutNormal RoPELayout = iota
	RoPELayoutNeoX
)

// RoPEOptions defines rotary coordinates and channel pairing.
type RoPEOptions struct {
	// MMQNormal uses the image tower's rounded frequency step for adjacent
	// pairs. Text with adjacent pairs computes each frequency directly.
	MMQNormal bool
	// NativeBF16 selects unscaled native split-half BF16 arithmetic.
	NativeBF16     bool
	Layout         RoPELayout
	Positions      []uint32
	MultiPositions *[MaxDimensions][]uint32
	// PositionInput supplies cached F32 coordinates shaped [axes, 1, tokens].
	// The producer must preserve exact nonnegative integer coordinates.
	PositionInput       *Tensor
	Sections            [MaxDimensions]int32
	InterleavedSections bool
	FrequencyFactors    *Tensor
	RotaryDimensions    uint32
	FrequencyBase       float32
	FrequencyScale      float32
	YaRN                bool
	OriginalContext     uint32
	ExtFactor           float32
	AttentionFactor     float32
	BetaFast            float32
	BetaSlow            float32
	Reverse             bool
}

// RoPEWithOptions builds single-axis or multi-axis rotary operations.
func (b *Builder) RoPEWithOptions(input *Tensor, options RoPEOptions) *Tensor {
	if options.NativeBF16 && (input == nil || input.Type != dtype.F32 || options.Layout != RoPELayoutNeoX ||
		options.FrequencyFactors != nil || options.YaRN || options.Reverse || options.FrequencyScale != UnitFrequencyScale ||
		options.OriginalContext != 0 || options.ExtFactor != 0 || options.AttentionFactor != 0 || options.BetaFast != 0 || options.BetaSlow != 0 ||
		math.IsNaN(float64(options.FrequencyBase)) || math.IsInf(float64(options.FrequencyBase), 0)) {
		b.setError(errors.New("native BF16 RoPE requires F32 inputs, split-half pairs, finite base and unscaled positions without frequency overrides"))
		return nil
	}
	if options.MultiPositions != nil || options.PositionInput != nil {
		if options.MultiPositions != nil && options.PositionInput != nil {
			b.setError(errors.New("multi-axis RoPE has two position sources"))
			return nil
		}
		if options.Layout > RoPELayoutNeoX || len(options.Positions) != 0 || options.FrequencyFactors != nil || options.YaRN || options.Reverse ||
			options.OriginalContext != 0 || options.ExtFactor != 0 || options.AttentionFactor != 0 || options.BetaFast != 0 || options.BetaSlow != 0 {
			b.setError(errors.New("multi-axis RoPE cannot combine single-axis controls"))
			return nil
		}
		return b.buildRoPEMulti(input, options)
	}
	if options.InterleavedSections || options.Sections != [MaxDimensions]int32{} {
		b.setError(errors.New("RoPE sections require multi-axis positions"))
		return nil
	}
	operation, name := OpRoPENormal, "rope_normal"
	switch options.Layout {
	case RoPELayoutNormal:
	case RoPELayoutNeoX:
		operation, name = OpRoPENeoX, "rope_neox"
	default:
		b.setError(errors.New("RoPE layout is invalid"))
		return nil
	}
	return b.buildRoPE(input, ropeOptions{
		mmq:        b.mulMatCompute == MulMatComputeMMQ && (operation == OpRoPENeoX || options.MMQNormal),
		nativeBF16: options.NativeBF16,
		operation:  operation, name: name, positions: options.Positions,
		frequencyFactors: options.FrequencyFactors,
		rotaryDimensions: options.RotaryDimensions,
		frequencyBase:    options.FrequencyBase, frequencyScale: options.FrequencyScale,
		yarn: options.YaRN, originalContext: options.OriginalContext,
		extFactor: options.ExtFactor, attentionFactor: options.AttentionFactor,
		betaFast: options.BetaFast, betaSlow: options.BetaSlow, reverse: options.Reverse,
	})
}

func (b *Builder) buildRoPEMulti(input *Tensor, options RoPEOptions) *Tensor {
	var positions [MaxDimensions][]uint32
	if options.MultiPositions != nil {
		positions = *options.MultiPositions
	}
	sections := options.Sections
	rotaryDimensions := options.RotaryDimensions
	frequencyBase, frequencyScale := options.FrequencyBase, options.FrequencyScale
	if b.err != nil {
		return nil
	}
	if input == nil || input.Shape.Rank < 3 {
		b.setError(errors.New("rope_multi input must have rank 3 or 4"))
		return nil
	}
	if options.PositionInput != nil && (options.PositionInput.Type != dtype.F32 ||
		options.PositionInput.Shape != MustShape(MaxDimensions, SingletonExtent, input.Shape.Dims[PairedExtent])) {
		b.setError(errors.New("multi-axis RoPE position input requires F32 [axes, 1, tokens]"))
		return nil
	}
	if rotaryDimensions == 0 || rotaryDimensions%2 != 0 ||
		uint64(rotaryDimensions) > input.Shape.Dims[0] {
		b.setError(errors.New("rope_multi rotary dimensions are invalid"))
		return nil
	}
	var sectionPairs int64
	for axis := range sections {
		if sections[axis] < 0 {
			b.setError(errors.New("rope_multi section count is negative"))
			return nil
		}
		sectionPairs += int64(sections[axis])
		if options.PositionInput == nil && len(positions[axis]) != int(input.Shape.Dims[2]) {
			b.setError(errors.New("rope_multi position count differs from token count"))
			return nil
		}
	}
	if sectionPairs == 0 {
		b.setError(errors.New("rope_multi sections are empty"))
		return nil
	}
	if options.NativeBF16 && (!options.InterleavedSections || sections[TripleExtent] != 0 || sectionPairs != int64(rotaryDimensions/PairedExtent)) {
		b.setError(errors.New("native BF16 multi-axis RoPE requires three interleaved sections covering every rotary pair"))
		return nil
	}
	if frequencyBase <= 0 || frequencyScale <= 0 ||
		math.IsNaN(float64(frequencyScale)) || math.IsInf(float64(frequencyScale), 0) {
		b.setError(errors.New("rope_multi frequency parameters must be positive and finite"))
		return nil
	}
	attributes := RoPEMultiAttributes{
		NativeBF16:          options.NativeBF16,
		Layout:              options.Layout,
		InterleavedSections: options.InterleavedSections,
		Sections:            sections,
		RotaryDimensions:    rotaryDimensions,
		FrequencyBase:       frequencyBase,
		FrequencyScale:      frequencyScale,
	}
	for axis := range positions {
		attributes.Positions[axis] = slices.Clone(positions[axis])
	}
	inputs := []*Tensor{input}
	if options.PositionInput != nil {
		inputs = append(inputs, options.PositionInput)
	}
	if options.NativeBF16 {
		inputs = append(inputs, b.nativeRotaryFrequencies(frequencyBase, rotaryDimensions))
	}
	return b.add("", input.Type, input.Shape, OpRoPEMulti, inputs, attributes)
}

func (b *Builder) buildRoPE(input *Tensor, options ropeOptions) *Tensor {
	if b.err != nil {
		return nil
	}
	if options.yarn &&
		(options.originalContext == 0 || options.attentionFactor <= 0 ||
			options.betaFast <= 0 || options.betaSlow <= 0 || options.extFactor < 0) {
		b.setError(errors.New("YaRN RoPE parameters are invalid"))
		return nil
	}
	if input == nil {
		b.setError(fmt.Errorf("%s input is nil", options.name))
		return nil
	}
	if input.Shape.Rank < 3 {
		b.setError(fmt.Errorf("%s input must have rank 3 or 4", options.name))
		return nil
	}
	if options.rotaryDimensions == 0 || options.rotaryDimensions%2 != 0 ||
		uint64(options.rotaryDimensions) > input.Shape.Dims[0] {
		b.setError(fmt.Errorf(
			"%s rotary dimensions %d are invalid for head width %d",
			options.name, options.rotaryDimensions, input.Shape.Dims[0],
		))
		return nil
	}
	if len(options.positions) != int(input.Shape.Dims[2]) {
		b.setError(fmt.Errorf(
			"%s has %d positions, need %d", options.name, len(options.positions), input.Shape.Dims[2],
		))
		return nil
	}
	if options.frequencyBase <= 0 {
		b.setError(fmt.Errorf("%s frequency base must be positive", options.name))
		return nil
	}
	if options.frequencyScale <= 0 {
		b.setError(fmt.Errorf("%s frequency scale must be positive", options.name))
		return nil
	}
	if options.frequencyFactors != nil {
		if options.frequencyFactors.Type != dtype.F32 ||
			options.frequencyFactors.Shape.Rank != 1 ||
			options.frequencyFactors.Shape.Dims[0] != uint64(options.rotaryDimensions/2) {
			b.setError(fmt.Errorf(
				"%s frequency factors must be F32 with shape [%d]",
				options.name,
				options.rotaryDimensions/2,
			))
			return nil
		}
	}
	attributes := RoPEAttributes{
		MMQ:              options.mmq,
		NativeBF16:       options.nativeBF16,
		Positions:        slices.Clone(options.positions),
		RotaryDimensions: options.rotaryDimensions,
		FrequencyBase:    options.frequencyBase,
		FrequencyScale:   options.frequencyScale,
		AttentionFactor:  1,
	}
	if options.reverse {
		attributes.FrequencyScale = -attributes.FrequencyScale
	}
	if options.yarn {
		attributes.OriginalContext = options.originalContext
		attributes.ExtFactor = options.extFactor
		attributes.AttentionFactor = options.attentionFactor
		attributes.BetaFast = options.betaFast
		attributes.BetaSlow = options.betaSlow
	}
	inputs := []*Tensor{input}
	if options.frequencyFactors != nil {
		inputs = append(inputs, options.frequencyFactors)
	}
	if options.nativeBF16 {
		inputs = append(inputs, b.nativeRotaryFrequencies(options.frequencyBase, options.rotaryDimensions))
	}
	return b.add("", input.Type, input.Shape, options.operation, inputs, attributes)
}

func (b *Builder) nativeRotaryFrequencies(base float32, dimensions uint32) *Tensor {
	data := make([]float32, dimensions/PairedExtent)
	for pair := range data {
		exponent := float32(pair*PairedExtent) / float32(dimensions)
		data[pair] = 1 / float32(math.Pow(float64(base), float64(exponent)))
	}
	return b.add("rope.inverse_frequency", dtype.F32, MustShape(uint64(len(data))), OpInput, nil, EmbeddedInputAttributes{Data: data})
}
