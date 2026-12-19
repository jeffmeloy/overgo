package model

import (
	"errors"

	"overgo/internal/tensor"
)

// buildGatedHyperMix reduces normalized residual streams with learned sigmoid gates.
// GGUF normalization weights already include the original model's unit offset.
func buildGatedHyperMix(builder *tensor.Builder, input, norm, down, up, inject *tensor.Tensor, spec Spec) (*tensor.Tensor, *tensor.Tensor, error) {
	if err := (graphWeights{input, norm, down, up}).validate("gated hyperconnection mix"); err != nil {
		return nil, nil, err
	}
	width, streams := uint64(spec.EmbeddingLength), uint64(spec.HyperConnectionCount)
	if input.Shape.Rank != tensor.TripleExtent || input.Shape.Dims[0] != width || input.Shape.Dims[1] != streams || streams < tensor.PairedExtent {
		return nil, nil, errors.New("gated hyperconnection input requires [embedding, streams, tokens]")
	}
	tokens := input.Shape.Dims[tensor.PairedExtent]
	normalized := builder.Multiply(builder.RMSNorm(input, spec.RMSNormEpsilon), builder.Reshape(norm, width, streams))
	normalized = builder.Reshape(normalized, width*streams, tokens)
	low := builder.MulMat(down, normalized)
	var injection *tensor.Tensor
	if inject != nil {
		injection = builder.MulMat(inject, normalized)
	} else if down.Shape.Dims[1] == uint64(spec.HyperConnectionRank)+streams {
		low, injection = splitProjectionRows(builder, low, uint64(spec.HyperConnectionRank), streams, tokens)
	}
	low = builder.SiLU(builder.Scale(low, tensor.UnitScale/float32(streams)))
	gated := builder.Multiply(normalized, builder.Sigmoid(builder.MulMat(up, low)))
	mixed := meanStreams(builder, gated, width, streams, tokens)
	if injection != nil {
		injection = builder.Scale(builder.Sigmoid(builder.Scale(injection, tensor.UnitScale/float32(streams))), tensor.PairedExtent)
		injection = builder.Reshape(injection, tensor.SingletonExtent, streams, tokens)
	}
	return mixed, injection, builder.Err()
}

// GatedHyper reports whether the trunk uses gated residual streams and a learned final mixer.
func (s Spec) GatedHyper() bool {
	return s.Profile().LayerTopology == layerTopologyGatedHyper
}

// MeanResidualStreams reduces a pre-layer residual to one FP32 row per token.
// The embedding and the learned head mix already have that shape.
func (s Spec) MeanResidualStreams(builder *tensor.Builder, input *tensor.Tensor) *tensor.Tensor {
	width, streams := uint64(s.EmbeddingLength), uint64(s.HyperConnectionCount)
	tokens := input.Shape.Dims[tensor.PairedExtent]
	return meanStreams(builder, builder.Reshape(input, width*streams, tokens), width, streams, tokens)
}

func meanStreams(builder *tensor.Builder, rows *tensor.Tensor, width, streams, tokens uint64) *tensor.Tensor {
	var mixed *tensor.Tensor
	for stream := range streams {
		part := builder.Reshape(builder.GroupSlice(rows, stream*width, width, tensor.SingletonExtent, width), width, tokens)
		if mixed == nil {
			mixed = part
		} else {
			mixed = builder.Add(mixed, part)
		}
	}
	return builder.Scale(mixed, tensor.UnitScale/float32(streams))
}

// repeatHyperStreams copies each token's row of a [width, tokens] tensor into every stream, on the device.
func repeatHyperStreams(builder *tensor.Builder, input *tensor.Tensor, streams uint32) *tensor.Tensor {
	if input == nil || input.Shape.Rank != tensor.PairedExtent {
		return builder.HyperConnectionInit(input, streams)
	}
	width, tokens := input.Shape.Dims[0], input.Shape.Dims[1]
	return builder.RepeatHeads(builder.Reshape(input, width, tensor.SingletonExtent, tokens), streams)
}

func executeGatedHyperMix(options blockDispatchOptions, operator layerOperator, execution *layerExecution) error {
	builder, spec, weights := options.Context.Builder, options.Spec, options.Weights
	if operator == layerOperatorGatedHyperHead && options.Context.Layer+tensor.SingletonExtent != spec.BlockCount {
		return nil
	}
	if options.Context.Sequences != tensor.SingletonExtent {
		return errors.New("gated hyperconnection requires one sequence")
	}
	if execution.current == nil {
		return errors.New("gated hyperconnection input is nil")
	}
	if operator == layerOperatorGatedHyperAttention && execution.current.Shape.Rank == tensor.PairedExtent {
		execution.current = repeatHyperStreams(builder, execution.current, spec.HyperConnectionCount)
	}
	if operator == layerOperatorGatedHyperAttention && spec.NGram != nil && spec.NGram.Layer == options.Context.Layer {
		result, err := buildNGramInjection(options, execution.current)
		if err != nil {
			return err
		}
		execution.current = result.Output
		mergeLayerResult(&execution.result, result)
	}
	norm, down, up, inject := weights.HyperAttentionNorm, weights.HyperAttentionDown, weights.HyperAttentionUp, weights.HyperAttentionInject
	if operator == layerOperatorGatedHyperFeedForward {
		norm, down, up, inject = weights.HyperFeedForwardNorm, weights.HyperFeedForwardDown, weights.HyperFeedForwardUp, weights.HyperFeedForwardInject
	} else if operator == layerOperatorGatedHyperHead {
		norm, down, up, inject = weights.HyperHeadNorm, weights.HyperHeadDown, weights.HyperHeadUp, nil
	}
	execution.residual = execution.current
	var err error
	execution.current, execution.injection, err = buildGatedHyperMix(builder, execution.current, norm, down, up, inject, spec)
	if operator == layerOperatorGatedHyperHead {
		execution.result.Output, execution.result.Streams = execution.current, execution.residual
	} else if err == nil && execution.injection == nil {
		return errors.New("gated hyperconnection injection weight is nil")
	}
	return err
}
