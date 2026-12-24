//go:build cudatest

package executor

import (
	"testing"

	"overgo/internal/model"
	"overgo/internal/modeltest"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

const nemotronFixtureTokens = 2

func TestExecutorNemotronHRecurrentBlockMatchesReference(t *testing.T) {
	const (
		fixtureSeedBase = 3
		valueScale      = 0.04
	)
	builder := tensor.NewBuilder()
	spec := modeltest.NemotronHRecurrent().Spec
	positions := fixturePositions(nemotronFixtureTokens)
	embedding := uint64(spec.EmbeddingLength)
	inner := uint64(spec.SSMInnerSize)
	state := uint64(spec.SSMStateSize)
	groups := uint64(spec.SSMGroupCount)
	stepHeads := uint64(spec.SSMTimeStepRank)
	convChannels := inner + 2*groups*state
	inputProjection := 2*inner + 2*groups*state + stepHeads
	input := floatInput(builder, "input", embedding, nemotronFixtureTokens)
	convState := floatInput(builder, "conv_state", uint64(spec.SSMConvKernel-1), convChannels)
	ssmState := floatInput(builder, "ssm_state", state, inner)
	weights := model.LayerGraphWeights{
		AttentionNorm: floatInput(builder, "norm", embedding),
		SSMInput:      floatInput(builder, "ssm_in", embedding, inputProjection),
		SSMConv1D:     floatInput(builder, "conv", uint64(spec.SSMConvKernel), convChannels),
		SSMConv1DBias: floatInput(builder, "conv_bias", convChannels),
		SSMTimeStep:   floatInput(builder, "dt_bias", stepHeads),
		SSMA:          floatInput(builder, "a", 1, stepHeads),
		SSMD:          floatInput(builder, "d", 1, stepHeads),
		SSMNorm:       floatInput(builder, "ssm_norm", stepHeads, state),
		SSMOutput:     floatInput(builder, "ssm_out", inner, embedding),
	}
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, Positions: positions,
			PastKey: convState, PastValue: ssmState, Recurrent: true,
		},
	}))(t)
	feeds := make(map[*tensor.Tensor]reference.Value)
	for index, node := range []*tensor.Tensor{
		input, convState, ssmState, weights.AttentionNorm, weights.SSMInput, weights.SSMConv1D,
		weights.SSMConv1DBias, weights.SSMTimeStep, weights.SSMA, weights.SSMD, weights.SSMNorm,
		weights.SSMOutput,
	} {
		offset := float32(0)
		if node == weights.AttentionNorm || node == weights.SSMNorm {
			offset = 1
		}
		feeds[node] = patternedValue(node.Shape, fixtureSeedBase+index, valueScale, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyState},
		graphOutputCheck{output: result.Value, tolerance: accuracyRecurrent},
	)
}

func TestExecutorNemotronHMoEBlockMatchesReference(t *testing.T) {
	const (
		inputSeed      = 3
		normSeed       = 5
		weightSeedBase = 11
		inputScale     = 0.15
		normScale      = 0.03
		weightScale    = 0.06
	)
	builder := tensor.NewBuilder()
	spec := modeltest.NemotronHMoE().Spec
	positions := fixturePositions(nemotronFixtureTokens)
	shapes := spec.TensorShapes(0)
	latent := uint64(spec.MoELatentSize)
	shared := uint64(spec.SharedExpertFF)
	input := floatInput(builder, "input", shapes.Embedding, nemotronFixtureTokens)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "norm", shapes.Embedding),
		FeedForwardRouter:      floatInput(builder, "router", shapes.Embedding, shapes.Experts),
		FeedForwardExpertBias:  floatInput(builder, "bias", shapes.Experts),
		FeedForwardLatentDown:  floatInput(builder, "latent_down", shapes.Embedding, latent),
		FeedForwardLatentUp:    floatInput(builder, "latent_up", latent, shapes.Embedding),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", latent, shapes.ExpertWidth, shapes.Experts),
		FeedForwardDownExperts: floatInput(builder, "down_exps", shapes.ExpertWidth, latent, shapes.Experts),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", shapes.Embedding, shared),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", shared, shapes.Embedding),
	}
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{Builder: builder, Input: input, Positions: positions},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, inputSeed, inputScale, 0),
		weights.AttentionNorm: patternedValue(
			weights.AttentionNorm.Shape, normSeed, normScale, 1,
		),
		weights.FeedForwardExpertBias: {
			Shape: weights.FeedForwardExpertBias.Shape,
			Data:  []float32{0.1, -0.2, 0.3, -0.1},
		},
	}
	for index, node := range []*tensor.Tensor{
		weights.FeedForwardRouter, weights.FeedForwardLatentDown, weights.FeedForwardLatentUp,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	} {
		feeds[node] = patternedValue(node.Shape, weightSeedBase+index, weightScale, 0)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyRecurrent},
		graphOutputCheck{output: result.Key, tolerance: accuracyState},
		graphOutputCheck{output: result.Value, tolerance: accuracyState},
	)
}

func TestExecutorNemotronHAttentionBlockMatchesReference(t *testing.T) {
	const (
		inputSeed      = 3
		normSeed       = 5
		weightSeedBase = 11
		inputScale     = 0.15
		normScale      = 0.03
		weightScale    = 0.06
	)
	builder := tensor.NewBuilder()
	spec := modeltest.NemotronHAttention().Spec
	positions := fixturePositions(nemotronFixtureTokens)
	shapes := spec.TensorShapes(0)
	input := floatInput(builder, "input", shapes.Embedding, nemotronFixtureTokens)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "norm", shapes.Embedding),
		AttentionQ:          floatInput(builder, "q", shapes.Embedding, shapes.QueryProjectionWidth()),
		AttentionK:          floatInput(builder, "k", shapes.Embedding, shapes.KeyProjectionWidth()),
		AttentionV:          floatInput(builder, "v", shapes.Embedding, shapes.ValueProjectionWidth()),
		AttentionOutput:     floatInput(builder, "output", shapes.AttentionOutputWidth(), shapes.Embedding),
		AttentionOutputBias: floatInput(builder, "output_bias", shapes.Embedding),
	}
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{Builder: builder, Input: input, Positions: positions},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, inputSeed, inputScale, 0),
		weights.AttentionNorm: patternedValue(
			weights.AttentionNorm.Shape, normSeed, normScale, 1,
		),
	}
	for index, node := range []*tensor.Tensor{
		weights.AttentionQ, weights.AttentionK, weights.AttentionV,
		weights.AttentionOutput, weights.AttentionOutputBias,
	} {
		feeds[node] = patternedValue(node.Shape, weightSeedBase+index, weightScale, 0)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: accuracyAttention},
		graphOutputCheck{output: result.Key, tolerance: accuracyState},
		graphOutputCheck{output: result.Value, tolerance: accuracyState},
	)
}
