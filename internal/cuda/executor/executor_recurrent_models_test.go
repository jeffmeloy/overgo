//go:build cudatest

package executor

import (
	"fmt"
	"maps"

	"overgo/internal/model"
	"overgo/internal/modeltest"

	"overgo/internal/tensor"

	"overgo/internal/tensor/dtype"

	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"

	"testing"
)

func TestExecutorRecurrentStateEditMatchesReference(t *testing.T) {
	// Peak across all 30 Qwen4-35B-A3B Q8_0 recurrent layers (layer 33)
	// after "The clock reads 10:15. What time will it be in 25 minutes?".
	const peak, width, heads = 2.7679808139801025, 128, 32
	b := tensor.NewBuilder()
	x := floatInput(b, "state", width, width, heads, 1)
	bias := floatInput(b, "bias", width, width, heads, 1)
	gain := floatInput(b, "gain", width, 1, heads, 1)
	feeds := map[*tensor.Tensor]reference.Value{}
	feedPatterns(feeds, 1, 0.03125, 0, x, bias, gain)
	for i := range feeds[x].Data {
		switch i % width {
		case 0:
			feeds[x].Data[i] = 0
		case 1:
			feeds[x].Data[i] *= 1e-6
		}
	}
	feeds[x].Data[2] = peak
	y := b.RecurrentStateEdit(x, bias, gain, 0.07, 1e-12)
	testcheck.NoError(t, b.Err())
	// CUDA squares and sums across 128 values, takes the mean, adds
	// epsilon and takes rsqrt. The host uses a double reduction. Both
	// round the normalized value, gain, bias, scale and residual in F32.
	// The unit row is bounded by sqrt(128), the pattern terms by one.
	bound := testcheck.MixedRoundingBound(width+4+5+6, 2*width+4, peak+0.07*(1+12))
	checkCUDAGraph(t, feeds, graphOutputCheck{output: y, tolerance: bound}, bitExactGraphCheck(b.RecurrentStateEdit(x, bias, gain, 0, 1e-12)))
}

func TestExecutorSSMScanMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	state := floatInput(builder, "state", 4, 1, 4, 2)
	x := floatInput(builder, "x", 1, 4, 3, 2)
	dt := floatInput(builder, "dt", 4, 3, 2)
	a := floatInput(builder, "a", 1, 4)
	beta := floatInput(builder, "beta", 4, 2, 3, 2)
	c := floatInput(builder, "c", 4, 2, 3, 2)
	output := builder.SSMScan(state, x, dt, a, beta, c)
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		state: patternedValue(state.Shape, 5, 0.03, -0.1),
		x:     patternedValue(x.Shape, 7, 0.07, -0.2),
		dt:    patternedValue(dt.Shape, 11, 0.04, -0.3),
		a:     patternedValue(a.Shape, 13, 0.02, -0.5),
		beta:  patternedValue(beta.Shape, 17, 0.05, -0.1),
		c:     patternedValue(c.Shape, 19, 0.06, 0.03),
	}
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 2e-5})
}

func TestExecutorMambaBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mamba", EmbeddingLength: 4, RMSNormEpsilon: 1e-5}, RecurrentSpec: model.RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8, SSMStateSize: 2, SSMTimeStepRank: 2,
		SSMDtBCNorm: true}}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:     floatInput(builder, "norm", 4),
		SSMInput:          floatInput(builder, "in", 4, 16),
		SSMConv1D:         floatInput(builder, "conv", 3, 8),
		SSMConv1DBias:     floatInput(builder, "conv_bias", 8),
		SSMX:              floatInput(builder, "x", 8, 6),
		SSMTimeStepWeight: floatInput(builder, "dt", 2, 8),
		SSMTimeStep:       floatInput(builder, "dt_bias", 8),
		SSMA:              floatInput(builder, "a", 2, 8),
		SSMD:              floatInput(builder, "d", 8),
		SSMOutput:         floatInput(builder, "out", 8, 4),
	}
	convState := floatInput(builder, "conv_state", 2, 8)
	ssmState := floatInput(builder, "ssm_state", 2, 8)
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, PastKey: convState, PastValue: ssmState,
		},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                     patternedValue(input.Shape, 3, 0.08, -0.2),
		weights.AttentionNorm:     patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 0.9),
		weights.SSMInput:          patternedValue(weights.SSMInput.Shape, 7, 0.04, -0.1),
		weights.SSMConv1D:         patternedValue(weights.SSMConv1D.Shape, 11, 0.03, -0.05),
		weights.SSMConv1DBias:     patternedValue(weights.SSMConv1DBias.Shape, 13, 0.02, -0.1),
		weights.SSMX:              patternedValue(weights.SSMX.Shape, 17, 0.03, -0.1),
		weights.SSMTimeStepWeight: patternedValue(weights.SSMTimeStepWeight.Shape, 19, 0.02, -0.05),
		weights.SSMTimeStep:       patternedValue(weights.SSMTimeStep.Shape, 23, 0.02, -0.2),
		weights.SSMA:              patternedValue(weights.SSMA.Shape, 29, 0.01, -0.5),
		weights.SSMD:              patternedValue(weights.SSMD.Shape, 31, 0.02, 0.1),
		weights.SSMOutput:         patternedValue(weights.SSMOutput.Shape, 37, 0.03, -0.1),
		convState:                 patternedValue(convState.Shape, 41, 0.02, -0.05),
		ssmState:                  patternedValue(ssmState.Shape, 43, 0.02, -0.03),
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 5e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorMamba2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "mamba2", EmbeddingLength: 4, RMSNormEpsilon: 1e-5}, RecurrentSpec: model.RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8, SSMStateSize: 2, SSMTimeStepRank: 4,
		SSMGroupCount: 2}}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm: floatInput(builder, "norm", 4),
		SSMInput:      floatInput(builder, "in", 4, 28),
		SSMConv1D:     floatInput(builder, "conv", 3, 16),
		SSMConv1DBias: floatInput(builder, "conv_bias", 16),
		SSMTimeStep:   floatInput(builder, "dt_bias", 4),
		SSMA:          floatInput(builder, "a", 1, 4),
		SSMD:          floatInput(builder, "d", 1, 4),
		SSMNorm:       floatInput(builder, "ssm_norm", 4, 2),
		SSMOutput:     floatInput(builder, "out", 8, 4),
	}
	convState := floatInput(builder, "conv_state", 2, 16)
	ssmState := floatInput(builder, "ssm_state", 2, 8)
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, PastKey: convState, PastValue: ssmState,
		},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                 patternedValue(input.Shape, 3, 0.08, -0.2),
		weights.AttentionNorm: patternedValue(weights.AttentionNorm.Shape, 5, 0.03, 0.9),
		weights.SSMInput:      patternedValue(weights.SSMInput.Shape, 7, 0.04, -0.1),
		weights.SSMConv1D:     patternedValue(weights.SSMConv1D.Shape, 11, 0.03, -0.05),
		weights.SSMConv1DBias: patternedValue(weights.SSMConv1DBias.Shape, 13, 0.02, -0.1),
		weights.SSMTimeStep:   patternedValue(weights.SSMTimeStep.Shape, 17, 0.02, -0.2),
		weights.SSMA:          patternedValue(weights.SSMA.Shape, 19, 0.01, -0.5),
		weights.SSMD:          patternedValue(weights.SSMD.Shape, 23, 0.02, 0.1),
		weights.SSMNorm:       patternedValue(weights.SSMNorm.Shape, 29, 0.03, 0.9),
		weights.SSMOutput:     patternedValue(weights.SSMOutput.Shape, 31, 0.03, -0.1),
		convState:             patternedValue(convState.Shape, 37, 0.02, -0.05),
		ssmState:              patternedValue(ssmState.Shape, 41, 0.02, -0.03),
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 7e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorFalconH1BlockMatchesReference(t *testing.T) {
	fixturePositions := []uint32{0, 1, 2}
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "falcon-h1", EmbeddingLength: 4, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 2, ValueLength: 2, RopeDimensionCount: 2,
		RopeFrequencyBase: 10000}, RecurrentSpec: model.RecurrentSpec{SSMConvKernel: 3,
		SSMInnerSize: 8, SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 2}}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "norm", 4),
		AttentionQ:          floatInput(builder, "q", 4, 4),
		AttentionK:          floatInput(builder, "k", 4, 2),
		AttentionV:          floatInput(builder, "v", 4, 2),
		AttentionOutput:     floatInput(builder, "attn_out", 4, 4),
		AttentionOutputBias: floatInput(builder, "attn_out_bias", 4),
		SSMInput:            floatInput(builder, "ssm_in", 4, 28),
		SSMConv1D:           floatInput(builder, "conv", 3, 16),
		SSMConv1DBias:       floatInput(builder, "conv_bias", 16),
		SSMTimeStep:         floatInput(builder, "dt", 4),
		SSMA:                floatInput(builder, "a", 1, 4),
		SSMD:                floatInput(builder, "d", 1, 4),
		SSMNorm:             floatInput(builder, "ssm_norm", 4, 2),
		SSMOutput:           floatInput(builder, "ssm_out", 8, 4),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 4),
		FeedForwardGate:     floatInput(builder, "gate", 4, 6),
		FeedForwardUp:       floatInput(builder, "up", 4, 6),
		FeedForwardDown:     floatInput(builder, "down", 6, 4),
		FeedForwardGateBias: floatInput(builder, "gate_bias", 6),
		FeedForwardUpBias:   floatInput(builder, "up_bias", 6),
		FeedForwardDownBias: floatInput(builder, "down_bias", 4),
	}
	convState := floatInput(builder, "conv_state", 2, 16)
	ssmState := floatInput(builder, "ssm_state", 2, 8)
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, Positions: fixturePositions,
			PastStates: model.CacheStates[*tensor.Tensor]{
				model.CacheStateConvolution: {Mode: model.CacheStateFixed, Value: convState},
				model.CacheStateSSM:         {Mode: model.CacheStateFixed, Value: ssmState},
			},
		},
	}))(t)
	outputs := []*tensor.Tensor{
		result.Output, result.Key, result.Value,
		result.States[model.CacheStateConvolution].Value,
		result.States[model.CacheStateSSM].Value,
	}
	feeds := make(map[*tensor.Tensor]reference.Value)
	for index, node := range testcheck.Must(tensor.CompileProgram(outputs...))(t).Order() {
		if node.Op != tensor.OpInput {
			continue
		}
		offset := float32(-0.1)
		if node == weights.AttentionNorm || node == weights.SSMNorm || node == weights.FeedForwardNorm {
			offset = 0.9
		}
		feeds[node] = patternedValue(node.Shape, index+3, 0.025, offset)
	}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 1e-3)...)
}

func TestExecutorGraniteHybridRecurrentBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "granitehybrid", EmbeddingLength: 4, FeedForwardLength: 6,
		RMSNormEpsilon: 1e-5, ResidualScale: 0.5}, RecurrentSpec: model.RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8,
		SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 2}}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "norm", 4),
		SSMInput:            floatInput(builder, "in", 4, 28),
		SSMConv1D:           floatInput(builder, "conv", 3, 16),
		SSMTimeStep:         floatInput(builder, "dt_bias", 4),
		SSMA:                floatInput(builder, "a", 1, 4),
		SSMD:                floatInput(builder, "d", 1, 4),
		SSMNorm:             floatInput(builder, "ssm_norm", 4, 2),
		SSMOutput:           floatInput(builder, "out", 8, 4),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 4),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 4, 6),
		FeedForwardUp:       floatInput(builder, "ffn_up", 4, 6),
		FeedForwardDown:     floatInput(builder, "ffn_down", 6, 4),
		FeedForwardGateBias: floatInput(builder, "ffn_gate_bias", 6),
		FeedForwardUpBias:   floatInput(builder, "ffn_up_bias", 6),
		FeedForwardDownBias: floatInput(builder, "ffn_down_bias", 4),
	}
	convState := floatInput(builder, "conv_state", 2, 16)
	ssmState := floatInput(builder, "ssm_state", 2, 8)
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, PastKey: convState, PastValue: ssmState,
			Recurrent: true,
		},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{}
	for index, node := range []*tensor.Tensor{
		input, weights.AttentionNorm, weights.SSMInput, weights.SSMConv1D, weights.SSMTimeStep,
		weights.SSMA, weights.SSMD, weights.SSMNorm, weights.SSMOutput, weights.FeedForwardNorm,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardGateBias, weights.FeedForwardUpBias, weights.FeedForwardDownBias,
		convState, ssmState,
	} {
		offset := float32(-0.15)
		if node == weights.AttentionNorm || node == weights.SSMNorm || node == weights.FeedForwardNorm {
			offset = 0.9
		}
		feeds[node] = patternedValue(node.Shape, index+3, 0.025, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorPLaMo2RecurrentBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "plamo2", EmbeddingLength: 4, FeedForwardLength: 6,
		RMSNormEpsilon: 1e-5}, RecurrentSpec: model.RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8, SSMStateSize: 2,
		SSMTimeStepRank: 4}}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "norm", 4),
		AttentionPostNorm:   floatInput(builder, "post_norm", 4),
		SSMInput:            floatInput(builder, "in", 4, 16),
		SSMConv1D:           floatInput(builder, "conv", 3, 8),
		SSMX:                floatInput(builder, "x", 8, 68),
		SSMTimeStepWeight:   floatInput(builder, "dt", 64, 4),
		SSMTimeStep:         floatInput(builder, "dt_bias", 4),
		SSMTimeStepNorm:     floatInput(builder, "dt_norm", 64),
		SSMA:                floatInput(builder, "a", 4),
		SSMD:                floatInput(builder, "d", 4),
		SSMBNorm:            floatInput(builder, "b_norm", 2),
		SSMCNorm:            floatInput(builder, "c_norm", 2),
		SSMOutput:           floatInput(builder, "out", 8, 4),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 4),
		FeedForwardUp:       floatInput(builder, "ffn_up", 4, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 6, 4),
		FeedForwardPostNorm: floatInput(builder, "ffn_post", 4),
	}
	convState := floatInput(builder, "conv_state", 2, 8)
	ssmState := floatInput(builder, "ssm_state", 2, 8)
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, PastKey: convState, PastValue: ssmState,
			Recurrent: true,
		},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{}
	for index, node := range []*tensor.Tensor{
		input, weights.AttentionNorm, weights.AttentionPostNorm, weights.SSMInput, weights.SSMConv1D,
		weights.SSMX, weights.SSMTimeStepWeight, weights.SSMTimeStep, weights.SSMTimeStepNorm,
		weights.SSMA, weights.SSMD, weights.SSMBNorm, weights.SSMCNorm, weights.SSMOutput,
		weights.FeedForwardNorm, weights.FeedForwardUp, weights.FeedForwardDown,
		weights.FeedForwardPostNorm, convState, ssmState,
	} {
		offset := float32(-0.15)
		if node == weights.AttentionNorm || node == weights.AttentionPostNorm ||
			node == weights.SSMTimeStepNorm || node == weights.SSMBNorm || node == weights.SSMCNorm ||
			node == weights.FeedForwardNorm || node == weights.FeedForwardPostNorm {
			offset = 0.9
		}
		feeds[node] = patternedValue(node.Shape, index+3, 0.02, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorJambaRecurrentMoEBlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "jamba", EmbeddingLength: 4, FeedForwardLength: 6,
		RMSNormEpsilon: 1e-5}, MoESpec: model.MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, ExpertWeightsScale: 1}, RecurrentSpec: model.RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8, SSMStateSize: 2,
		SSMTimeStepRank: 2, SSMGroupCount: 1},
	}
	input := floatInput(builder, "input", 4, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "norm", 4),
		SSMInput:               floatInput(builder, "in", 4, 16),
		SSMConv1D:              floatInput(builder, "conv", 3, 8),
		SSMConv1DBias:          floatInput(builder, "conv_bias", 8),
		SSMX:                   floatInput(builder, "x", 8, 6),
		SSMTimeStepNorm:        floatInput(builder, "dt_norm", 2),
		SSMTimeStepWeight:      floatInput(builder, "dt", 2, 8),
		SSMTimeStep:            floatInput(builder, "dt_bias", 8),
		SSMBNorm:               floatInput(builder, "b_norm", 2),
		SSMCNorm:               floatInput(builder, "c_norm", 2),
		SSMA:                   floatInput(builder, "a", 2, 8),
		SSMD:                   floatInput(builder, "d", 8),
		SSMOutput:              floatInput(builder, "out", 8, 4),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 4),
		FeedForwardRouter:      floatInput(builder, "router", 4, 4),
		FeedForwardGateExperts: floatInput(builder, "gate_exps", 4, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 4, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 4, 4),
	}
	convState := floatInput(builder, "conv_state", 2, 8)
	ssmState := floatInput(builder, "ssm_state", 2, 8)
	result := testcheck.Must(buildCompiledLayer(compiledLayerOptions{
		Spec: spec, Weights: weights,
		Context: model.CachedBlockContext{
			Builder: builder, Input: input, PastKey: convState, PastValue: ssmState,
			Recurrent: true,
		},
	}))(t)
	feeds := map[*tensor.Tensor]reference.Value{}
	for index, node := range []*tensor.Tensor{
		input, weights.AttentionNorm, weights.SSMInput, weights.SSMConv1D, weights.SSMConv1DBias,
		weights.SSMX, weights.SSMTimeStepNorm, weights.SSMTimeStepWeight, weights.SSMTimeStep,
		weights.SSMBNorm, weights.SSMCNorm, weights.SSMA, weights.SSMD, weights.SSMOutput,
		weights.FeedForwardNorm, weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts, convState, ssmState,
	} {
		offset := float32(-0.15)
		if node == weights.AttentionNorm || node == weights.SSMTimeStepNorm || node == weights.SSMBNorm ||
			node == weights.SSMCNorm || node == weights.FeedForwardNorm {
			offset = 0.9
		}
		feeds[node] = patternedValue(node.Shape, index+3, 0.025, offset)
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorGatedDeltaNetMatchesReference(t *testing.T) {
	t.Run("delta-product", checkDeltaProduct)
	for _, repeatInterleave := range []bool{false, true} {
		for _, gateWidth := range []uint64{1, 4} {
			t.Run(fmt.Sprintf("gate_width_%d/repeat_%t", gateWidth, repeatInterleave), func(t *testing.T) {
				builder := tensor.NewBuilder()
				q := floatInput(builder, "q", 4, 1, 3, 2)
				k := floatInput(builder, "k", 4, 1, 3, 2)
				v := floatInput(builder, "v", 4, 2, 3, 2)
				gate := floatInput(builder, "gate", gateWidth, 2, 3, 2)
				beta := floatInput(builder, "beta", 1, 2, 3, 2)
				state := floatInput(builder, "state", 4, 4, 2, 2)
				output := builder.GatedDeltaNet(q, k, v, gate, beta, state)
				if repeatInterleave {
					output = builder.GatedDeltaNetRepeatInterleave(q, k, v, gate, beta, state)
				}
				testcheck.NoError(t, builder.Err())
				feeds := map[*tensor.Tensor]reference.Value{
					q:     patternedValue(q.Shape, 7, 0.08, -0.15),
					k:     patternedValue(k.Shape, 11, 0.06, -0.1),
					v:     patternedValue(v.Shape, 13, 0.09, 0.03),
					gate:  patternedValue(gate.Shape, 5, 0.02, -0.08),
					beta:  patternedValue(beta.Shape, 3, 0.03, 0.4),
					state: patternedValue(state.Shape, 17, 0.04, -0.07),
				}
				checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
			})
		}
	}
	// Flash-Next's linear-attention state, 128 channels over 16 key heads and
	// 48 value heads, and a 200-channel state whose last lanes hold a column
	// fewer, run as a warp a state row.
	const (
		flashNextState, flashNextKeyHeads, flashNextValueHeads = 128, 16, 48
		partialState, partialKeyHeads, partialValueHeads       = 200, 2, 4
		rowTokens                                              = 24
	)
	for _, shape := range [][3]uint64{
		{flashNextState, flashNextKeyHeads, flashNextValueHeads},
		{partialState, partialKeyHeads, partialValueHeads},
	} {
		t.Run(fmt.Sprintf("rows_%d", shape[0]), func(t *testing.T) {
			size, keyHeads, heads := shape[0], shape[1], shape[2]
			builder := tensor.NewBuilder()
			q := floatInput(builder, "q", size, keyHeads, rowTokens, 1)
			k := floatInput(builder, "k", size, keyHeads, rowTokens, 1)
			v := floatInput(builder, "v", size, heads, rowTokens, 1)
			gate := floatInput(builder, "gate", 1, heads, rowTokens, 1)
			beta := floatInput(builder, "beta", 1, heads, rowTokens, 1)
			state := floatInput(builder, "state", size, size, heads, 1)
			output := builder.GatedDeltaNetRepeatInterleave(q, k, v, gate, beta, state)
			testcheck.NoError(t, builder.Err())
			feeds := map[*tensor.Tensor]reference.Value{
				q:     patternedValue(q.Shape, 7, 0.008, -0.015),
				k:     patternedValue(k.Shape, 11, 0.006, -0.01),
				v:     patternedValue(v.Shape, 13, 0.09, 0.03),
				gate:  patternedValue(gate.Shape, 5, 0.02, -0.08),
				beta:  patternedValue(beta.Shape, 3, 0.03, 0.4),
				state: patternedValue(state.Shape, 17, 0.004, -0.007),
			}
			checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
		})
	}
	// A 128-channel state of one to four value heads a key head, in either head order, over 21 tokens, which
	// end in a partial staged block, runs as the key-head kernel; 8 tokens keep Flash-Next's shape on the rows.
	const keyheadTokens, rowsTokens = 21, 8
	for _, shape := range [][4]uint64{{2, 2, keyheadTokens}, {2, 4, keyheadTokens}, {2, 6, keyheadTokens}, {2, 8, keyheadTokens},
		{flashNextKeyHeads, flashNextValueHeads, rowsTokens}} {
		for _, repeatInterleave := range []bool{false, true} {
			keyHeads, heads, tokens := shape[0], shape[1], shape[2]
			t.Run(fmt.Sprintf("keyhead_%d_of_%d_%d_tokens/repeat_%t", heads, keyHeads, tokens, repeatInterleave), func(t *testing.T) {
				builder := tensor.NewBuilder()
				q := floatInput(builder, "q", flashNextState, keyHeads, tokens, 1)
				k := floatInput(builder, "k", flashNextState, keyHeads, tokens, 1)
				v := floatInput(builder, "v", flashNextState, heads, tokens, 1)
				gate := floatInput(builder, "gate", 1, heads, tokens, 1)
				beta := floatInput(builder, "beta", 1, heads, tokens, 1)
				state := floatInput(builder, "state", flashNextState, flashNextState, heads, 1)
				output := builder.GatedDeltaNet(q, k, v, gate, beta, state)
				if repeatInterleave {
					output = builder.GatedDeltaNetRepeatInterleave(q, k, v, gate, beta, state)
				}
				testcheck.NoError(t, builder.Err())
				feeds := map[*tensor.Tensor]reference.Value{
					q:     patternedValue(q.Shape, 7, 0.008, -0.015),
					k:     patternedValue(k.Shape, 11, 0.006, -0.01),
					v:     patternedValue(v.Shape, 13, 0.09, 0.03),
					gate:  patternedValue(gate.Shape, 5, 0.02, -0.08),
					beta:  patternedValue(beta.Shape, 3, 0.03, 0.4),
					state: patternedValue(state.Shape, 17, 0.004, -0.007),
				}
				checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-5})
			})
		}
	}
}

func TestExecutorQwen35LayoutOperationsMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 16, 5)
	query := builder.GroupSlice(input, 0, 2, 4, 4)
	gate := builder.GroupSlice(input, 2, 2, 4, 4)
	transposed := builder.Transpose2D(input)
	state := floatInput(builder, "state", 3, 16)
	convInput := builder.Concat(state, transposed, 0)
	slice := builder.FlatSlice(convInput, 7, 35)
	testcheck.NoError(t, builder.Err())
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 11, 0.13, -0.2),
		state: patternedValue(state.Shape, 7, 0.09, 0.05),
	}
	outputs := []*tensor.Tensor{query, gate, transposed, convInput, slice}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, accuracyExact)...)
}

func TestExecutorQwen35BlocksMatchReference(t *testing.T) {
	for _, architecture := range []string{"qwen35", "qwen35moe", "qwen3next", "qwen3next-legacy"} {
		for _, recurrent := range []bool{false, true} {
			if architecture == "qwen3next-legacy" && !recurrent {
				continue
			}
			name := architecture + "/attention"
			if recurrent {
				name = architecture + "/recurrent"
			}
			t.Run(name, func(t *testing.T) {
				builder := tensor.NewBuilder()
				spec := modeltest.Qwen35().Spec
				if architecture == "qwen35moe" || architecture == "qwen3next" || architecture == "qwen3next-legacy" {
					spec.Architecture = architecture
					if architecture == "qwen3next-legacy" {
						spec.Architecture = "qwen3next"
					}
					spec.ExpertCount = 4
					spec.ExpertUsedCount = 2
					spec.ExpertFeedForward = 6
					spec.SharedExpertFF = 10
					spec.ExpertWeightsScale = 1.25
				}
				input := floatInput(builder, "input", 8, 2)
				weights, feeds := qwen35ExecutorWeights(builder, spec, recurrent, spec.ExpertCount > 0)
				if architecture == "qwen3next-legacy" {
					legacyQKVZ := floatInput(builder, "ssm_in", 8, 12)
					feeds[legacyQKVZ] = patternedValue(legacyQKVZ.Shape, 61, 0.02, -0.03)
					weights.AttentionQKV = legacyQKVZ
					weights.AttentionGate = nil
				}
				feeds[input] = patternedValue(input.Shape, 17, 0.04, -0.08)
				var convState, ssmState *tensor.Tensor
				if recurrent {
					convState = floatInput(builder, "conv_state", 2, 8)
					ssmState = floatInput(builder, "ssm_state", 2, 2, 2, 1)
					feeds[convState] = patternedValue(convState.Shape, 7, 0.03, -0.02)
					feeds[ssmState] = patternedValue(ssmState.Shape, 11, 0.02, 0.01)
				}
				var result model.DenseBlockResult
				var err error
				if !recurrent && architecture != "qwen3next" {
					positions := [4][]uint32{{10, 11}, {20, 21}, {30, 31}, {40, 41}}
					result, err = buildCompiledLayer(compiledLayerOptions{
						Spec: spec, Weights: weights,
						Context: model.CachedBlockContext{
							Builder: builder, Input: input, Positions: positions[0], MultiPositions: &positions,
							Sequences: 1, CacheWrite: tensor.CacheWriteConcat,
						},
					})
				} else {
					result, err = buildCompiledLayer(compiledLayerOptions{
						Spec: spec, Weights: weights,
						Context: model.CachedBlockContext{
							Builder: builder, Input: input, Positions: []uint32{0, 1},
							PastKey: convState, PastValue: ssmState, Recurrent: recurrent,
							Sequences: 1, CacheWrite: tensor.CacheWriteConcat,
						},
					})
				}
				testcheck.NoError(t, err)
				outputs := []*tensor.Tensor{result.Output}
				outputs = append(outputs, result.Key, result.Value)
				checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 4e-5)...)
			})
		}
	}
}

func TestExecutorQwen35MTPMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := modeltest.Qwen35().Spec
	spec.Architecture = "qwen35moe"
	spec.NextNPredictLayers = 1
	program, err := compileFixtureModelPlan(spec, model.Weights{})
	testcheck.NoError(t, err)
	draft, err := program.DraftProgram(0)
	testcheck.NoError(t, err)
	token := floatInput(builder, "mtp_token", 8, 1)
	hidden := floatInput(builder, "mtp_hidden", 8, 1)
	embeddingNorm := floatInput(builder, "mtp_enorm", 8)
	hiddenNorm := floatInput(builder, "mtp_hnorm", 8)
	projection := floatInput(builder, "mtp_eh", 16, 8)
	weights, feeds := qwen35ExecutorWeights(builder, program.Spec(), false, false)
	maps.Copy(feeds, map[*tensor.Tensor]reference.Value{
		token:         patternedValue(token.Shape, 7, 0.03, -0.04),
		hidden:        patternedValue(hidden.Shape, 11, 0.04, 0.02),
		embeddingNorm: patternedValue(embeddingNorm.Shape, 5, 0.02, 0.8),
		hiddenNorm:    patternedValue(hiddenNorm.Shape, 3, 0.02, 0.9),
		projection:    patternedValue(projection.Shape, 17, 0.015, -0.05),
	})
	current, err := draft.BuildDraftInput(
		builder, token, hidden, embeddingNorm, hiddenNorm, projection,
	)
	testcheck.NoError(t, err)
	plan := draft.Layer()
	block, err := draft.Build(model.CachedBlockContext{
		Builder: builder, Input: current, Positions: []uint32{19}, Layer: plan.Layer,
		CacheWrite: tensor.CacheWriteConcat, Sequences: 1,
	}, weights)
	testcheck.NoError(t, err)
	outputNorm := floatInput(builder, "mtp_output_norm", 8)
	head := floatInput(builder, "mtp_head", 8, 17)
	feeds[outputNorm] = patternedValue(outputNorm.Shape, 5, 0.02, 0.85)
	feeds[head] = patternedValue(head.Shape, 23, 0.01, -0.03)
	logits, nextHidden, err := draft.BuildDraftOutputs(builder, block.Output, outputNorm, head)
	testcheck.NoError(t, err)
	outputs := []*tensor.Tensor{logits, nextHidden, block.Key, block.Value}
	checkCUDAGraph(t, feeds, uniformGraphChecks(outputs, 4e-5)...)
}

func TestExecutorKimiLinearKDABlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "kimi-linear", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 2,
		RopeDisabled: true, RopeDimensionCount: 2,
		KVLoRARank: 3}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1}, RecurrentSpec: model.RecurrentSpec{KDAHeadDim: 2, SSMConvKernel: 3, SSMInnerSize: 4},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		AttentionQ:      floatInput(builder, "q", 8, 4),
		AttentionK:      floatInput(builder, "k", 8, 4),
		AttentionV:      floatInput(builder, "v", 8, 4),
		AttentionOutput: floatInput(builder, "o", 4, 8),
		SSMQueryConv:    floatInput(builder, "cq", 3, 1, 4, 1),
		SSMKeyConv:      floatInput(builder, "ck", 3, 1, 4, 1),
		SSMValueConv:    floatInput(builder, "cv", 3, 1, 4, 1),
		SSMForgetA:      floatInput(builder, "fa", 8, 2),
		SSMForgetB:      floatInput(builder, "fb", 2, 4),
		SSMBeta:         floatInput(builder, "beta", 8, 2),
		SSMA:            floatInput(builder, "a", 1, 2, 1, 1),
		SSMTimeStep:     floatInput(builder, "dt", 4),
		SSMOutputGateA:  floatInput(builder, "ga", 8, 2),
		SSMOutputGateB:  floatInput(builder, "gb", 2, 4),
		SSMNorm:         floatInput(builder, "ssm_norm", 2),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	conv := floatInput(builder, "conv", 2, 12)
	state := floatInput(builder, "state", 2, 2, 2, 1)
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, []uint32{0, 1}, conv, state, 0, true,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                   patternedValue(input.Shape, 3, 0.08, -0.03),
		weights.AttentionNorm:   patternedValue(weights.AttentionNorm.Shape, 5, 0.02, 1),
		weights.SSMA:            patternedValue(weights.SSMA.Shape, 7, 0.01, -0.1),
		weights.SSMTimeStep:     patternedValue(weights.SSMTimeStep.Shape, 9, 0.02, 0.1),
		weights.SSMNorm:         patternedValue(weights.SSMNorm.Shape, 11, 0.02, 1),
		weights.FeedForwardNorm: patternedValue(weights.FeedForwardNorm.Shape, 13, 0.02, 1),
		conv:                    patternedValue(conv.Shape, 15, 0.02, -0.01),
		state:                   patternedValue(state.Shape, 17, 0.01, 0),
	}
	feedPatterns(feeds, 19, 0.025, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.SSMQueryConv, weights.SSMKeyConv, weights.SSMValueConv,
		weights.SSMForgetA, weights.SSMForgetB, weights.SSMBeta,
		weights.SSMOutputGateA, weights.SSMOutputGateB,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorRWKV6Qwen2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "rwkv6qwen2", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1}, RecurrentSpec: model.RecurrentSpec{WKVHeadSize: 4, TimeMixExtraDim: 3,
		TimeDecayExtraDim: 2},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:     floatInput(builder, "attn_norm", 8),
		TimeMixW1:         floatInput(builder, "mix_w1", 8, 15),
		TimeMixW2:         floatInput(builder, "mix_w2", 3, 8, 5),
		TimeMixLerpX:      floatInput(builder, "lerp_x", 8, 1, 1),
		TimeMixLerpFused:  floatInput(builder, "lerp", 8, 1, 1, 5),
		TimeMixDecay:      floatInput(builder, "decay", 8),
		TimeMixDecayW1:    floatInput(builder, "decay_w1", 8, 2),
		TimeMixDecayW2:    floatInput(builder, "decay_w2", 2, 8),
		TimeMixKey:        floatInput(builder, "key", 8, 4),
		TimeMixValue:      floatInput(builder, "value", 8, 4),
		TimeMixReceptance: floatInput(builder, "receptance", 8, 8),
		TimeMixGate:       floatInput(builder, "gate", 8, 8),
		TimeMixOutput:     floatInput(builder, "output", 8, 8),
		FeedForwardNorm:   floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:   floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:     floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:   floatInput(builder, "ffn_down", 12, 8),
	}
	shift := floatInput(builder, "shift", 8)
	state := floatInput(builder, "state", 4, 4, 2, 1)
	result := testcheck.Must(buildFixtureCachedBlock(builder, input, spec, weights, nil, shift, state, 0, false))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                    patternedValue(input.Shape, 3, 0.05, -0.02),
		weights.AttentionNorm:    patternedValue(weights.AttentionNorm.Shape, 5, 0.02, 1),
		weights.TimeMixLerpX:     patternedValue(weights.TimeMixLerpX.Shape, 7, 0.01, 0.2),
		weights.TimeMixLerpFused: patternedValue(weights.TimeMixLerpFused.Shape, 9, 0.01, 0.1),
		weights.TimeMixDecay:     patternedValue(weights.TimeMixDecay.Shape, 11, 0.02, -1),
		weights.FeedForwardNorm:  patternedValue(weights.FeedForwardNorm.Shape, 13, 0.02, 1),
		shift:                    patternedValue(shift.Shape, 15, 0.02, 0),
		state:                    patternedValue(state.Shape, 17, 0.01, 0),
	}
	feedPatterns(feeds, 19, 0.02, 0,
		weights.TimeMixW1, weights.TimeMixW2, weights.TimeMixDecayW1, weights.TimeMixDecayW2,
		weights.TimeMixKey, weights.TimeMixValue, weights.TimeMixReceptance,
		weights.TimeMixGate, weights.TimeMixOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorRWKV6BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "rwkv6", EmbeddingLength: 8, FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 2}, RecurrentSpec: model.RecurrentSpec{WKVHeadSize: 4, TimeMixExtraDim: 3,
		TimeDecayExtraDim: 2},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:        floatInput(builder, "attn_norm", 8),
		AttentionNormBias:    floatInput(builder, "attn_norm_bias", 8),
		AttentionNorm2:       floatInput(builder, "attn_norm_2", 8),
		AttentionNorm2Bias:   floatInput(builder, "attn_norm_2_bias", 8),
		TimeMixW1:            floatInput(builder, "mix_w1", 8, 15),
		TimeMixW2:            floatInput(builder, "mix_w2", 3, 8, 5),
		TimeMixLerpX:         floatInput(builder, "lerp_x", 8, 1, 1),
		TimeMixLerpFused:     floatInput(builder, "lerp", 8, 1, 1, 5),
		TimeMixFirst:         floatInput(builder, "first", 4, 2),
		TimeMixDecay:         floatInput(builder, "decay", 8),
		TimeMixDecayW1:       floatInput(builder, "decay_w1", 8, 2),
		TimeMixDecayW2:       floatInput(builder, "decay_w2", 2, 8),
		TimeMixKey:           floatInput(builder, "key", 8, 8),
		TimeMixValue:         floatInput(builder, "value", 8, 8),
		TimeMixReceptance:    floatInput(builder, "receptance", 8, 8),
		TimeMixGate:          floatInput(builder, "gate", 8, 8),
		TimeMixLN:            floatInput(builder, "mix_ln", 8),
		TimeMixLNBias:        floatInput(builder, "mix_ln_bias", 8),
		TimeMixOutput:        floatInput(builder, "output", 8, 8),
		ChannelMixLerpK:      floatInput(builder, "channel_lerp_k", 8, 1, 1),
		ChannelMixLerpR:      floatInput(builder, "channel_lerp_r", 8, 1, 1),
		ChannelMixKey:        floatInput(builder, "channel_key", 8, 12),
		ChannelMixValue:      floatInput(builder, "channel_value", 12, 8),
		ChannelMixReceptance: floatInput(builder, "channel_receptance", 8, 8),
	}
	shift := floatInput(builder, "shift", 8, 2)
	state := floatInput(builder, "state", 4, 4, 2, 1)
	result := testcheck.Must(buildFixtureCachedBlock(builder, input, spec, weights, nil, shift, state, 0, false))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                      patternedValue(input.Shape, 3, 0.05, -0.02),
		weights.AttentionNorm:      patternedValue(weights.AttentionNorm.Shape, 5, 0.02, 1),
		weights.AttentionNormBias:  patternedValue(weights.AttentionNormBias.Shape, 7, 0.01, 0),
		weights.AttentionNorm2:     patternedValue(weights.AttentionNorm2.Shape, 9, 0.02, 1),
		weights.AttentionNorm2Bias: patternedValue(weights.AttentionNorm2Bias.Shape, 11, 0.01, 0),
		weights.TimeMixLerpX:       patternedValue(weights.TimeMixLerpX.Shape, 13, 0.01, 0.2),
		weights.TimeMixLerpFused:   patternedValue(weights.TimeMixLerpFused.Shape, 15, 0.01, 0.1),
		weights.TimeMixFirst:       patternedValue(weights.TimeMixFirst.Shape, 17, 0.01, 0.2),
		weights.TimeMixDecay:       patternedValue(weights.TimeMixDecay.Shape, 19, 0.02, -1),
		weights.TimeMixLN:          patternedValue(weights.TimeMixLN.Shape, 21, 0.02, 1),
		weights.TimeMixLNBias:      patternedValue(weights.TimeMixLNBias.Shape, 23, 0.01, 0),
		weights.ChannelMixLerpK:    patternedValue(weights.ChannelMixLerpK.Shape, 25, 0.01, 0.2),
		weights.ChannelMixLerpR:    patternedValue(weights.ChannelMixLerpR.Shape, 27, 0.01, 0.2),
		shift:                      patternedValue(shift.Shape, 29, 0.02, 0),
		state:                      patternedValue(state.Shape, 31, 0.01, 0),
	}
	feedPatterns(feeds, 33, 0.02, 0,
		weights.TimeMixW1, weights.TimeMixW2, weights.TimeMixDecayW1, weights.TimeMixDecayW2,
		weights.TimeMixKey, weights.TimeMixValue, weights.TimeMixReceptance, weights.TimeMixGate,
		weights.TimeMixOutput, weights.ChannelMixKey, weights.ChannelMixValue, weights.ChannelMixReceptance,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 1e-3},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorRWKV7OpsMatchReference(t *testing.T) {
	builder := tensor.NewBuilder()
	shape := tensor.MustShape(4, 2, 3, 1)
	receptance := builder.Input("receptance", dtype.F32, shape)
	decay := builder.Input("decay", dtype.F32, shape)
	key := builder.Input("key", dtype.F32, shape)
	value := builder.Input("value", dtype.F32, shape)
	a := builder.Input("a", dtype.F32, shape)
	bVector := builder.Input("b", dtype.F32, shape)
	state := floatInput(builder, "state", 4, 4, 2, 1)
	packed := builder.WKV7(receptance, decay, key, value, a, bVector, state)
	reduced := builder.SumRows(builder.Multiply(key, receptance))
	feeds := map[*tensor.Tensor]reference.Value{
		receptance: patternedValue(shape, 3, 0.02, 0.1),
		decay:      patternedValue(shape, 5, 0.01, 0.8),
		key:        patternedValue(shape, 7, 0.02, -0.1),
		value:      patternedValue(shape, 9, 0.02, 0.05),
		a:          patternedValue(shape, 11, 0.01, 0.02),
		bVector:    patternedValue(shape, 13, 0.01, -0.03),
		state:      patternedValue(state.Shape, 15, 0.01, 0.04),
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: packed, tolerance: 1e-5},
		graphOutputCheck{output: reduced, tolerance: 1e-6},
	)
}

func TestExecutorKimiLinearMLABlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "kimi-linear", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 2,
		RopeDisabled: true, RopeDimensionCount: 2,
		KVLoRARank: 3}, MoESpec: model.MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2,
		ExpertFeedForward: 6, SharedExpertFF: 6, ExpertGatingFunc: 2,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "attn_norm", 8),
		AttentionQ:             floatInput(builder, "q", 8, 8),
		AttentionKVAMQA:        floatInput(builder, "kva", 8, 5),
		AttentionKVANorm:       floatInput(builder, "kva_norm", 3),
		AttentionKB:            floatInput(builder, "kb", 2, 3, 2),
		AttentionVB:            floatInput(builder, "vb", 3, 2, 2),
		AttentionOutput:        floatInput(builder, "o", 4, 8),
		FeedForwardNorm:        floatInput(builder, "ffn_norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardGateExperts: floatInput(builder, "eg", 8, 6, 4),
		FeedForwardUpExperts:   floatInput(builder, "eu", 8, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "ed", 6, 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "eb", 4),
		FeedForwardSharedGate:  floatInput(builder, "sg", 8, 6),
		FeedForwardSharedUp:    floatInput(builder, "su", 8, 6),
		FeedForwardSharedDown:  floatInput(builder, "sd", 6, 8),
	}
	result := testcheck.Must(buildFixtureCachedBlock(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 1, false,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input:                         patternedValue(input.Shape, 3, 0.08, -0.03),
		weights.AttentionNorm:         patternedValue(weights.AttentionNorm.Shape, 5, 0.02, 1),
		weights.AttentionKVANorm:      patternedValue(weights.AttentionKVANorm.Shape, 7, 0.02, 1),
		weights.FeedForwardNorm:       patternedValue(weights.FeedForwardNorm.Shape, 9, 0.02, 1),
		weights.FeedForwardExpertBias: {Shape: weights.FeedForwardExpertBias.Shape, Data: []float32{0.1, -0.2, 0.3, -0.1}},
	}
	feedPatterns(feeds, 11, 0.025, 0,
		weights.AttentionQ, weights.AttentionKVAMQA, weights.AttentionKB, weights.AttentionVB,
		weights.AttentionOutput, weights.FeedForwardRouter, weights.FeedForwardGateExperts,
		weights.FeedForwardUpExperts, weights.FeedForwardDownExperts,
		weights.FeedForwardSharedGate, weights.FeedForwardSharedUp, weights.FeedForwardSharedDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 8e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}

func TestExecutorRoPEMultiMatchesReference(t *testing.T) {
	for _, tc := range []struct {
		name        string
		interleaved bool
		sections    [4]int32
		layout      tensor.RoPELayout
	}{
		{"contiguous", false, [4]int32{2, 2, 2, 2}, tensor.RoPELayoutNormal},
		{"interleaved", true, [4]int32{2, 2, 2, 2}, tensor.RoPELayoutNormal},
		{"extra and wrap", true, [4]int32{1, 1, 1, 1}, tensor.RoPELayoutNormal},
		{"uneven", true, [4]int32{3, 1, 2, 0}, tensor.RoPELayoutNormal},
		{"split-half contiguous", false, [4]int32{2, 2, 2, 2}, tensor.RoPELayoutNeoX},
		{"split-half interleaved", true, [4]int32{2, 2, 2, 2}, tensor.RoPELayoutNeoX},
		{"split-half extra and wrap", true, [4]int32{1, 1, 1, 1}, tensor.RoPELayoutNeoX},
		{"split-half uneven", true, [4]int32{3, 1, 2, 0}, tensor.RoPELayoutNeoX},
	} {
		t.Run(tc.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			input := floatInput(builder, "input", 20, 3, 4, 2)
			positions := [4][]uint32{
				{0, 1, 2, 3}, {3, 5, 7, 9}, {2, 4, 6, 8}, {11, 13, 17, 19},
			}
			output := builder.RoPEWithOptions(input, tensor.RoPEOptions{
				Layout:         tc.layout,
				MultiPositions: &positions, Sections: tc.sections, InterleavedSections: tc.interleaved,
				RotaryDimensions: 16, FrequencyBase: 1_000_000, FrequencyScale: 0.25,
			})
			testcheck.NoError(t, builder.Err())
			feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 17, 0.08, -0.2)}
			checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 2e-6})
		})
	}
}

func qwen35ExecutorWeights(
	builder *tensor.Builder,
	spec model.Spec,
	recurrent bool,
	routed bool,
) (model.LayerGraphWeights, map[*tensor.Tensor]reference.Value) {
	feeds := make(map[*tensor.Tensor]reference.Value)
	seed := 1
	input := func(name string, shape tensor.Shape, scale, bias float32) *tensor.Tensor {
		node := builder.Input(name, dtype.F32, shape)
		feeds[node] = patternedValue(shape, seed, scale, bias)
		seed += 2
		return node
	}
	embedding := uint64(spec.EmbeddingLength)
	result := model.LayerGraphWeights{
		AttentionNorm: input("attn_norm", tensor.MustShape(embedding), 0.03, 0.9),
		FeedForwardNorm: input(
			"post_attention_norm",
			tensor.MustShape(embedding),
			0.03,
			0.9,
		),
	}
	if routed {
		expertWidth := uint64(spec.ExpertFeedForward)
		experts := uint64(spec.ExpertCount)
		sharedWidth := uint64(spec.SharedExpertFF)
		result.FeedForwardRouter = input(
			"ffn_router", tensor.MustShape(embedding, experts), 0.03, -0.02,
		)
		result.FeedForwardGateUpExperts = input(
			"ffn_gate_up_exps",
			tensor.MustShape(embedding, 2*expertWidth, experts),
			0.02,
			-0.03,
		)
		result.FeedForwardDownExperts = input(
			"ffn_down_exps",
			tensor.MustShape(expertWidth, embedding, experts),
			0.02,
			0.01,
		)
		result.FeedForwardSharedRouter = input(
			"ffn_shared_router", tensor.MustShape(embedding), 0.03, -0.01,
		)
		result.FeedForwardSharedGate = input(
			"ffn_shared_gate", tensor.MustShape(embedding, sharedWidth), 0.02, -0.02,
		)
		result.FeedForwardSharedUp = input(
			"ffn_shared_up", tensor.MustShape(embedding, sharedWidth), 0.02, 0.01,
		)
		result.FeedForwardSharedDown = input(
			"ffn_shared_down", tensor.MustShape(sharedWidth, embedding), 0.02, -0.01,
		)
	} else {
		feedForward := uint64(spec.FeedForwardLength)
		result.FeedForwardGate = input(
			"ffn_gate", tensor.MustShape(embedding, feedForward), 0.025, -0.04,
		)
		result.FeedForwardUp = input(
			"ffn_up", tensor.MustShape(embedding, feedForward), 0.02, 0.03,
		)
		result.FeedForwardDown = input(
			"ffn_down", tensor.MustShape(feedForward, embedding), 0.02, -0.01,
		)
	}
	if !recurrent {
		headWidth := uint64(spec.KeyLength)
		result.AttentionQ = input(
			"attn_q",
			tensor.MustShape(embedding, 2*uint64(spec.HeadCount)*headWidth),
			0.02,
			-0.03,
		)
		result.AttentionK = input(
			"attn_k",
			tensor.MustShape(embedding, uint64(spec.HeadCountKV)*headWidth),
			0.02,
			0.01,
		)
		result.AttentionV = input(
			"attn_v",
			tensor.MustShape(embedding, uint64(spec.HeadCountKV)*uint64(spec.ValueLength)),
			0.025,
			-0.02,
		)
		result.AttentionOutput = input(
			"attn_output",
			tensor.MustShape(embedding, embedding),
			0.02,
			0.01,
		)
		result.AttentionQNorm = input("attn_q_norm", tensor.MustShape(headWidth), 0.02, 0.95)
		result.AttentionKNorm = input("attn_k_norm", tensor.MustShape(headWidth), 0.02, 0.95)
		return result, feeds
	}
	stateWidth := uint64(spec.SSMStateSize)
	keyDimension := stateWidth * uint64(spec.SSMGroupCount)
	valueDimension := uint64(spec.SSMInnerSize)
	channels := 2*keyDimension + valueDimension
	valueHeads := uint64(spec.SSMTimeStepRank)
	result.AttentionQKV = input(
		"attn_qkv",
		tensor.MustShape(embedding, channels),
		0.025,
		-0.03,
	)
	result.AttentionGate = input(
		"attn_gate",
		tensor.MustShape(embedding, valueDimension),
		0.02,
		0.01,
	)
	result.SSMConv1D = input(
		"ssm_conv1d",
		tensor.MustShape(uint64(spec.SSMConvKernel), channels),
		0.03,
		-0.02,
	)
	result.SSMTimeStep = input("ssm_dt", tensor.MustShape(valueHeads), 0.02, -0.1)
	result.SSMA = input("ssm_a", tensor.MustShape(valueHeads), 0.01, -0.5)
	result.SSMBeta = input(
		"ssm_beta",
		tensor.MustShape(embedding, valueHeads),
		0.025,
		0.02,
	)
	result.SSMAlpha = input(
		"ssm_alpha",
		tensor.MustShape(embedding, valueHeads),
		0.02,
		-0.01,
	)
	if spec.Architecture == "qwen3next" {
		result.SSMBeta = nil
		result.SSMAlpha = nil
		result.SSMBetaAlpha = input(
			"ssm_ba", tensor.MustShape(embedding, 2*valueHeads), 0.02, -0.01,
		)
	}
	result.SSMNorm = input("ssm_norm", tensor.MustShape(stateWidth), 0.02, 0.95)
	result.SSMOutput = input(
		"ssm_out",
		tensor.MustShape(valueDimension, embedding),
		0.025,
		-0.01,
	)
	return result, feeds
}

func TestExecutorEmbeddingBroadcastSwiGLUAndRoPEMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	table := floatInput(builder, "table", 4, 3)
	weight := floatInput(builder, "weight", 4)
	up := floatInput(builder, "up", 4, 2)
	embedding := builder.GetRows(table, []uint32{2, 0})
	swiglu := builder.SwiGLU(builder.WeightedRMSNorm(embedding, weight, 1e-5), up)
	ropeInput := floatInput(builder, "rope", 4, 1, 2)
	ropeFactors := floatInput(builder, "rope_factors", 2)
	rope := builder.RoPEWithOptions(ropeInput, tensor.RoPEOptions{Layout: tensor.RoPELayoutNeoX, Positions: []uint32{0, 17}, RotaryDimensions: 4, FrequencyBase: 1_000_000, FrequencyScale: 1})
	normalRope := builder.RoPEWithOptions(ropeInput, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: []uint32{0, 17}, RotaryDimensions: 4, FrequencyBase: 1_000_000, FrequencyScale: 1})
	factoredRope := builder.RoPEWithOptions(
		ropeInput, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: []uint32{0, 17}, FrequencyFactors: ropeFactors, RotaryDimensions: 4, FrequencyBase: 1_000_000, FrequencyScale: 0.25})

	factoredYaRNRope := builder.RoPEWithOptions(
		ropeInput, tensor.RoPEOptions{Layout: tensor.RoPELayoutNormal, Positions: []uint32{0, 17}, FrequencyFactors: ropeFactors, RotaryDimensions: 4, OriginalContext: 8, FrequencyBase: 10_000, FrequencyScale: 0.25, YaRN: true, ExtFactor: 1, AttentionFactor: 0.9, BetaFast: 16, BetaSlow: 2})

	yarnRope := builder.RoPEWithOptions(ropeInput, tensor.RoPEOptions{
		Layout: tensor.RoPELayoutNeoX, Positions: []uint32{0, 17}, RotaryDimensions: 4,
		OriginalContext: 8, FrequencyBase: 10_000, FrequencyScale: 0.25,
		YaRN: true, ExtFactor: 1, AttentionFactor: 1, BetaFast: 32, BetaSlow: 1,
	})
	testcheck.NoError(t, builder.Err())
	tableValue, _ := reference.NewValue(table.Shape, []float32{
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12,
	})
	weightValue, _ := reference.NewValue(weight.Shape, []float32{1, 2, 3, 4})
	upValue, _ := reference.NewValue(up.Shape, []float32{1, 2, 3, 4, 4, 3, 2, 1})
	ropeValue, _ := reference.NewValue(ropeInput.Shape, []float32{
		1, 2, 3, 4,
		-1, -2, -3, -4,
	})
	ropeFactorValue, _ := reference.NewValue(ropeFactors.Shape, []float32{1, 8})
	feeds := map[*tensor.Tensor]reference.Value{
		table:       tableValue,
		weight:      weightValue,
		up:          upValue,
		ropeInput:   ropeValue,
		ropeFactors: ropeFactorValue,
	}
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: embedding, tolerance: accuracyExact},
		graphOutputCheck{output: swiglu, tolerance: 3e-5},
		graphOutputCheck{output: rope, tolerance: 3e-5},
		graphOutputCheck{output: normalRope, tolerance: 3e-5},
		graphOutputCheck{output: factoredRope, tolerance: 3e-5},
		graphOutputCheck{output: factoredYaRNRope, tolerance: 3e-5},
		graphOutputCheck{output: yarnRope, tolerance: 3e-5},
	)
}

func TestExecutorDenseQwen3BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "qwen3",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 1_000_000},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := model.LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", 8),
		AttentionQ:          floatInput(builder, "attn_q", 8, 8),
		AttentionK:          floatInput(builder, "attn_k", 8, 4),
		AttentionV:          floatInput(builder, "attn_v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		AttentionQNorm:      floatInput(builder, "attn_q_norm", 4),
		AttentionKNorm:      floatInput(builder, "attn_k_norm", 4),
		AttentionQBias:      floatInput(builder, "attn_q_bias", 8),
		AttentionKBias:      floatInput(builder, "attn_k_bias", 4),
		AttentionVBias:      floatInput(builder, "attn_v_bias", 4),
		AttentionOutputBias: floatInput(builder, "attn_output_bias", 8),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardGateBias: floatInput(builder, "ffn_gate_bias", 12),
		FeedForwardUpBias:   floatInput(builder, "ffn_up_bias", 12),
		FeedForwardDownBias: floatInput(builder, "ffn_down_bias", 8),
	}
	output := testcheck.Must(buildFixtureDenseBlock(builder, input, spec, weights, []uint32{0, 1, 2}))(t)
	feeds := make(map[*tensor.Tensor]reference.Value)
	feeds[input] = patternedValue(input.Shape, 1, 0.25, 0)
	feedPatterns(feeds, 2, 0.08, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 13, 0.03, 1,
		weights.AttentionNorm,
		weights.AttentionQNorm,
		weights.AttentionKNorm,
		weights.FeedForwardNorm,
	)
	feedPatterns(feeds, 20, 0.02, -0.01,
		weights.AttentionQBias,
		weights.AttentionKBias,
		weights.AttentionVBias,
		weights.AttentionOutputBias,
		weights.FeedForwardGateBias,
		weights.FeedForwardUpBias,
		weights.FeedForwardDownBias,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: output, tolerance: 3e-4})
}

func TestExecutorDenseOLMo2BlockMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "olmo2",
		BlockCount:        4,
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: model.AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000,
		RopeFrequencySWA:  10000,

		SlidingWindow:  2,
		SlidingPattern: 4},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionQ:          floatInput(builder, "attn_q", 8, 8),
		AttentionK:          floatInput(builder, "attn_k", 8, 4),
		AttentionV:          floatInput(builder, "attn_v", 8, 4),
		AttentionOutput:     floatInput(builder, "attn_output", 8, 8),
		AttentionQNorm:      floatInput(builder, "attn_q_norm", 8),
		AttentionKNorm:      floatInput(builder, "attn_k_norm", 4),
		AttentionPostNorm:   floatInput(builder, "post_attention_norm", 8),
		FeedForwardGate:     floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:       floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown:     floatInput(builder, "ffn_down", 12, 8),
		FeedForwardPostNorm: floatInput(builder, "post_ffw_norm", 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder,
		input,
		spec,
		weights,
		[]uint32{0, 1},
		nil,
		nil,
		0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{
		input: patternedValue(input.Shape, 1, 0.2, 0),
	}
	feedPatterns(feeds, 2, 0.06, 0,
		weights.AttentionQ,
		weights.AttentionK,
		weights.AttentionV,
		weights.AttentionOutput,
		weights.FeedForwardGate,
		weights.FeedForwardUp,
		weights.FeedForwardDown,
	)
	feedPatterns(feeds, 11, 0.03, 1,
		weights.AttentionQNorm,
		weights.AttentionKNorm,
		weights.AttentionPostNorm,
		weights.FeedForwardPostNorm,
	)
	checkCUDAGraph(t, feeds, graphOutputCheck{output: result.Output, tolerance: 3e-4})
}

func TestExecutorDenseOLMoClampedQKVMatchesReference(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := model.Spec{CommonSpec: model.CommonSpec{Architecture: "olmo", EmbeddingLength: 8, FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: model.AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeFrequencyBase: 10000, AttentionClamp: 0.25},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := model.LayerGraphWeights{
		AttentionQ:      floatInput(builder, "attn_q", 8, 8),
		AttentionK:      floatInput(builder, "attn_k", 8, 4),
		AttentionV:      floatInput(builder, "attn_v", 8, 4),
		AttentionOutput: floatInput(builder, "attn_output", 8, 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0,
	))(t)
	feeds := map[*tensor.Tensor]reference.Value{input: patternedValue(input.Shape, 1, 0.2, 0)}
	feedPatterns(feeds, 2, 0.08, 0,
		weights.AttentionQ, weights.AttentionK, weights.AttentionV, weights.AttentionOutput,
		weights.FeedForwardGate, weights.FeedForwardUp, weights.FeedForwardDown,
	)
	checkCUDAGraph(t, feeds,
		graphOutputCheck{output: result.Output, tolerance: 4e-4},
		graphOutputCheck{output: result.Key, tolerance: 5e-5},
		graphOutputCheck{output: result.Value, tolerance: 5e-5},
	)
}
