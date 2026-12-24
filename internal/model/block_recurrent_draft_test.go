package model

import (
	"overgo/internal/tensor"
	"overgo/internal/testcheck"

	"overgo/internal/tensor/dtype"

	"testing"
)

func TestBuildKimiLinearKDAAndMLABlocks(t *testing.T) {
	spec := Spec{CommonSpec: CommonSpec{Architecture: "kimi-linear", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 2,
		RopeDisabled: true, RopeDimensionCount: 2,
		KVLoRARank: 3}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		SharedExpertFF: 6, LeadingDenseBlocks: 1, ExpertGatingFunc: expertGatingSigmoid,
		ExpertWeightsScale: 1.25, ExpertWeightsNorm: true}, RecurrentSpec: RecurrentSpec{KDAHeadDim: 2, SSMConvKernel: 3, SSMInnerSize: 4},
	}
	t.Run("kda", func(t *testing.T) {
		builder := tensor.NewBuilder()
		input := floatInput(builder, "input", 8, 2)
		weights := kimiLinearCommonInputs(builder, spec, false)
		weights.AttentionQ = floatInput(builder, "q", 8, 4)
		weights.AttentionK = floatInput(builder, "k", 8, 4)
		weights.AttentionV = floatInput(builder, "v", 8, 4)
		weights.AttentionOutput = floatInput(builder, "o", 4, 8)
		weights.SSMQueryConv = floatInput(builder, "cq", 3, 1, 4, 1)
		weights.SSMKeyConv = floatInput(builder, "ck", 3, 1, 4, 1)
		weights.SSMValueConv = floatInput(builder, "cv", 3, 1, 4, 1)
		weights.SSMForgetA = floatInput(builder, "fa", 8, 2)
		weights.SSMForgetB = floatInput(builder, "fb", 2, 4)
		weights.SSMBeta = floatInput(builder, "beta", 8, 2)
		weights.SSMA = floatInput(builder, "a", 1, 2, 1, 1)
		weights.SSMTimeStep = floatInput(builder, "dt", 4)
		weights.SSMOutputGateA = floatInput(builder, "ga", 8, 2)
		weights.SSMOutputGateB = floatInput(builder, "gb", 2, 4)
		weights.SSMNorm = floatInput(builder, "ssm_norm", 2)
		conv := floatInput(builder, "conv", 2, 12)
		state := floatInput(builder, "state", 2, 2, 2, 1)
		result := testcheck.Must(buildFixtureLayerWithPlan(
			builder, input, spec, weights, []uint32{0, 1}, conv, state,
			bindFixtureSpec(spec).PlanLayer(0, true),
		))(t)
		if !result.Output.Shape.Equal(input.Shape) || !result.Key.Shape.Equal(conv.Shape) || !result.Value.Shape.Equal(state.Shape) {
			t.Fatalf("unexpected KDA result: %+v", result)
		}
		nodes := testcheck.Must(tensor.Topological(result.Output, result.Key, result.Value))(t)
		var convolutions, delta, rope int
		for _, node := range nodes {
			if node.Op == tensor.OpSSMConv {
				convolutions++
			}
			if node.Op == tensor.OpGatedDeltaNet {
				delta++
			}
			if node.Op == tensor.OpRoPENormal || node.Op == tensor.OpRoPENeoX {
				rope++
			}
		}
		if convolutions != 3 || delta != 1 || rope != 0 {
			t.Fatalf("KDA ops: convolution=%d delta=%d rope=%d", convolutions, delta, rope)
		}
	})
	t.Run("mla", func(t *testing.T) {
		builder := tensor.NewBuilder()
		input := floatInput(builder, "input", 8, 2)
		weights := kimiLinearCommonInputs(builder, spec, true)
		weights.AttentionQ = floatInput(builder, "q", 8, 8)
		weights.AttentionKVAMQA = floatInput(builder, "kva", 8, 5)
		weights.AttentionKVANorm = floatInput(builder, "kva_norm", 3)
		weights.AttentionKB = floatInput(builder, "kb", 2, 3, 2)
		weights.AttentionVB = floatInput(builder, "vb", 3, 2, 2)
		weights.AttentionOutput = floatInput(builder, "o", 4, 8)
		result := testcheck.Must(buildFixtureLayerWithPlan(
			builder, input, spec, weights, []uint32{0, 1}, nil, nil,
			bindFixtureSpec(spec).PlanLayer(1, false),
		))(t)
		if !result.Key.Shape.Equal(tensor.MustShape(5, 1, 2)) || !result.Value.Shape.Equal(tensor.MustShape(3, 1, 2)) {
			t.Fatalf("unexpected MLA cache: %v %v", result.Key.Shape, result.Value.Shape)
		}
		nodes := testcheck.Must(tensor.Topological(result.Output, result.Key, result.Value))(t)
		var moe, rope int
		for _, node := range nodes {
			if node.Op == tensor.OpMoE {
				moe++
			}
			if node.Op == tensor.OpRoPENormal || node.Op == tensor.OpRoPENeoX {
				rope++
			}
		}
		if moe != 1 || rope != 0 {
			t.Fatalf("MLA ops: MoE=%d RoPE=%d", moe, rope)
		}
	})
}

func TestBuildRWKV6Qwen2Block(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "rwkv6qwen2", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1}, RecurrentSpec: RecurrentSpec{WKVHeadSize: 4, TimeMixExtraDim: 3,
		TimeDecayExtraDim: 2, RescaleEvery: 1},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := LayerGraphWeights{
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
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, nil, shift, state, 0))(t)
	if !result.Output.Shape.Equal(input.Shape) || !result.Key.Shape.Equal(shift.Shape) || !result.Value.Shape.Equal(state.Shape) {
		t.Fatalf("unexpected WKV6-Qwen2 result: %+v", result)
	}
	nodes := testcheck.Must(tensor.Topological(result.Output, result.Key, result.Value))(t)
	var gla, tanh, exponential int
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpGatedLinearAttention:
			gla++
		case tensor.OpTanh:
			tanh++
		case tensor.OpExp:
			exponential++
		}
	}
	if gla != 1 || tanh != 2 || exponential != 2 {
		t.Fatalf("WKV6-Qwen2 ops: GLA=%d tanh=%d exp=%d", gla, tanh, exponential)
	}
}

func TestBuildRWKV6Block(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "rwkv6", EmbeddingLength: 8, FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2}, RecurrentSpec: RecurrentSpec{WKVHeadSize: 4, TimeMixExtraDim: 3,
		TimeDecayExtraDim: 2, RescaleEvery: 1},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := LayerGraphWeights{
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
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, nil, shift, state, 0))(t)
	if !result.Output.Shape.Equal(input.Shape) || !result.Key.Shape.Equal(shift.Shape) || !result.Value.Shape.Equal(state.Shape) {
		t.Fatalf("unexpected WKV6 result: %+v", result)
	}
	nodes := testcheck.Must(tensor.Topological(result.Output, result.Key, result.Value))(t)
	var wkv, layerNorm, reluSquared int
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpWKV6:
			wkv++
		case tensor.OpLayerNorm:
			layerNorm++
		case tensor.OpReLUSquared:
			reluSquared++
		}
	}
	if wkv != 1 || layerNorm != 3 || reluSquared != 1 {
		t.Fatalf("WKV6 ops: WKV=%d LayerNorm=%d ReLU2=%d", wkv, layerNorm, reluSquared)
	}
}

func TestBuildRWKV7BlockValueResidual(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "rwkv7", EmbeddingLength: 8, FeedForwardLength: 12,

		LayerNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2}, RecurrentSpec: RecurrentSpec{WKVHeadSize: 4, TokenShiftCount: 2,
		DecayLoRARank: 3, ICLRLoRARank: 2, ValueMixLoRARank: 3, GateLoRARank: 2},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := rwkv7GraphWeights(builder, spec, true)
	shift := floatInput(builder, "shift", 8, 2)
	state := floatInput(builder, "state", 4, 4, 2, 1)
	first := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, nil, shift, state, 0))(t)
	if first.Auxiliary == nil || !first.Auxiliary.Shape.Equal(input.Shape) ||
		!first.Output.Shape.Equal(input.Shape) || !first.Key.Shape.Equal(shift.Shape) || !first.Value.Shape.Equal(state.Shape) {
		t.Fatalf("unexpected WKV7 first-layer result: %+v", first)
	}
	weights.PerLayerInput = builder.Input("first_value", dtype.F32, input.Shape)
	second := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, nil, shift, state, 1))(t)
	if second.Auxiliary != nil {
		t.Fatalf("unexpected WKV7 later-layer auxiliary: %+v", second.Auxiliary)
	}
	nodes := testcheck.Must(tensor.Topological(first.Output, first.Key, first.Value, first.Auxiliary, second.Output))(t)
	var wkv, sumRows int
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpWKV7:
			wkv++
		case tensor.OpSumRows:
			sumRows++
		}
	}
	if wkv != 2 || sumRows != 2 {
		t.Fatalf("WKV7 ops: WKV=%d SumRows=%d", wkv, sumRows)
	}
}

func TestBuildARWKV7UngatedBlock(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "arwkv7", EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2}, RecurrentSpec: RecurrentSpec{WKVHeadSize: 4, TokenShiftCount: 1,
		DecayLoRARank: 3, ICLRLoRARank: 2, ValueMixLoRARank: 3},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := rwkv7GraphWeights(builder, spec, false)
	shift := floatInput(builder, "shift", 8, 1)
	state := floatInput(builder, "state", 4, 4, 2, 1)
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, nil, shift, state, 0))(t)
	if result.Auxiliary == nil || !result.Output.Shape.Equal(input.Shape) || !result.Key.Shape.Equal(shift.Shape) {
		t.Fatalf("unexpected ARWKV7 result: %+v", result)
	}
	nodes := testcheck.Must(tensor.Topological(result.Output, result.Key, result.Value, result.Auxiliary))(t)
	for _, node := range nodes {
		if node.Op == tensor.OpLayerNorm {
			t.Fatal("ungated ARWKV7 unexpectedly uses time group normalization")
		}
	}
}

func rwkv7GraphWeights(builder *tensor.Builder, spec Spec, classic bool) LayerGraphWeights {
	embedding := uint64(spec.EmbeddingLength)
	lerps := uint64(5)
	if spec.GateLoRARank > 0 {
		lerps = 6
	}
	weights := LayerGraphWeights{
		AttentionNorm:     floatInput(builder, "attn_norm", embedding),
		TimeMixW0:         floatInput(builder, "mix_w0", embedding),
		TimeMixW1:         floatInput(builder, "mix_w1", embedding, uint64(spec.DecayLoRARank)),
		TimeMixW2:         floatInput(builder, "mix_w2", uint64(spec.DecayLoRARank), embedding),
		TimeMixA0:         floatInput(builder, "mix_a0", embedding),
		TimeMixA1:         floatInput(builder, "mix_a1", embedding, uint64(spec.ICLRLoRARank)),
		TimeMixA2:         floatInput(builder, "mix_a2", uint64(spec.ICLRLoRARank), embedding),
		TimeMixV0:         floatInput(builder, "mix_v0", embedding),
		TimeMixV1:         floatInput(builder, "mix_v1", embedding, uint64(spec.ICLRLoRARank)),
		TimeMixV2:         floatInput(builder, "mix_v2", uint64(spec.ICLRLoRARank), embedding),
		TimeMixLerpFused:  floatInput(builder, "lerp", embedding, 1, 1, lerps),
		TimeMixKK:         floatInput(builder, "mix_kk", embedding),
		TimeMixKA:         floatInput(builder, "mix_ka", embedding),
		TimeMixRK:         floatInput(builder, "mix_rk", embedding),
		TimeMixKey:        floatInput(builder, "key", embedding, embedding),
		TimeMixValue:      floatInput(builder, "value", embedding, embedding),
		TimeMixReceptance: floatInput(builder, "receptance", embedding, embedding),
		TimeMixOutput:     floatInput(builder, "output", embedding, embedding),
	}
	if spec.GateLoRARank > 0 {
		weights.TimeMixG1 = floatInput(builder, "mix_g1", embedding, uint64(spec.GateLoRARank))
		weights.TimeMixG2 = floatInput(builder, "mix_g2", uint64(spec.GateLoRARank), embedding)
	}
	if classic {
		weights.AttentionNormBias = floatInput(builder, "attn_norm_bias", embedding)
		weights.AttentionNorm2 = floatInput(builder, "attn_norm_2", embedding)
		weights.AttentionNorm2Bias = floatInput(builder, "attn_norm_2_bias", embedding)
		weights.TimeMixLN = floatInput(builder, "mix_ln", embedding)
		weights.TimeMixLNBias = floatInput(builder, "mix_ln_bias", embedding)
		weights.ChannelMixLerpK = floatInput(builder, "channel_lerp", embedding, 1, 1)
		weights.ChannelMixKey = floatInput(builder, "channel_key", embedding, uint64(spec.FeedForwardLength))
		weights.ChannelMixValue = floatInput(builder, "channel_value", uint64(spec.FeedForwardLength), embedding)
	} else {
		weights.FeedForwardNorm = floatInput(builder, "ffn_norm", embedding)
		weights.FeedForwardGate = floatInput(builder, "ffn_gate", embedding, uint64(spec.FeedForwardLength))
		weights.FeedForwardUp = floatInput(builder, "ffn_up", embedding, uint64(spec.FeedForwardLength))
		weights.FeedForwardDown = floatInput(builder, "ffn_down", uint64(spec.FeedForwardLength), embedding)
	}
	return weights
}

func kimiLinearCommonInputs(builder *tensor.Builder, spec Spec, moe bool) LayerGraphWeights {
	weights := LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", 8),
		FeedForwardNorm: floatInput(builder, "ffn_norm", 8),
		FeedForwardGate: floatInput(builder, "ffn_gate", 8, 12),
		FeedForwardUp:   floatInput(builder, "ffn_up", 8, 12),
		FeedForwardDown: floatInput(builder, "ffn_down", 12, 8),
	}
	if !moe {
		return weights
	}
	weights.FeedForwardGate = nil
	weights.FeedForwardUp = nil
	weights.FeedForwardDown = nil
	weights.FeedForwardRouter = floatInput(builder, "router", 8, 4)
	weights.FeedForwardGateExperts = floatInput(builder, "eg", 8, 6, 4)
	weights.FeedForwardUpExperts = floatInput(builder, "eu", 8, 6, 4)
	weights.FeedForwardDownExperts = floatInput(builder, "ed", 6, 8, 4)
	weights.FeedForwardExpertBias = floatInput(builder, "eb", 4)
	weights.FeedForwardSharedGate = floatInput(builder, "sg", 8, 6)
	weights.FeedForwardSharedUp = floatInput(builder, "su", 8, 6)
	weights.FeedForwardSharedDown = floatInput(builder, "sd", 6, 8)
	return weights
}

func TestCompiledEncoderBlockUsesRelativeAttention(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "t5encoder",
		BlockCount:        1,
		EmbeddingLength:   8,
		FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: AttentionSpec{HeadCount: 2,
		HeadCountKV: 2,
		KeyLength:   4,
		ValueLength: 4}, EncoderSpec: EncoderSpec{RelativeBuckets: 4},
	}
	input := floatInput(builder, "input", 8, 3)
	weights := LayerGraphWeights{
		AttentionNorm:         floatInput(builder, "attn_norm", 8),
		AttentionQ:            floatInput(builder, "attn_q", 8, 8),
		AttentionK:            floatInput(builder, "attn_k", 8, 8),
		AttentionV:            floatInput(builder, "attn_v", 8, 8),
		AttentionOutput:       floatInput(builder, "attn_o", 8, 8),
		AttentionRelativeBias: floatInput(builder, "attn_rel_b", 2, 4),
		FeedForwardNorm:       floatInput(builder, "ffn_norm", 8),
		FeedForwardGate:       floatInput(builder, "ffn_gate", 8, 16),
		FeedForwardUp:         floatInput(builder, "ffn_up", 8, 16),
		FeedForwardDown:       floatInput(builder, "ffn_down", 16, 8),
	}
	plan := testcheck.Must(compileFixtureModelPlan(spec, Weights{}))(t)
	program := testcheck.Must(plan.EncoderProgram(0))(t)
	result := testcheck.Must(program.Build(CachedBlockContext{Builder: builder, Input: input}, weights))(t)
	output := result.Output
	if !output.Shape.Equal(input.Shape) {
		t.Fatalf("T5 output shape = %v, want %v", output.Shape, input.Shape)
	}
	var foundRelativeAttention, foundGELU bool
	order := testcheck.Must(tensor.Topological(output))(t)
	for _, node := range order {
		if node.Op == tensor.OpAttention {
			attributes := node.Attrs.(tensor.AttentionAttributes)
			foundRelativeAttention = len(node.Inputs) == 4 &&
				attributes.RelativeBuckets == 4 &&
				!attributes.Causal
		}
		foundGELU = foundGELU || node.Op == tensor.OpGELU
	}
	if !foundRelativeAttention || !foundGELU {
		t.Fatalf(
			"T5 graph relative attention/GELU = %t/%t",
			foundRelativeAttention,
			foundGELU,
		)
	}
}

func TestCompiledDecoderBlockUsesCrossAttentionCache(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "t5", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,

		RMSNormEpsilon: 1e-6}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4}, EncoderSpec: EncoderSpec{DecoderBlockCount: 1, RelativeBuckets: 4},
	}
	input := floatInput(builder, "input", 8, 2)
	encoder := floatInput(builder, "encoder", 8, 3)
	weights := LayerGraphWeights{
		AttentionNorm:         floatInput(builder, "attn_norm", 8),
		AttentionQ:            floatInput(builder, "attn_q", 8, 8),
		AttentionK:            floatInput(builder, "attn_k", 8, 8),
		AttentionV:            floatInput(builder, "attn_v", 8, 8),
		AttentionOutput:       floatInput(builder, "attn_o", 8, 8),
		AttentionRelativeBias: floatInput(builder, "attn_rel_b", 2, 4),
		CrossAttentionNorm:    floatInput(builder, "cross_norm", 8),
		CrossAttentionQ:       floatInput(builder, "cross_q", 8, 8),
		CrossAttentionK:       floatInput(builder, "cross_k", 8, 8),
		CrossAttentionV:       floatInput(builder, "cross_v", 8, 8),
		CrossAttentionOutput:  floatInput(builder, "cross_o", 8, 8),
		FeedForwardNorm:       floatInput(builder, "ffn_norm", 8),
		FeedForwardUp:         floatInput(builder, "ffn_up", 8, 16),
		FeedForwardDown:       floatInput(builder, "ffn_down", 16, 8),
	}
	plan := testcheck.Must(compileFixtureModelPlan(spec, Weights{}))(t)
	program := testcheck.Must(plan.DecoderProgram(0))(t)
	result := testcheck.Must(program.Build(CachedBlockContext{
		Builder: builder, Input: input, Encoder: encoder,
	}, weights))(t)
	crossKey := result.States[CacheStateCrossKey]
	if !result.Output.Shape.Equal(input.Shape) ||
		!result.Key.Shape.Equal(tensor.MustShape(4, 2, 2)) ||
		crossKey.Mode != CacheStateFixed ||
		!crossKey.Value.Shape.Equal(tensor.MustShape(4, 2, 3)) {
		t.Fatalf("unexpected T5 decoder result: %+v", result)
	}
	var causalRelative, crossAttention, relu bool
	order := testcheck.Must(tensor.Topological(result.Output))(t)
	for _, node := range order {
		if node.Op == tensor.OpAttention {
			attributes := node.Attrs.(tensor.AttentionAttributes)
			causalRelative = causalRelative || attributes.Causal &&
				attributes.RelativeBuckets == 4 && !attributes.RelativeBidirectional
			crossAttention = crossAttention || !attributes.Causal && attributes.RelativeBuckets == 0
		}
		relu = relu || node.Op == tensor.OpReLU
	}
	if !causalRelative || !crossAttention || !relu {
		t.Fatalf("T5 decoder graph causal-relative/cross/ReLU = %t/%t/%t", causalRelative, crossAttention, relu)
	}
}

func TestBuildQwen35RecurrentBlock(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := qwen35TestSpec()
	input := floatInput(builder, "input", 8, 2)
	convState := floatInput(builder, string(CacheStateConvolution), 2, 8)
	ssmState := floatInput(builder, string(CacheStateSSM), 2, 2, 2, 1)
	result := testcheck.Must(buildQwen35BlockWithOptions(qwen35BlockOptions{
		Builder: builder, Input: input, Spec: spec, Weights: qwen35RecurrentInputs(builder, spec),
		Positions: []uint32{0, 1}, Sequences: 1, Recurrent: true,
		ConvState: convState, SSMState: ssmState, CacheWrite: tensor.CacheWriteConcat,
	}))(t)
	if !result.Output.Shape.Equal(input.Shape) ||
		!result.ConvState.Shape.Equal(convState.Shape) ||
		!result.SSMState.Shape.Equal(ssmState.Shape) ||
		!result.Recurrent {
		t.Fatalf("unexpected Qwen3.5 recurrent result: %+v", result)
	}
	nodes := testcheck.Must(tensor.Topological(result.Output, result.ConvState, result.SSMState))(t)
	// Two tokens prepare in the fused convolution (GatedDeltaConv), a prompt's in SSMConv.
	var conv, delta int
	for _, node := range nodes {
		if node.Op == tensor.OpSSMConv || node.Op == tensor.OpGatedDeltaConv {
			conv++
		}
		if node.Op == tensor.OpGatedDeltaNet {
			delta++
		}
	}
	if conv != 1 || delta != 1 {
		t.Fatalf("Qwen3.5 recurrent ops: convolution=%d delta-net=%d", conv, delta)
	}
}

func TestBuildQwen35PackedRecurrentBlock(t *testing.T) {
	const (
		embeddingWidth = 8
		sequenceCount  = 2
		position       = 7
		convWindow     = 2
		convChannels   = 8
		stateWidth     = 2
		valueHeads     = 2
	)
	builder := tensor.NewBuilder()
	spec := qwen35TestSpec()
	input := floatInput(builder, "input", embeddingWidth, sequenceCount)
	convState := floatInput(builder, string(CacheStateConvolution), convWindow, convChannels, sequenceCount)
	ssmState := floatInput(builder, string(CacheStateSSM), stateWidth, stateWidth, valueHeads, sequenceCount)
	result := testcheck.Must(buildQwen35BlockWithOptions(qwen35BlockOptions{
		Builder: builder, Input: input, Spec: spec, Weights: qwen35RecurrentInputs(builder, spec),
		Positions: []uint32{position}, Sequences: sequenceCount, Recurrent: true,
		ConvState: convState, SSMState: ssmState, CacheWrite: tensor.CacheWriteConcat,
	}))(t)
	if !result.Output.Shape.Equal(input.Shape) ||
		!result.ConvState.Shape.Equal(convState.Shape) ||
		!result.SSMState.Shape.Equal(ssmState.Shape) {
		t.Fatalf("unexpected packed Qwen3.5 recurrent result: %+v", result)
	}
}

func TestBuildQwen35MoEBlocks(t *testing.T) {
	for _, recurrent := range []bool{false, true} {
		name := "attention"
		if recurrent {
			name = "recurrent"
		}
		t.Run(name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			spec := qwen35TestSpec()
			spec.Architecture = "qwen35moe"
			spec.ExpertCount = 4
			spec.ExpertUsedCount = 2
			spec.ExpertFeedForward = 6
			spec.SharedExpertFF = 10
			spec.ExpertWeightsScale = 1.25
			input := floatInput(builder, "input", 8, 2)
			weights := qwen35AttentionInputs(builder, spec)
			var convState, ssmState *tensor.Tensor
			if recurrent {
				weights = qwen35RecurrentInputs(builder, spec)
				convState = floatInput(builder, string(CacheStateConvolution), 2, 8)
				ssmState = floatInput(builder, string(CacheStateSSM), 2, 2, 2, 1)
			}
			setQwen35MoEInputs(builder, spec, &weights)
			result := testcheck.Must(buildQwen35BlockWithOptions(qwen35BlockOptions{
				Builder: builder, Input: input, Spec: spec, Weights: weights,
				Positions: []uint32{0, 1}, Sequences: 1, Recurrent: recurrent,
				ConvState: convState, SSMState: ssmState, CacheWrite: tensor.CacheWriteConcat,
			}))(t)
			nodes := testcheck.Must(tensor.Topological(result.Output))(t)
			var moe tensor.MoEAttributes
			var moeCount, sigmoid int
			for _, node := range nodes {
				if node.Op == tensor.OpMoE {
					moeCount++
					moe = node.Attrs.(tensor.MoEAttributes)
				}
				if node.Op == tensor.OpSigmoid {
					sigmoid++
				}
			}
			if moeCount != 1 || moe.TopK != 2 || !moe.NormalizeTopKProb ||
				moe.Routing != tensor.MoERoutingSoftmax || moe.Scale != 1.25 ||
				moe.Activation != tensor.MoEActivationSiLU || sigmoid < 1 {
				t.Fatalf("Qwen3.5-MoE graph: MoE=%d attrs=%+v sigmoid=%d", moeCount, moe, sigmoid)
			}
		})
	}
}

func TestBuildQwen3NextBlocks(t *testing.T) {
	for _, recurrent := range []bool{false, true} {
		name := "attention"
		if recurrent {
			name = "recurrent"
		}
		t.Run(name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			spec := qwen35TestSpec()
			spec.Architecture = "qwen3next"
			spec.ExpertCount = 4
			spec.ExpertUsedCount = 2
			spec.ExpertFeedForward = 6
			spec.SharedExpertFF = 10
			spec.ExpertWeightsScale = 1.25
			input := floatInput(builder, "input", 8, 2)
			weights := qwen35AttentionInputs(builder, spec)
			var convState, ssmState *tensor.Tensor
			if recurrent {
				weights = qwen35RecurrentInputs(builder, spec)
				weights.SSMBeta = nil
				weights.SSMAlpha = nil
				weights.SSMBetaAlpha = floatInput(builder, "ssm_ba", 8, 4)
				convState = floatInput(builder, string(CacheStateConvolution), 2, 8)
				ssmState = floatInput(builder, string(CacheStateSSM), 2, 2, 2, 1)
			}
			setQwen35MoEInputs(builder, spec, &weights)
			result := testcheck.Must(buildQwen35BlockWithOptions(qwen35BlockOptions{
				Builder: builder, Input: input, Spec: spec, Weights: weights,
				Positions: []uint32{0, 1}, Sequences: 1, Recurrent: recurrent,
				ConvState: convState, SSMState: ssmState, CacheWrite: tensor.CacheWriteConcat,
			}))(t)
			nodes := testcheck.Must(tensor.Topological(result.Output))(t)
			var moe, rope, repeatInterleave int
			for _, node := range nodes {
				if node.Op == tensor.OpMoE {
					moe++
				}
				if node.Op == tensor.OpRoPENeoX {
					rope++
				}
				if node.Op == tensor.OpGatedDeltaNet &&
					node.Attrs.(tensor.GatedDeltaNetAttributes).RepeatInterleave {
					repeatInterleave++
				}
			}
			if moe != 1 || (!recurrent && rope != 2) || (recurrent && repeatInterleave != 1) {
				t.Fatalf(
					"Qwen3-Next ops: MoE=%d NeoX=%d repeat-interleave=%d",
					moe, rope, repeatInterleave,
				)
			}
		})
	}
}

func TestBuildQwen3NextLegacyQKVZBlock(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := qwen35TestSpec()
	spec.Architecture = "qwen3next"
	spec.ExpertCount = 4
	spec.ExpertUsedCount = 2
	spec.ExpertFeedForward = 6
	spec.SharedExpertFF = 10
	spec.ExpertWeightsScale = 1
	input := floatInput(builder, "input", 8, 2)
	weights := qwen35RecurrentInputs(builder, spec)
	weights.AttentionQKV = floatInput(builder, "ssm_in", 8, 12)
	weights.AttentionGate = nil
	weights.SSMBeta = nil
	weights.SSMAlpha = nil
	weights.SSMBetaAlpha = floatInput(builder, "ssm_ba", 8, 4)
	setQwen35MoEInputs(builder, spec, &weights)
	convState := floatInput(builder, string(CacheStateConvolution), 2, 8)
	ssmState := floatInput(builder, string(CacheStateSSM), 2, 2, 2, 1)
	result := testcheck.Must(buildQwen35BlockWithOptions(qwen35BlockOptions{
		Builder: builder, Input: input, Spec: spec, Weights: weights,
		Positions: []uint32{0, 1}, Sequences: 1, Recurrent: true,
		ConvState: convState, SSMState: ssmState, CacheWrite: tensor.CacheWriteConcat,
	}))(t)
	nodes := testcheck.Must(tensor.Topological(result.Output))(t)
	// The legacy layout slices its query, key, value and z and its beta and alpha out of the interleaved projections;
	// the prompt's convolution of them is one operation keeping the window after its last token.
	var groupSlices, promptConvs int
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpGroupSlice:
			groupSlices++
		case tensor.OpGatedDeltaConv:
			if node.Attrs.(tensor.GatedDeltaConvAttributes).LastWindow {
				promptConvs++
			}
		}
	}
	if groupSlices < 6 || promptConvs != 1 {
		t.Fatalf("Qwen3-Next legacy QKVZ group slices = %d and prompt convolutions = %d, want at least 6 and one", groupSlices, promptConvs)
	}
}

func qwen35TestSpec() Spec {
	return Spec{CommonSpec: CommonSpec{Architecture: "qwen35",
		EmbeddingLength:   8,
		FeedForwardLength: 12,

		RMSNormEpsilon: 1e-6}, AttentionSpec: AttentionSpec{HeadCount: 2,
		HeadCountKV:       1,
		KeyLength:         4,
		ValueLength:       4,
		RopeFrequencyBase: 10000,

		RopeDimensionCount: 4,
		RopeSections:       [4]int32{1, 1, 0, 0}}, RecurrentSpec: RecurrentSpec{SSMConvKernel: 3,
		SSMInnerSize:          4,
		SSMStateSize:          2,
		SSMTimeStepRank:       2,
		SSMGroupCount:         1,
		FullAttentionInterval: 4},
	}
}

func qwen35CommonInputs(builder *tensor.Builder, spec Spec) LayerGraphWeights {
	embedding := uint64(spec.EmbeddingLength)
	feedForward := uint64(spec.FeedForwardLength)
	return LayerGraphWeights{
		AttentionNorm:   floatInput(builder, "attn_norm", embedding),
		FeedForwardNorm: floatInput(builder, "post_attention_norm", embedding),
		FeedForwardGate: floatInput(builder, "ffn_gate", embedding, feedForward),
		FeedForwardUp:   floatInput(builder, "ffn_up", embedding, feedForward),
		FeedForwardDown: floatInput(builder, "ffn_down", feedForward, embedding),
	}
}

func setQwen35MoEInputs(builder *tensor.Builder, spec Spec, weights *LayerGraphWeights) {
	embedding := uint64(spec.EmbeddingLength)
	expertWidth := uint64(spec.ExpertFeedForward)
	experts := uint64(spec.ExpertCount)
	sharedWidth := uint64(spec.SharedExpertFF)
	weights.FeedForwardGate = nil
	weights.FeedForwardUp = nil
	weights.FeedForwardDown = nil
	weights.FeedForwardRouter = floatInput(builder, "ffn_router", embedding, experts)
	weights.FeedForwardGateExperts = floatInput(builder, "ffn_gate_exps", embedding, expertWidth, experts)
	weights.FeedForwardUpExperts = floatInput(builder, "ffn_up_exps", embedding, expertWidth, experts)
	weights.FeedForwardDownExperts = floatInput(builder, "ffn_down_exps", expertWidth, embedding, experts)
	weights.FeedForwardSharedRouter = floatInput(builder, "ffn_shared_router", embedding)
	weights.FeedForwardSharedGate = floatInput(builder, "ffn_shared_gate", embedding, sharedWidth)
	weights.FeedForwardSharedUp = floatInput(builder, "ffn_shared_up", embedding, sharedWidth)
	weights.FeedForwardSharedDown = floatInput(builder, "ffn_shared_down", sharedWidth, embedding)
}

func qwen35AttentionInputs(builder *tensor.Builder, spec Spec) LayerGraphWeights {
	result := qwen35CommonInputs(builder, spec)
	embedding := uint64(spec.EmbeddingLength)
	headWidth := uint64(spec.KeyLength)
	result.AttentionQ = floatInput(builder, "attn_q", embedding, 2*uint64(spec.HeadCount)*headWidth)
	result.AttentionK = floatInput(builder, "attn_k", embedding, uint64(spec.HeadCountKV)*headWidth)
	result.AttentionV = floatInput(builder, "attn_v", embedding, uint64(spec.HeadCountKV)*uint64(spec.ValueLength))
	result.AttentionOutput = floatInput(builder, "attn_output", embedding, embedding)
	result.AttentionQNorm = floatInput(builder, "attn_q_norm", headWidth)
	result.AttentionKNorm = floatInput(builder, "attn_k_norm", headWidth)
	return result
}

func qwen35RecurrentInputs(builder *tensor.Builder, spec Spec) LayerGraphWeights {
	result := qwen35CommonInputs(builder, spec)
	embedding := uint64(spec.EmbeddingLength)
	state := uint64(spec.SSMStateSize)
	keyDimension := state * uint64(spec.SSMGroupCount)
	valueDimension := uint64(spec.SSMInnerSize)
	channels := 2*keyDimension + valueDimension
	valueHeads := uint64(spec.SSMTimeStepRank)
	result.AttentionQKV = floatInput(builder, "attn_qkv", embedding, channels)
	result.AttentionGate = floatInput(builder, "attn_gate", embedding, valueDimension)
	result.SSMConv1D = floatInput(builder, "ssm_conv1d", uint64(spec.SSMConvKernel), channels)
	result.SSMTimeStep = floatInput(builder, "ssm_dt", valueHeads)
	result.SSMA = floatInput(builder, "ssm_a", valueHeads)
	result.SSMBeta = floatInput(builder, "ssm_beta", embedding, valueHeads)
	result.SSMAlpha = floatInput(builder, "ssm_alpha", embedding, valueHeads)
	result.SSMNorm = floatInput(builder, "ssm_norm", state)
	result.SSMOutput = floatInput(builder, "ssm_out", valueDimension, embedding)
	return result
}

func denseBlockInputs(builder *tensor.Builder, spec Spec) LayerGraphWeights {
	embedding := uint64(spec.EmbeddingLength)
	feedForward := uint64(spec.FeedForwardLength)
	query := uint64(spec.HeadCount) * uint64(spec.KeyLength)
	keyValue := uint64(spec.HeadCountKV) * uint64(spec.KeyLength)
	value := uint64(spec.HeadCountKV) * uint64(spec.ValueLength)
	attentionOutput := uint64(spec.HeadCount) * uint64(spec.ValueLength)
	return LayerGraphWeights{
		AttentionNorm:       floatInput(builder, "attn_norm", embedding),
		AttentionNormBias:   floatInput(builder, "attn_norm_bias", embedding),
		AttentionQ:          floatInput(builder, "attn_q", embedding, query),
		AttentionK:          floatInput(builder, "attn_k", embedding, keyValue),
		AttentionV:          floatInput(builder, "attn_v", embedding, value),
		AttentionOutput:     floatInput(builder, "attn_output", attentionOutput, embedding),
		AttentionQNorm:      floatInput(builder, "attn_q_norm", uint64(spec.KeyLength)),
		AttentionKNorm:      floatInput(builder, "attn_k_norm", uint64(spec.KeyLength)),
		FeedForwardNorm:     floatInput(builder, "ffn_norm", embedding),
		FeedForwardNormBias: floatInput(builder, "ffn_norm_bias", embedding),
		FeedForwardGate:     floatInput(builder, "ffn_gate", embedding, feedForward),
		FeedForwardUp:       floatInput(builder, "ffn_up", embedding, feedForward),
		FeedForwardDown:     floatInput(builder, "ffn_down", feedForward, embedding),
	}
}

func TestBuildLlama4AttentionAndMoE(t *testing.T) {
	spec := Spec{CommonSpec: CommonSpec{Architecture: "llama4", BlockCount: 4, EmbeddingLength: 8, FeedForwardLength: 12,

		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeFrequencySWA: 10000,
		SlidingWindow: 4, SlidingPattern: 4, NoRopeLayerStep: 4}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 6,
		ExpertWeightsScale: 1, ExpertGatingFunc: expertGatingSigmoid, MoELayerStep: 4},
	}
	for _, test := range []struct {
		name  string
		layer uint32
		moe   bool
	}{
		{name: "chunked dense", layer: 0},
		{name: "temperature MoE", layer: 3, moe: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			builder := tensor.NewBuilder()
			input := floatInput(builder, "input", 8, 2)
			weights := denseBlockInputs(builder, spec)
			if test.layer == 3 {
				weights.AttentionTemperatureScale = floatInput(builder, "temp", 1, 1, 2)
			}
			if test.moe {
				weights.FeedForwardRouter = floatInput(builder, "router", 8, 4)
				weights.FeedForwardGateExperts = floatInput(builder, "gate_exps", 8, 6, 4)
				weights.FeedForwardUpExperts = floatInput(builder, "up_exps", 8, 6, 4)
				weights.FeedForwardDownExperts = floatInput(builder, "down_exps", 6, 8, 4)
				weights.FeedForwardSharedGate = floatInput(builder, "shared_gate", 8, 6)
				weights.FeedForwardSharedUp = floatInput(builder, "shared_up", 8, 6)
				weights.FeedForwardSharedDown = floatInput(builder, "shared_down", 6, 8)
			}
			result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
				builder, input, spec, weights, []uint32{8192, 8193}, nil, nil, test.layer,
			))(t)
			var rope, qkNorm int
			var attention tensor.AttentionAttributes
			var moe tensor.MoEAttributes
			nodes, graphErr := tensor.Topological(result.Output)
			if graphErr != nil {
				t.Fatal(graphErr)
			}
			for _, node := range nodes {
				switch node.Op {
				case tensor.OpRoPENormal:
					rope++
				case tensor.OpRMSNorm:
					if node.Shape.Rank == 3 {
						qkNorm++
					}
				case tensor.OpAttention:
					attention = node.Attrs.(tensor.AttentionAttributes)
				case tensor.OpMoE:
					moe = node.Attrs.(tensor.MoEAttributes)
				}
			}
			if test.layer == 0 && (rope != 2 || qkNorm < 2 || !attention.ChunkedWindow) {
				t.Fatalf("Llama 4 chunked graph: rope=%d qk_norm=%d attention=%+v", rope, qkNorm, attention)
			}
			if test.layer == 3 && (rope != 0 || moe.Routing != tensor.MoERoutingSigmoid || moe.NormalizeTopKProb) {
				t.Fatalf("Llama 4 MoE graph: rope=%d moe=%+v", rope, moe)
			}
		})
	}
}

func TestBuildMistral3TemperatureMoEBlock(t *testing.T) {
	spec := Spec{CommonSpec: CommonSpec{Architecture: "mistral3", EmbeddingLength: 8, FeedForwardLength: 6,

		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000,
		AttentionTempScale: 0.1, AttentionTempFloor: 8}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1, ExpertWeightsNorm: true},
	}
	builder := tensor.NewBuilder()
	input := floatInput(builder, "input", 8, 2)
	weights := denseBlockInputs(builder, spec)
	weights.AttentionTemperatureScale = floatInput(builder, "temperature", 1, 1, 2)
	weights.FeedForwardRouter = floatInput(builder, "router", 8, 4)
	weights.FeedForwardGateExperts = floatInput(builder, "gate_exps", 8, 6, 4)
	weights.FeedForwardUpExperts = floatInput(builder, "up_exps", 8, 6, 4)
	weights.FeedForwardDownExperts = floatInput(builder, "down_exps", 6, 8, 4)
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(
		builder, input, spec, weights, []uint32{8, 9}, nil, nil, 0,
	))(t)
	var temperature bool
	var moe tensor.MoEAttributes
	nodes := testcheck.Must(tensor.Topological(result.Output))(t)
	for _, node := range nodes {
		if node.Op == tensor.OpMultiply && len(node.Inputs) == 2 &&
			(node.Inputs[0] == weights.AttentionTemperatureScale ||
				node.Inputs[1] == weights.AttentionTemperatureScale) {
			temperature = true
		}
		if node.Op == tensor.OpMoE {
			moe = node.Attrs.(tensor.MoEAttributes)
		}
	}
	if !temperature || moe.Experts != 4 || moe.TopK != 2 || !moe.NormalizeTopKProb ||
		moe.Routing != tensor.MoERoutingSoftmax || moe.Activation != tensor.MoEActivationSiLU {
		t.Fatalf("Mistral 3 graph temperature=%v MoE=%+v", temperature, moe)
	}
}

func TestBuildGPTOSSBiasedMoEBlock(t *testing.T) {
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "gpt-oss", BlockCount: 2, EmbeddingLength: 8, FeedForwardLength: 8,

		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeFrequencyBase: 10000, RopeFrequencySWA: 2000,
		SlidingWindow: 4, SlidingPattern: 2}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
		ExpertWeightsScale: 1, ExpertGatingFunc: expertGatingSelectedSoftmax},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := denseBlockInputs(builder, spec)
	weights.AttentionPostNorm = floatInput(builder, "post_attention_norm", 8)
	weights.AttentionSinks = floatInput(builder, "sinks", 2)
	weights.AttentionOutputBias = floatInput(builder, "attn_output_bias", 8)
	weights.FeedForwardRouter = floatInput(builder, "router", 8, 4)
	weights.FeedForwardRouterBias = floatInput(builder, "router_bias", 4)
	weights.FeedForwardGateExperts = floatInput(builder, "gate_exps", 8, 6, 4)
	weights.FeedForwardGateBias = floatInput(builder, "gate_bias", 6, 4)
	weights.FeedForwardUpExperts = floatInput(builder, "up_exps", 8, 6, 4)
	weights.FeedForwardUpBias = floatInput(builder, "up_bias", 6, 4)
	weights.FeedForwardDownExperts = floatInput(builder, "down_exps", 6, 8, 4)
	weights.FeedForwardDownBias = floatInput(builder, "down_bias", 8, 4)
	result := testcheck.Must(buildFixtureDenseBlockCachedForLayer(builder, input, spec, weights, []uint32{0, 1}, nil, nil, 0))(t)
	nodes := testcheck.Must(tensor.Topological(result.Output))(t)
	var attention tensor.AttentionAttributes
	var moe tensor.MoEAttributes
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpAttention:
			attention = node.Attrs.(tensor.AttentionAttributes)
		case tensor.OpMoE:
			moe = node.Attrs.(tensor.MoEAttributes)
		}
	}
	if !attention.HasSinks || attention.Window != 4 || attention.Scale != 0.5 {
		t.Fatalf("unexpected GPT-OSS attention: %+v", attention)
	}
	if moe.Routing != tensor.MoERoutingSelectedSoftmax || moe.Activation != tensor.MoEActivationSwiGLUOAI ||
		!moe.HasRouterBias || !moe.HasExpertBiases || moe.NormalizeTopKProb {
		t.Fatalf("unexpected GPT-OSS MoE: %+v", moe)
	}
}

func TestBuildNemotronHMoEBlockUsesLatentSquaredReLUExperts(t *testing.T) {
	fixturePositions := []uint32{0, 1}
	builder := tensor.NewBuilder()
	spec := Spec{CommonSpec: CommonSpec{Architecture: "nemotron_h_moe", BlockCount: 3, EmbeddingLength: 8,
		FeedForwardLength: 6,

		RMSNormEpsilon: 1e-5}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 0, 2},
		LayerKVHeadCounts: []uint32{1, 0, 1},
		KeyLength:         4, ValueLength: 4}, MoESpec: MoESpec{LayerFeedForward: []uint32{0, 0, 6},

		ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 5,
		ExpertWeightsNorm: true, ExpertWeightsScale: 1.25, MoELatentSize: 4}, RecurrentSpec: RecurrentSpec{RecurrentLayers: []bool{false, true, false}},
	}
	input := floatInput(builder, "input", 8, 2)
	weights := LayerGraphWeights{
		AttentionNorm:          floatInput(builder, "norm", 8),
		FeedForwardRouter:      floatInput(builder, "router", 8, 4),
		FeedForwardExpertBias:  floatInput(builder, "bias", 4),
		FeedForwardLatentDown:  floatInput(builder, "latent_down", 8, 4),
		FeedForwardLatentUp:    floatInput(builder, "latent_up", 4, 8),
		FeedForwardUpExperts:   floatInput(builder, "up_exps", 4, 6, 4),
		FeedForwardDownExperts: floatInput(builder, "down_exps", 6, 4, 4),
		FeedForwardSharedUp:    floatInput(builder, "shared_up", 8, 5),
		FeedForwardSharedDown:  floatInput(builder, "shared_down", 5, 8),
	}
	const fixtureLayer = 2
	plan := bindFixtureSpec(spec).PlanLayer(fixtureLayer, false)
	result := testcheck.Must(executeCompiledLayer(blockDispatchOptions{
		Spec: spec, Weights: weights, Plan: &plan,
		Context: CachedBlockContext{
			Builder: builder, Input: input, Positions: fixturePositions, Layer: fixtureLayer,
		},
	}))(t)
	nodes := testcheck.Must(tensor.Topological(result.Output))(t)
	var moe tensor.MoEAttributes
	var squaredReLU int
	for _, node := range nodes {
		switch node.Op {
		case tensor.OpMoE:
			moe = node.Attrs.(tensor.MoEAttributes)
		case tensor.OpReLUSquared:
			squaredReLU++
		case tensor.OpAttention, tensor.OpRoPENormal, tensor.OpRoPENeoX:
			t.Fatalf("Nemotron-H FFN graph contains %v", node.Op)
		}
	}
	if moe.Routing != tensor.MoERoutingSigmoid || moe.Activation != tensor.MoEActivationReLUSquared ||
		!moe.NormalizeTopKProb || !moe.HasSelectionBias || squaredReLU != 1 ||
		result.Key == nil || result.Value == nil {
		t.Fatalf("unexpected Nemotron-H MoE graph: moe=%+v squared_relu=%d", moe, squaredReLU)
	}
}
