package model

import (
	"fmt"
	"slices"

	"overgo/internal/gguf"
)

// denseWeightCases are the dense, expert and encoder families' readings (TestReadWeights).
var denseWeightCases = []weightCase{
	{name: "Qwen3",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "qwen3", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4,
			"blk.0.attn_k_norm.weight", 4,
			"blk.0.rope_freqs.weight", 2,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "GPTJ",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "gptj", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				RopeDimensionCount: 2, RopeFrequencyBase: 10000}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8, "output_norm.bias", 8,
			"output.weight", 8, 32, "output.bias", 32,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_norm.bias", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 8,
			"blk.0.attn_v.weight", 8, 8, "blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_up.weight", 8, 12, "blk.0.ffn_up.bias", 12,
			"blk.0.ffn_down.weight", 12, 8, "blk.0.ffn_down.bias", 8,
		),
		refuses: []string{"output.weight", "output.bias", "blk.0.ffn_up.bias", "blk.0.ffn_down.bias"}},
	{name: "NemotronHMoEThreeWayLayers", recurrent: []int{1},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "nemotron_h_moe", BlockCount: 3, EmbeddingLength: 8,
			FeedForwardLength: 6, VocabularySize: 32, RMSNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 0, 2},
				LayerKVHeadCounts: []uint32{1, 0, 1}, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LayerFeedForward: []uint32{0, 0, 6}, ExpertCount: 4, ExpertUsedCount: 2,
				ExpertFeedForward: 6, SharedExpertFF: 5, ExpertWeightsScale: 1.25, ExpertWeightsNorm: true,
				MoELatentSize: 4},
			RecurrentSpec: RecurrentSpec{RecurrentLayers: []bool{false, true, false}, SSMConvKernel: 3,
				SSMInnerSize: 16, SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_output.bias", 8,
			"blk.1.attn_norm.weight", 8, "blk.1.ssm_in.weight", 8, 44,
			"blk.1.ssm_conv1d.weight", 3, 24, "blk.1.ssm_conv1d.bias", 24,
			"blk.1.ssm_dt.bias", 4, "blk.1.ssm_a", 1, 4,
			"blk.1.ssm_d", 1, 4, "blk.1.ssm_norm.weight", 8, 2,
			"blk.1.ssm_out.weight", 16, 8,
			"blk.2.attn_norm.weight", 8, "blk.2.ffn_gate_inp.weight", 8, 4,
			"blk.2.exp_probs_b.bias", 4, "blk.2.ffn_latent_down.weight", 8, 4,
			"blk.2.ffn_latent_up.weight", 4, 8, "blk.2.ffn_up_exps.weight", 4, 6, 4,
			"blk.2.ffn_down_exps.weight", 6, 4, 4, "blk.2.ffn_up_shexp.weight", 8, 5,
			"blk.2.ffn_down_shexp.weight", 5, 8,
		)},
	{name: "NemotronHDenseFFNLayer",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "nemotron_h", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 6, VocabularySize: 32, RMSNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2},
				LayerKVHeadCounts: []uint32{1}, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LayerFeedForward: []uint32{6}}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.ffn_up.weight", 8, 6,
			"blk.0.ffn_up.bias", 6, "blk.0.ffn_down.weight", 6, 8,
			"blk.0.ffn_down.bias", 8,
		)},
	{name: "Qwen3MoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "qwen3moe", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 24, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4,
			"blk.0.attn_k_norm.weight", 4,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 12, 4,
			"blk.0.ffn_up_exps.weight", 8, 12, 4,
			"blk.0.ffn_down_exps.weight", 12, 8, 4,
		)},
	{name: "Llama4InterleavedMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "llama4", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 6,
				ExpertWeightsScale: 1, MoELayerStep: 2}},
		tensors: llama4InterleavedTensors()},
	{name: "GPTOSSBiasedExperts",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "gpt-oss", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 8, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8, "output.weight", 8, 32,
			"blk.0.attn_norm.weight", 8, "blk.0.post_attention_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_output.bias", 8, "blk.0.attn_sinks.weight", 2,
			"blk.0.ffn_gate_inp.weight", 8, 4, "blk.0.ffn_gate_inp.bias", 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4, "blk.0.ffn_gate_exps.bias", 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4, "blk.0.ffn_up_exps.bias", 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4, "blk.0.ffn_down_exps.bias", 8, 4,
		)},
	{name: "GroveMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "grovemoe", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 24, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertChunkFeedForward: 3,
				ExpertsPerGroup: 2, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4,
			"blk.0.attn_k_norm.weight", 4,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
			"blk.0.ffn_gate_chexps.weight", 8, 3, 2,
			"blk.0.ffn_up_chexps.weight", 8, 3, 2,
			"blk.0.ffn_down_chexps.weight", 3, 8, 2,
		)},
	{name: "GLM4MoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "glm4moe", BlockCount: 2, NextNPredictLayers: 1,
			EmbeddingLength: 8, FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				SharedExpertCount: 2, SharedExpertFF: 12, ExpertWeightsScale: 1}},
		tensors: glm4MoETensors(),
		drafts:  map[string]string{"blk.2": "AppendedSingleDraft[0]"}},
	{name: "MiMo2MixedDenseAndMoEFull",
		spec:    mimo2Spec,
		tensors: mimo2Tensors(),
		drafts:  map[string]string{"blk.2": "AppendedSingleDraft[0]"}},
	{name: "MiMo2MixedDenseAndMoEWithoutBias",
		spec:    mimo2Spec,
		tensors: withoutTensors(mimo2Tensors(), "blk.1.exp_probs_b.bias"),
		drafts:  map[string]string{"blk.2": "AppendedSingleDraft[0]"}},
	{name: "Step35MixedDenseAndMoE",
		spec:    step35MixedSpec,
		tensors: step35MixedTensors(),
		lands:   map[string]string{"rope_freqs.weight": "Layers[0].RopeFactors,Layers[1].RopeFactors"}},
	{name: "Step35MTPHeads",
		spec:    step35MTPSpec,
		tensors: step35MTPTensors(),
		drafts:  map[string]string{"blk.1": "AppendedMultiCarryDraft[0]", "blk.2": "AppendedMultiCarryDraft[1]"},
		lands: map[string]string{
			"rope_freqs.weight": "Layers[0].RopeFactors,AppendedMultiCarryDraft[0].Layer.RopeFactors,AppendedMultiCarryDraft[1].Layer.RopeFactors",
		}},
	{name: "DBRX",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "dbrx", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 6, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"output.weight", 8, 32,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 16,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_output_norm.weight", 8,
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
		),
		lands: map[string]string{"blk.0.attn_output_norm.weight": "Layers[0].FeedForwardNorm"}},
	{name: "ArcticParallelDenseAndMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "arctic", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_norm_exps.weight", 8,
			"blk.0.ffn_gate.weight", 8, 8, "blk.0.ffn_up.weight", 8, 8,
			"blk.0.ffn_down.weight", 8, 8,
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 12, 4,
			"blk.0.ffn_up_exps.weight", 8, 12, 4,
			"blk.0.ffn_down_exps.weight", 12, 8, 4,
		)},
	{name: "OpenELMPerLayerWidths",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "openelm", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 4},
				LayerKVHeadCounts: []uint32{1, 2}, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LayerFeedForward: []uint32{12, 16}}},
		tensors: openELMTensors()},
	{name: "DeciSparseLayers",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "deci", BlockCount: 4, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 2, 0, 0},
				LayerKVHeadCounts: []uint32{1, 0, 0, 0}, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LayerFeedForward: []uint32{12, 12, 12, 0}}},
		tensors: deciTensors()},
	{name: "GrokOptionalDenseBranchPlain", spec: grokSpec, tensors: grokTensors(false, false)},
	{name: "GrokOptionalDenseBranchDense", spec: grokSpec, tensors: grokTensors(false, true)},
	{name: "GrokOptionalDenseBranchGated", spec: grokSpec, tensors: grokTensors(true, false)},
	{name: "GrokOptionalDenseBranchGatedDense", spec: grokSpec, tensors: grokTensors(true, true)},
	{name: "GrokRejectsPartialDenseBranch",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "grok", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 16,
			"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output_norm.weight", 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
			"blk.0.ffn_post_norm.weight", 8,
			"blk.0.ffn_up.weight", 8, 12,
		),
		fails: "optional dense GEGLU tensors must be all present or all absent"},
	{name: "Mellum",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "mellum", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"output.weight", 8, 32, "blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4, "blk.0.attn_k_norm.weight", 4,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
		)},
	{name: "Qwen",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "qwen", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"output.weight", 8, 32, "blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 12, "blk.0.ffn_up.weight", 8, 12,
			"blk.0.ffn_down.weight", 12, 8,
		)},
	{name: "ChatGLM",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "chatglm", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8, "blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 16, "blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_up.weight", 8, 24, "blk.0.ffn_down.weight", 12, 8,
		)},
	{name: "HunyuanDenseAndVLDense", spec: denseWeightSpec("hunyuan-dense", 12), tensors: hunyuanTensors()},
	{name: "HunyuanDenseAndVLVL", spec: denseWeightSpec("hunyuan_vl", 12), tensors: hunyuanTensors()},
	{name: "CogVLMRequiresTextAndVisualExperts",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "cogvlm", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 12, "blk.0.ffn_up.weight", 8, 12,
			"blk.0.ffn_down.weight", 12, 8, "blk.0.vis_attn_qkv.weight", 8, 24,
			"blk.0.vis_attn_output.weight", 8, 8, "blk.0.vis_gate.weight", 8, 12,
			"blk.0.vis_up.weight", 8, 12, "blk.0.vis_down.weight", 12, 8,
		)},
	{name: "BailingMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "bailingmoe", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertCount: 2,
				SharedExpertFF: 12, ExpertWeightsScale: 1.25}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"output.weight", 8, 32, "blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
			"blk.0.ffn_gate_shexp.weight", 8, 12,
			"blk.0.ffn_up_shexp.weight", 8, 12,
			"blk.0.ffn_down_shexp.weight", 12, 8,
		)},
	{name: "DeepSeekDenseThenMoEWithTiedOutput",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "deepseek", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				SharedExpertCount: 2, SharedExpertFF: 12, ExpertWeightsScale: 1.3}},
		tensors: deepSeekTensors()},
	{name: "GraniteMoEUngatedWithSharedExpertGraniteMoE", spec: graniteMoESpec("granitemoe"),
		tensors: graniteMoETensors()},
	{name: "GraniteMoEUngatedWithSharedExpertGranite", spec: graniteMoESpec("granite"),
		tensors: graniteMoETensors()},
	{name: "SmallThinkerFusedQKV",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "smallthinker", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 6, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1,
				ExpertGatingFunc: expertGatingSoftmax}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 16,
			"blk.0.attn_qkv.bias", 16, "blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
		)},
	{name: "DOTS1DenseThenMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "dots1", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				SharedExpertCount: 2, SharedExpertFF: 12, ExpertWeightsScale: 1.25, ExpertWeightsNorm: true,
				ExpertGatingFunc: expertGatingSigmoid}},
		tensors: dots1Tensors()},
	{name: "MiniMaxM2",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "minimax-m2", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 6, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1,
				ExpertGatingFunc: expertGatingSigmoid}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"output.weight", 8, 32, "blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 16, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 8, "blk.0.attn_k_norm.weight", 4,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.exp_probs_b.bias", 4, "blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
		)},
	{name: "BailingMoE2DenseThenMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "bailingmoe2", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 16, NextNPredictLayers: 1, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				SharedExpertCount: 2, SharedExpertFF: 10, ExpertWeightsScale: 1.25,
				ExpertGatingFunc: expertGatingSigmoid}},
		tensors: bailingMoE2Tensors(),
		drafts:  map[string]string{"blk.2": "AppendedSingleDraft[0]"}},
	{name: "Dream",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "dream", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"output.bias", 32,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "LlamaEmbedDenseAndMoEDense",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "llama-embed", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-6},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true}},
		tensors: append(llamaEmbedTensors(), tensorInfos(
			"blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)...)},
	{name: "LlamaEmbedDenseAndMoEMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "llama-embed", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-6},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 16, ExpertWeightsScale: 1}},
		tensors: append(llamaEmbedTensors(), tensorInfos(
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 16, 4,
			"blk.0.ffn_up_exps.weight", 8, 16, 4,
			"blk.0.ffn_down_exps.weight", 16, 8, 4,
		)...)},
	{name: "PanguEmbeddedRequiresOutputBiasAndSelectsLongRoPESplit",
		spec:    panguEmbeddedSpec,
		tensors: panguEmbeddedTensors(),
		unread:  []string{"blk.0.rope_factors_short.weight"}},
	{name: "PanguEmbeddedRequiresOutputBiasAndSelectsLongRoPEWithoutBias",
		spec:    panguEmbeddedSpec,
		tensors: withoutTensors(panguEmbeddedTensors(), "blk.0.attn_output.bias"),
		fails:   "attn_output.bias"},
	{name: "PanguEmbeddedRequiresOutputBiasAndSelectsLongRoPEFused",
		spec: panguEmbeddedSpec,
		tensors: append(withoutTensors(panguEmbeddedTensors(),
			"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"), tensorInfos(
			"blk.0.attn_qkv.weight", 8, 16,
			"blk.0.attn_qkv.bias", 16,
		)...),
		unread: []string{"blk.0.rope_factors_short.weight"}},
	{name: "ModernBERTUsesOptionalFirstNormAndFusedGEGLU",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "modern-bert", BlockCount: 2, ContextLength: 8192,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5,
			HiddenActivation: "gelu"},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				RopeDimensionCount: 4, NonCausalAttention: true}},
		tensors: modernBERTTensors()},
	{name: "GemmaEmbeddingLoadsProjectionAndPostNormCatalog",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "gemma-embedding", BlockCount: 1, ContextLength: 2048,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-6,
			Dense2FeatureIn: 8, Dense2FeatureOut: 6, Dense3FeatureIn: 6, Dense3FeatureOut: 8},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				RopeDimensionCount: 4, NonCausalAttention: true}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"dense_2.weight", 8, 6, "dense_3.weight", 6, 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 16,
			"blk.0.attn_qkv.bias", 16, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4, "blk.0.attn_k_norm.weight", 4,
			"blk.0.post_attention_norm.weight", 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16, "blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8, "blk.0.post_ffw_norm.weight", 8,
		)},
	{name: "EuroBERTFusedQKVWithoutOutput",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "eurobert", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-6},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 16,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "BERTPostNormEncoder",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "bert", BlockCount: 1, ContextLength: 512,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true, RopeDisabled: true},
			EncoderSpec: EncoderSpec{TokenTypeCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"token_types.weight", 8, 2,
			"position_embd.weight", 8, 512,
			"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
			"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
			"blk.0.attn_output_norm.weight", 8, "blk.0.attn_output_norm.bias", 8,
			"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_up.bias", 16,
			"blk.0.ffn_down.weight", 16, 8, "blk.0.ffn_down.bias", 8,
			"blk.0.layer_output_norm.weight", 8, "blk.0.layer_output_norm.bias", 8,
		)},
	{name: "NeoBERTFusedQKVAndSwiGLU",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "neo-bert", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-6},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "enc.output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_up.weight", 8, 32, "blk.0.ffn_down.weight", 16, 8,
		),
		lands: map[string]string{"enc.output_norm.weight": "OutputNorm"}},
	{name: "NomicBERTPostNormSwiGLU",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "nomic-bert", BlockCount: 1, ContextLength: 8192,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true, RopeDimensionCount: 4},
			EncoderSpec: EncoderSpec{TokenTypeCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "token_types.weight", 8, 2,
			"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
			"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
			"blk.0.attn_output_norm.weight", 8, "blk.0.attn_output_norm.bias", 8,
			"blk.0.ffn_gate.weight", 8, 16, "blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_up.bias", 16, "blk.0.ffn_down.weight", 16, 8,
			"blk.0.ffn_down.bias", 8, "blk.0.layer_output_norm.weight", 8,
			"blk.0.layer_output_norm.bias", 8,
		)},
}

// withoutTensors is tensors without those named.
func withoutTensors(tensors []gguf.TensorInfo, names ...string) []gguf.TensorInfo {
	return slices.DeleteFunc(slices.Clone(tensors), func(tensor gguf.TensorInfo) bool {
		return slices.Contains(names, tensor.Name)
	})
}

func llama4InterleavedTensors() []gguf.TensorInfo {
	tensors := tensorInfos("token_embd.weight", 8, 32, "output_norm.weight", 8)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_q.weight", 8, 8,
			prefix+"attn_k.weight", 8, 4,
			prefix+"attn_v.weight", 8, 4,
			prefix+"attn_output.weight", 8, 8,
			prefix+"ffn_norm.weight", 8,
		)...)
		if block == 0 {
			tensors = append(tensors, tensorInfos(
				prefix+"ffn_gate.weight", 8, 12,
				prefix+"ffn_up.weight", 8, 12,
				prefix+"ffn_down.weight", 12, 8,
			)...)
		} else {
			tensors = append(tensors, tensorInfos(
				prefix+"ffn_gate_inp.weight", 8, 4,
				prefix+"ffn_gate_exps.weight", 8, 6, 4,
				prefix+"ffn_up_exps.weight", 8, 6, 4,
				prefix+"ffn_down_exps.weight", 6, 8, 4,
				prefix+"ffn_gate_shexp.weight", 8, 6,
				prefix+"ffn_up_shexp.weight", 8, 6,
				prefix+"ffn_down_shexp.weight", 6, 8,
			)...)
		}
	}
	return tensors
}

func glm4MoETensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
	)
	for block := range 3 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_q.weight", 8, 8,
			prefix+"attn_k.weight", 8, 4,
			prefix+"attn_v.weight", 8, 4,
			prefix+"attn_output.weight", 8, 8,
			prefix+"attn_q_norm.weight", 4,
			prefix+"attn_k_norm.weight", 4,
			prefix+"attn_post_norm.weight", 8,
		)...)
	}
	tensors = append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 12,
		"blk.0.ffn_up.weight", 8, 12,
		"blk.0.ffn_down.weight", 12, 8,
	)...)
	for block := 1; block < 3; block++ {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"ffn_gate_inp.weight", 8, 4,
			prefix+"exp_probs_b.bias", 4,
			prefix+"ffn_gate_exps.weight", 8, 6, 4,
			prefix+"ffn_up_exps.weight", 8, 6, 4,
			prefix+"ffn_down_exps.weight", 6, 8, 4,
			prefix+"ffn_gate_shexp.weight", 8, 12,
			prefix+"ffn_up_shexp.weight", 8, 12,
			prefix+"ffn_down_shexp.weight", 12, 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.2.nextn.eh_proj.weight", 16, 8,
		"blk.2.nextn.enorm.weight", 8,
		"blk.2.nextn.hnorm.weight", 8,
	)...)
}

var mimo2Spec = Spec{CommonSpec: CommonSpec{Architecture: "mimo2", BlockCount: 2, EmbeddingLength: 8,
	FeedForwardLength: 12, NextNPredictLayers: 1, VocabularySize: 32},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerKVHeadCounts: []uint32{1, 1},
		KeyLength: 4, ValueLength: 3},
	MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1}}

func mimo2Tensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32,
		"output_norm.weight", 8,
		"output.weight", 8, 32,
	)
	for block := range 3 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_qkv.weight", 8, 15,
			prefix+"attn_output.weight", 6, 8,
			prefix+"ffn_norm.weight", 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.attn_sinks.weight", 2,
		"blk.0.ffn_gate.weight", 8, 12,
		"blk.0.ffn_up.weight", 8, 12,
		"blk.0.ffn_down.weight", 12, 8,
		"blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_gate_exps.weight", 8, 6, 4,
		"blk.1.ffn_up_exps.weight", 8, 6, 4,
		"blk.1.ffn_down_exps.weight", 6, 8, 4,
		"blk.1.exp_probs_b.bias", 4,
		"blk.2.ffn_gate.weight", 8, 12,
		"blk.2.ffn_up.weight", 8, 12,
		"blk.2.ffn_down.weight", 12, 8,
		"blk.2.nextn.eh_proj.weight", 16, 8,
		"blk.2.nextn.enorm.weight", 8,
		"blk.2.nextn.hnorm.weight", 8,
		"blk.2.layer_output_norm.weight", 8,
	)...)
}

var step35MixedSpec = Spec{CommonSpec: CommonSpec{Architecture: "step35", BlockCount: 2, EmbeddingLength: 8,
	FeedForwardLength: 12, VocabularySize: 32},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 4},
		LayerKVHeadCounts: []uint32{1, 2}, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4},
	MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 8,
		ExpertWeightsScale: 1.25}}

func step35MixedTensors() []gguf.TensorInfo {
	spec := step35MixedSpec
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"output.weight", 8, 32, "rope_freqs.weight", 2,
	)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		heads := spec.LayerHeadCount(uint32(block))
		kvHeads := spec.LayerKVHeadCount(uint32(block))
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_q.weight", 8, uint64(heads)*4,
			prefix+"attn_k.weight", 8, uint64(kvHeads)*4,
			prefix+"attn_v.weight", 8, uint64(kvHeads)*4,
			prefix+"attn_output.weight", uint64(heads)*4, 8,
			prefix+"ffn_norm.weight", 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 12,
		"blk.0.ffn_up.weight", 8, 12,
		"blk.0.ffn_down.weight", 12, 8,
		"blk.1.attn_q_norm.weight", 4,
		"blk.1.attn_k_norm.weight", 4,
		"blk.1.attn_gate.weight", 8, 4,
		"blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_gate_exps.weight", 8, 6, 4,
		"blk.1.ffn_up_exps.weight", 8, 6, 4,
		"blk.1.ffn_down_exps.weight", 6, 8, 4,
		"blk.1.exp_probs_b.bias", 4,
		"blk.1.ffn_gate_shexp.weight", 8, 8,
		"blk.1.ffn_up_shexp.weight", 8, 8,
		"blk.1.ffn_down_shexp.weight", 8, 8,
	)...)
}

var step35MTPSpec = Spec{CommonSpec: CommonSpec{Architecture: "step35", BlockCount: 1, NextNPredictLayers: 2,
	EmbeddingLength: 8, FeedForwardLength: 12, VocabularySize: 32},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, LayerHeadCounts: []uint32{2, 4, 2},
		LayerKVHeadCounts: []uint32{1, 2, 1}, KeyLength: 4, ValueLength: 4, RopeDimensionCount: 4}}

func step35MTPTensors() []gguf.TensorInfo {
	spec := step35MTPSpec
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"output.weight", 8, 32, "rope_freqs.weight", 2,
	)
	for block := range uint32(3) {
		prefix := fmt.Sprintf("blk.%d.", block)
		heads, kvHeads := spec.LayerHeadCount(block), spec.LayerKVHeadCount(block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_q.weight", 8, uint64(heads)*4,
			prefix+"attn_k.weight", 8, uint64(kvHeads)*4,
			prefix+"attn_v.weight", 8, uint64(kvHeads)*4,
			prefix+"attn_output.weight", uint64(heads)*4, 8,
			prefix+"ffn_norm.weight", 8,
			prefix+"ffn_gate.weight", 8, 12,
			prefix+"ffn_up.weight", 8, 12,
			prefix+"ffn_down.weight", 12, 8,
		)...)
		if block > 0 {
			tensors = append(tensors, tensorInfos(
				prefix+"nextn.eh_proj.weight", 16, 8,
				prefix+"nextn.enorm.weight", 8,
				prefix+"nextn.hnorm.weight", 8,
			)...)
		}
	}
	return append(tensors, tensorInfos(
		"blk.1.nextn.embed_tokens.weight", 8, 32,
		"blk.2.nextn.shared_head_norm.weight", 8,
		"blk.2.nextn.shared_head_head.weight", 8, 32,
	)...)
}

func openELMTensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
	)
	for block, widths := range []struct{ qkv, output, ffn uint64 }{{16, 8, 12}, {32, 16, 16}} {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_qkv.weight", 8, widths.qkv,
			prefix+"attn_q_norm.weight", 4,
			prefix+"attn_k_norm.weight", 4,
			prefix+"attn_output.weight", widths.output, 8,
			prefix+"ffn_norm.weight", 8,
			prefix+"ffn_gate.weight", 8, widths.ffn,
			prefix+"ffn_up.weight", 8, widths.ffn,
			prefix+"ffn_down.weight", widths.ffn, 8,
		)...)
	}
	return tensors
}

func deciTensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 16,
		"blk.0.attn_output.weight", 8, 8,
		"blk.1.attn_norm.weight", 8, "blk.1.attn_output.weight", 8, 8,
	)
	for block := range 3 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"ffn_norm.weight", 8,
			prefix+"ffn_gate.weight", 8, 12,
			prefix+"ffn_up.weight", 8, 12,
			prefix+"ffn_down.weight", 12, 8,
		)...)
	}
	return tensors
}

var grokSpec = Spec{CommonSpec: CommonSpec{Architecture: "grok", BlockCount: 1, EmbeddingLength: 8,
	FeedForwardLength: 12, VocabularySize: 32},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
	MoESpec:       MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, ExpertWeightsScale: 1}}

func grokTensors(gated, dense bool) []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 16,
		"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output_norm.weight", 8,
		"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
		"blk.0.ffn_up_exps.weight", 8, 6, 4,
		"blk.0.ffn_down_exps.weight", 6, 8, 4,
		"blk.0.layer_output_norm.weight", 8,
	)
	if gated {
		tensors = append(tensors, tensorInfo("blk.0.ffn_gate_exps.weight", 8, 6, 4))
	}
	if dense {
		tensors = append(tensors, tensorInfos(
			"blk.0.ffn_gate.weight", 8, 12,
			"blk.0.ffn_up.weight", 8, 12,
			"blk.0.ffn_down.weight", 12, 8,
		)...)
	}
	return tensors
}

func hunyuanTensors() []gguf.TensorInfo {
	return tensorInfos("token_embd.weight", 8, 32, "output_norm.weight", 8, "blk.0.attn_norm.weight", 8,
		"blk.0.attn_qkv.weight", 8, 16, "blk.0.attn_output.weight", 8, 8, "blk.0.attn_q_norm.weight", 4,
		"blk.0.attn_k_norm.weight", 4, "blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate.weight", 8, 12,
		"blk.0.ffn_up.weight", 8, 12, "blk.0.ffn_down.weight", 12, 8)
}

func deepSeekTensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
	)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_q.weight", 8, 8,
			prefix+"attn_k.weight", 8, 4,
			prefix+"attn_v.weight", 8, 4,
			prefix+"attn_output.weight", 8, 8,
			prefix+"ffn_norm.weight", 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 16,
		"blk.0.ffn_up.weight", 8, 16,
		"blk.0.ffn_down.weight", 16, 8,
		"blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_gate_exps.weight", 8, 6, 4,
		"blk.1.ffn_up_exps.weight", 8, 6, 4,
		"blk.1.ffn_down_exps.weight", 6, 8, 4,
		"blk.1.ffn_gate_shexp.weight", 8, 12,
		"blk.1.ffn_up_shexp.weight", 8, 12,
		"blk.1.ffn_down_shexp.weight", 12, 8,
	)...)
}

func graniteMoESpec(architecture string) Spec {
	return Spec{CommonSpec: CommonSpec{Architecture: architecture, BlockCount: 1, EmbeddingLength: 8,
		FeedForwardLength: 6, VocabularySize: 32},
		AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
		MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 5,
			ExpertWeightsScale: 1}}
}

func graniteMoETensors() []gguf.TensorInfo {
	return tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8,
		"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
		"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
		"blk.0.attn_output.bias", 8, "blk.0.ffn_norm.weight", 8,
		"blk.0.ffn_gate_inp.weight", 8, 4,
		"blk.0.ffn_up_exps.weight", 8, 6, 4,
		"blk.0.ffn_down_exps.weight", 6, 8, 4,
		"blk.0.ffn_gate_shexp.weight", 8, 5,
		"blk.0.ffn_up_shexp.weight", 8, 5,
		"blk.0.ffn_down_shexp.weight", 5, 8,
	)
}

func dots1Tensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"output.weight", 8, 32,
	)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8, prefix+"attn_qkv.weight", 8, 24,
			prefix+"attn_output.weight", 8, 8, prefix+"attn_q_norm.weight", 4,
			prefix+"attn_k_norm.weight", 4, prefix+"ffn_norm.weight", 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 12, "blk.0.ffn_up.weight", 8, 12,
		"blk.0.ffn_down.weight", 12, 8, "blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.exp_probs_b.bias", 4, "blk.1.ffn_gate_exps.weight", 8, 6, 4,
		"blk.1.ffn_up_exps.weight", 8, 6, 4, "blk.1.ffn_down_exps.weight", 6, 8, 4,
		"blk.1.ffn_gate_shexp.weight", 8, 12, "blk.1.ffn_up_shexp.weight", 8, 12,
		"blk.1.ffn_down_shexp.weight", 12, 8,
	)...)
}

func bailingMoE2Tensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"output.weight", 8, 32,
	)
	for block := range 3 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_qkv.weight", 8, 16,
			prefix+"attn_output.weight", 8, 8,
			prefix+"attn_q_norm.weight", 4,
			prefix+"attn_k_norm.weight", 4,
			prefix+"ffn_norm.weight", 8,
		)...)
	}
	tensors = append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 16,
		"blk.0.ffn_up.weight", 8, 16,
		"blk.0.ffn_down.weight", 16, 8,
	)...)
	for block := 1; block < 3; block++ {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"ffn_gate_inp.weight", 8, 4,
			prefix+"exp_probs_b.bias", 4,
			prefix+"ffn_gate_exps.weight", 8, 6, 4,
			prefix+"ffn_up_exps.weight", 8, 6, 4,
			prefix+"ffn_down_exps.weight", 6, 8, 4,
			prefix+"ffn_gate_shexp.weight", 8, 10,
			prefix+"ffn_up_shexp.weight", 8, 10,
			prefix+"ffn_down_shexp.weight", 10, 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.2.nextn.eh_proj.weight", 16, 8,
		"blk.2.nextn.enorm.weight", 8,
		"blk.2.nextn.hnorm.weight", 8,
		"blk.2.layer_output_norm.weight", 8,
	)...)
}

func llamaEmbedTensors() []gguf.TensorInfo {
	return tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
		"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
		"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
	)
}

var panguEmbeddedSpec = Spec{CommonSpec: CommonSpec{Architecture: "pangu-embedded", BlockCount: 1,
	ContextLength: 4096, EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-6},
	AttentionSpec: AttentionSpec{OriginalContextLength: 2048, HeadCount: 2, HeadCountKV: 1, KeyLength: 4,
		ValueLength: 4, RopeDimensionCount: 4, RopeScalingType: "longrope"}}

func panguEmbeddedTensors() []gguf.TensorInfo {
	return tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
		"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
		"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
		"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate.weight", 8, 16,
		"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_down.weight", 16, 8,
		"blk.0.rope_factors_long.weight", 2, "blk.0.rope_factors_short.weight", 2,
	)
}

func modernBERTTensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "token_embd_norm.weight", 8,
		"output_norm.weight", 8,
	)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		if block > 0 {
			tensors = append(tensors, tensorInfo(prefix+"attn_norm.weight", 8))
		}
		tensors = append(tensors, tensorInfos(
			prefix+"attn_qkv.weight", 8, 24,
			prefix+"attn_output.weight", 8, 8,
			prefix+"ffn_norm.weight", 8,
			prefix+"ffn_up.weight", 8, 32,
			prefix+"ffn_down.weight", 16, 8,
		)...)
	}
	return tensors
}
