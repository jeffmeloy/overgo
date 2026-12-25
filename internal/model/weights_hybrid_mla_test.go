package model

import (
	"fmt"

	"overgo/internal/gguf"
	"overgo/internal/tensor/dtype"
)

// hybridWeightCases are the hybrid and latent-attention families' readings (TestReadWeights).
var hybridWeightCases = []weightCase{
	{name: "JinaBERTV2OptionalNormsAndFusedGEGLU",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "jina-bert-v2", BlockCount: 1, ContextLength: 8192,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true, RopeDisabled: true, MaxALiBiBias: 8}, EncoderSpec: EncoderSpec{TokenTypeCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "token_types.weight", 8, 2,
			"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
			"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
			"blk.0.attn_q_norm.weight", 8, "blk.0.attn_q_norm.bias", 8,
			"blk.0.attn_k_norm.weight", 8, "blk.0.attn_k_norm.bias", 8,
			"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
			"blk.0.attn_output_norm.weight", 8, "blk.0.attn_output_norm.bias", 8,
			"blk.0.attn_norm_2.weight", 8, "blk.0.attn_norm_2.bias", 8,
			"blk.0.ffn_up.weight", 8, 32, "blk.0.ffn_up.bias", 32,
			"blk.0.ffn_down.weight", 16, 8, "blk.0.ffn_down.bias", 8,
			"blk.0.layer_output_norm.weight", 8, "blk.0.layer_output_norm.bias", 8,
		)},
	{name: "JinaBERTV2SeparateGate",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "jina-bert-v2", BlockCount: 1, ContextLength: 8192,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true, RopeDisabled: true, MaxALiBiBias: 8}, EncoderSpec: EncoderSpec{TokenTypeCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "token_types.weight", 8, 2,
			"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 8,
			"blk.0.attn_v.weight", 8, 8, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_output.bias", 8, "blk.0.attn_output_norm.weight", 8,
			"blk.0.attn_output_norm.bias", 8, "blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_down.weight", 16, 8,
			"blk.0.ffn_down.bias", 8, "blk.0.layer_output_norm.weight", 8,
			"blk.0.layer_output_norm.bias", 8,
		)},
	{name: "JinaBERTV3PostNormGELU",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "jina-bert-v3", BlockCount: 1, ContextLength: 8192,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				NonCausalAttention: true, RopeDimensionCount: 4}, EncoderSpec: EncoderSpec{TokenTypeCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "token_types.weight", 8, 2,
			"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
			"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
			"blk.0.attn_output_norm.weight", 8, "blk.0.attn_output_norm.bias", 8,
			"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_up.bias", 16,
			"blk.0.ffn_down.weight", 16, 8, "blk.0.ffn_down.bias", 8,
			"blk.0.layer_output_norm.weight", 8, "blk.0.layer_output_norm.bias", 8,
		)},
	{name: "BERTMoEAlternatesDenseAndExpertsJinaBERTV3", spec: bertMoESpec("jina-bert-v3"), tensors: bertMoETensors()},
	{name: "BERTMoEAlternatesDenseAndExpertsNomicBERTMoE", spec: bertMoESpec("nomic-bert-moe"), tensors: bertMoETensors()},
	{name: "RND1",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "rnd1", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 24, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 4, ValueLength: 4, NonCausalAttention: true}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
			ExpertFeedForward: 12, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4, "blk.0.attn_k_norm.weight", 4,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 12, 4,
			"blk.0.ffn_up_exps.weight", 8, 12, 4,
			"blk.0.ffn_down_exps.weight", 12, 8, 4,
		)},
	{name: "LLaDAFamiliesDense",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "llada", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 12,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: lladaTensors(
			"blk.0.ffn_gate.weight", 8, 12, "blk.0.ffn_up.weight", 8, 12,
			"blk.0.ffn_down.weight", 12, 8,
		)},
	{name: "LLaDAFamiliesMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "llada-moe", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 12,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6}},
		tensors: lladaTensors(
			"output.weight", 8, 32,
			"blk.0.attn_q_norm.weight", 4, "blk.0.attn_k_norm.weight", 4,
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
		)},
	{name: "LagunaDenseThenMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "laguna", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			LayerHeadCounts: []uint32{2, 4}, LayerKVHeadCounts: []uint32{1, 1}, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12,
				SharedExpertFF: 10, ExpertWeightsScale: 1}},
		tensors: lagunaTensors()},
	{name: "AFMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "afmoe", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 4, ValueLength: 4}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
			ExpertFeedForward: 6, SharedExpertCount: 2, SharedExpertFF: 12, ExpertWeightsScale: 2.826}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.post_attention_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4, "blk.0.attn_k_norm.weight", 4,
			"blk.0.attn_gate.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.post_ffw_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 6, 4,
			"blk.0.ffn_up_exps.weight", 8, 6, 4,
			"blk.0.ffn_down_exps.weight", 6, 8, 4,
			"blk.0.exp_probs_b.bias", 4,
			"blk.0.ffn_gate_shexp.weight", 8, 12,
			"blk.0.ffn_up_shexp.weight", 8, 12,
			"blk.0.ffn_down_shexp.weight", 12, 8,
		)},
	{name: "OLMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "olmoe", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 12, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2,
			KeyLength: 4, ValueLength: 4}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2,
			ExpertFeedForward: 12, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"output.weight", 8, 32, "blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 8,
			"blk.0.attn_v.weight", 8, 8, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 8, "blk.0.attn_k_norm.weight", 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 12, 4,
			"blk.0.ffn_up_exps.weight", 8, 12, 4,
			"blk.0.ffn_down_exps.weight", 12, 8, 4,
		)},
	{name: "PhiMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "phimoe", BlockCount: 1, ContextLength: 128,
			EmbeddingLength: 8, FeedForwardLength: 12, VocabularySize: 32, RMSNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{OriginalContextLength: 32, HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				RopeDimensionCount: 4, RopeScalingType: "longrope", RopeAttentionFactor: 1.1},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 12, ExpertWeightsScale: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8, "output_norm.bias", 8,
			"output.weight", 8, 32, "output.bias", 32,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_norm.bias", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 8,
			"blk.0.attn_v.weight", 8, 8, "blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_output.bias", 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_norm.bias", 8,
			"blk.0.ffn_gate_inp.weight", 8, 4,
			"blk.0.ffn_gate_exps.weight", 8, 12, 4,
			"blk.0.ffn_up_exps.weight", 8, 12, 4,
			"blk.0.ffn_down_exps.weight", 12, 8, 4,
			"blk.0.rope_factors_long.weight", 2,
			"blk.0.rope_factors_short.weight", 2,
		),
		unread: []string{"blk.0.rope_factors_short.weight"}},
	{name: "EXAOneMoE",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "exaone-moe", BlockCount: 1, NextNPredictLayers: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 4, ValueLength: 4}, MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
			ExpertWeightsScale: 1.5, SharedExpertFF: 12, ExpertGatingFunc: expertGatingSigmoid}},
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
			"blk.0.exp_probs_b.bias", 4,
			"blk.0.ffn_gate_shexp.weight", 8, 12,
			"blk.0.ffn_up_shexp.weight", 8, 12,
			"blk.0.ffn_down_shexp.weight", 12, 8,
			"blk.1.attn_norm.weight", 8,
			"blk.1.attn_q.weight", 8, 8, "blk.1.attn_k.weight", 8, 4,
			"blk.1.attn_v.weight", 8, 4, "blk.1.attn_output.weight", 8, 8,
			"blk.1.attn_q_norm.weight", 4, "blk.1.attn_k_norm.weight", 4,
			"blk.1.ffn_norm.weight", 8, "blk.1.ffn_gate.weight", 8, 16,
			"blk.1.ffn_up.weight", 8, 16, "blk.1.ffn_down.weight", 16, 8,
			"blk.1.nextn.eh_proj.weight", 16, 8,
			"blk.1.nextn.enorm.weight", 8, "blk.1.nextn.hnorm.weight", 8,
		),
		drafts: map[string]string{"blk.1": "AppendedSingleDraft[0]"}},
	{name: "Chameleon",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "chameleon", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 8200}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 8200, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 4, 2, "blk.0.attn_q_norm.bias", 4, 2,
			"blk.0.attn_k_norm.weight", 4, 1, "blk.0.attn_k_norm.bias", 4, 1,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "LFM2Hybrid", recurrent: []int{0},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "lfm2", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 4, ValueLength: 4}, RecurrentSpec: RecurrentSpec{ShortConvCacheLength: 4, RecurrentLayers: []bool{true, false}}},
		tensors: lfm2Tensors(),
		lands:   map[string]string{"token_embd_norm.weight": "OutputNorm"}},
	{name: "LFM2MoEDenseThenHybridMoE", recurrent: []int{0, 2},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "lfm2moe", BlockCount: 3, EmbeddingLength: 8, FeedForwardLength: 16,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				ExpertWeightsScale: 1.25, ExpertGatingFunc: expertGatingSigmoid},
			RecurrentSpec: RecurrentSpec{ShortConvCacheLength: 4, RecurrentLayers: []bool{true, false, true}}},
		tensors: lfm2MoETensors([]bool{true, false, true}),
		lands:   map[string]string{"token_embd_norm.weight": "OutputNorm"}},
	{name: "PLMMLA",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "plm", BlockCount: 1, EmbeddingLength: 8,
			FeedForwardLength: 16, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2,
			KeyLength: 6, ValueLength: 4, KVLoRARank: 3, RopeDimensionCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 12,
			"blk.0.attn_kv_a_mqa.weight", 8, 5,
			"blk.0.attn_kv_a_norm.weight", 3,
			"blk.0.attn_kv_b.weight", 3, 16,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "MiniCPM3",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "minicpm3", BlockCount: 1, ContextLength: 4096,
			EmbeddingLength: 8, FeedForwardLength: 12, VocabularySize: 32}, AttentionSpec: AttentionSpec{
			OriginalContextLength: 4096, HeadCount: 2, HeadCountKV: 2, KeyLength: 6, ValueLength: 4,
			QLoRARank: 3, KVLoRARank: 3, RopeDimensionCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_q_a.weight", 8, 3,
			"blk.0.attn_q_a_norm.weight", 3, "blk.0.attn_q_b.weight", 3, 12,
			"blk.0.attn_kv_a_mqa.weight", 8, 5, "blk.0.attn_kv_a_norm.weight", 3,
			"blk.0.attn_kv_b.weight", 3, 16, "blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate.weight", 8, 12,
			"blk.0.ffn_up.weight", 8, 12, "blk.0.ffn_down.weight", 12, 8,
			"blk.0.rope_factors_long.weight", 1, "blk.0.rope_factors_short.weight", 1,
		),
		unread: []string{"blk.0.rope_factors_long.weight"}},
	{name: "GLMDSAIndexer",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "glm-dsa", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 12, NextNPredictLayers: 1, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2,
			HeadCountKV: 1, KeyLength: 6, ValueLength: 4, QLoRARank: 3, KVLoRARank: 3, RopeDimensionCount: 2,
			IndexerHeadCount: 2, IndexerKeyLength: 8, IndexerTopK: 4, IndexerFullLayers: []bool{true, false}},
			MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				SharedExpertCount: 1, SharedExpertFF: 6}},
		tensors: glmDSATensors(),
		drafts:  map[string]string{"blk.2": "AppendedSingleDraft[0]"}},
	{name: "DeepSeek32IndexerEveryLayer",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "deepseek32", BlockCount: 2, EmbeddingLength: 8,
			FeedForwardLength: 12, NextNPredictLayers: 1, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2,
			HeadCountKV: 1, KeyLength: 6, ValueLength: 4, QLoRARank: 3, KVLoRARank: 3, RopeDimensionCount: 2,
			IndexerHeadCount: 2, IndexerKeyLength: 8, IndexerTopK: 4, IndexerFullLayers: []bool{true, true}},
			MoESpec: MoESpec{LeadingDenseBlocks: 2, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
				SharedExpertCount: 1, SharedExpertFF: 6}},
		tensors: deepSeek32Tensors(),
		drafts:  map[string]string{"blk.2": "AppendedSingleDraft[0]"}},
	{name: "DeepSeek4",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "deepseek4", BlockCount: 3, EmbeddingLength: 8, VocabularySize: 32,
			HyperConnectionCount: 4, HashLayerCount: 1}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 4, ValueLength: 4, QLoRARank: 3, AttentionOutputGroups: 1, AttentionOutputRank: 3,
			IndexerHeadCount: 2, IndexerKeyLength: 8, CompressRatios: []uint32{0, 4, 128}},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 8, SharedExpertFF: 8}},
		tensors: deepSeek4Tensors([]uint32{0, 4, 128}),
		lands: map[string]string{
			"blk.0.attn_kv_a_norm.weight": "Layers[0].AttentionKNorm",
			"blk.1.attn_kv_a_norm.weight": "Layers[1].AttentionKNorm",
			"blk.2.attn_kv_a_norm.weight": "Layers[2].AttentionKNorm",
			"blk.1.exp_probs_b.bias":      "Layers[1].FeedForwardRouterBias",
			"blk.2.exp_probs_b.bias":      "Layers[2].FeedForwardRouterBias",
			"output_hc_fn.weight":         "Layers[2].HyperHeadFN",
			"output_hc_base.weight":       "Layers[2].HyperHeadBase",
			"output_hc_scale.weight":      "Layers[2].HyperHeadScale"}},
	{name: "Mamba", recurrent: []int{0},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "mamba", BlockCount: 1, EmbeddingLength: 4, VocabularySize: 32},
			RecurrentSpec: RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8, SSMStateSize: 2, SSMTimeStepRank: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 4, 32, "output_norm.weight", 4,
			"blk.0.attn_norm.weight", 4, "blk.0.ssm_in.weight", 4, 16,
			"blk.0.ssm_conv1d.weight", 3, 8, "blk.0.ssm_conv1d.bias", 8,
			"blk.0.ssm_x.weight", 8, 6, "blk.0.ssm_dt.weight", 2, 8,
			"blk.0.ssm_dt.bias", 8, "blk.0.ssm_a", 2, 8,
			"blk.0.ssm_d", 8, "blk.0.ssm_out.weight", 8, 4,
		),
		refuses: []string{"blk.0.ssm_in.weight", "blk.0.ssm_conv1d.weight", "blk.0.ssm_conv1d.bias", "blk.0.ssm_x.weight",
			"blk.0.ssm_dt.weight", "blk.0.ssm_dt.bias", "blk.0.ssm_a", "blk.0.ssm_d", "blk.0.ssm_out.weight"}},
	{name: "Mamba2", recurrent: []int{0},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "mamba2", BlockCount: 1, EmbeddingLength: 4, VocabularySize: 32},
			RecurrentSpec: RecurrentSpec{SSMConvKernel: 3, SSMInnerSize: 8, SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 4, 32, "output_norm.weight", 4,
			"blk.0.attn_norm.weight", 4, "blk.0.ssm_in.weight", 4, 28,
			"blk.0.ssm_conv1d.weight", 3, 16, "blk.0.ssm_conv1d.bias", 16,
			"blk.0.ssm_dt.bias", 4, "blk.0.ssm_a", 1, 4,
			"blk.0.ssm_d", 1, 4, "blk.0.ssm_norm.weight", 4, 2,
			"blk.0.ssm_out.weight", 8, 4,
		)},
	{name: "FalconH1",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "falcon-h1", BlockCount: 1, EmbeddingLength: 4,
			FeedForwardLength: 6, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 2, ValueLength: 2, RopeDimensionCount: 2}, RecurrentSpec: RecurrentSpec{SSMConvKernel: 3,
			SSMInnerSize: 8, SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 4, 32, "output_norm.weight", 4,
			"blk.0.attn_norm.weight", 4, "blk.0.attn_q.weight", 4, 4,
			"blk.0.attn_k.weight", 4, 2, "blk.0.attn_v.weight", 4, 2,
			"blk.0.attn_output.weight", 4, 4, "blk.0.ssm_in.weight", 4, 28,
			"blk.0.ssm_conv1d.weight", 3, 16, "blk.0.ssm_dt.bias", 4,
			"blk.0.ssm_a", 1, 4, "blk.0.ssm_d", 1, 4,
			"blk.0.ssm_out.weight", 8, 4, "blk.0.ffn_norm", 4,
			"blk.0.ffn_gate.weight", 4, 6, "blk.0.ffn_up.weight", 4, 6,
			"blk.0.ffn_down.weight", 6, 4,
		)},
	{name: "Jamba", recurrent: []int{0},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "jamba", BlockCount: 2, EmbeddingLength: 4,
			FeedForwardLength: 6, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 2, ValueLength: 2, LayerKVHeadCounts: []uint32{0, 1}},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6},
			RecurrentSpec: RecurrentSpec{RecurrentLayers: []bool{true, false}, SSMConvKernel: 3, SSMInnerSize: 8,
				SSMStateSize: 2, SSMTimeStepRank: 2, SSMGroupCount: 1}},
		tensors: tensorInfos(
			"token_embd.weight", 4, 32, "output_norm.weight", 4,
			"blk.0.attn_norm.weight", 4, "blk.0.ssm_in.weight", 4, 16,
			"blk.0.ssm_conv1d.weight", 3, 8, "blk.0.ssm_conv1d.bias", 8,
			"blk.0.ssm_x.weight", 8, 6, "blk.0.ssm_dt_norm.weight", 2,
			"blk.0.ssm_dt.weight", 2, 8, "blk.0.ssm_dt.bias", 8,
			"blk.0.ssm_b_norm.weight", 2, "blk.0.ssm_c_norm.weight", 2,
			"blk.0.ssm_a", 2, 8, "blk.0.ssm_d", 8,
			"blk.0.ssm_out.weight", 8, 4, "blk.0.ffn_norm.weight", 4,
			"blk.0.ffn_gate.weight", 4, 6, "blk.0.ffn_up.weight", 4, 6,
			"blk.0.ffn_down.weight", 6, 4, "blk.1.attn_norm.weight", 4,
			"blk.1.attn_q.weight", 4, 4, "blk.1.attn_k.weight", 4, 2,
			"blk.1.attn_v.weight", 4, 2, "blk.1.attn_output.weight", 4, 4,
			"blk.1.ffn_norm.weight", 4, "blk.1.ffn_gate_inp.weight", 4, 4,
			"blk.1.ffn_gate_exps.weight", 4, 6, 4, "blk.1.ffn_up_exps.weight", 4, 6, 4,
			"blk.1.ffn_down_exps.weight", 6, 4, 4,
		)},
	{name: "GraniteHybrid", recurrent: []int{0},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "granitehybrid", BlockCount: 2, EmbeddingLength: 4,
			FeedForwardLength: 6, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 2, ValueLength: 2, LayerKVHeadCounts: []uint32{0, 1}},
			MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6, SharedExpertFF: 5},
			RecurrentSpec: RecurrentSpec{RecurrentLayers: []bool{true, false}, SSMConvKernel: 3, SSMInnerSize: 8,
				SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 2}},
		tensors: tensorInfos(
			"token_embd.weight", 4, 32, "output_norm.weight", 4,
			"blk.0.attn_norm.weight", 4, "blk.0.ssm_in.weight", 4, 28,
			"blk.0.ssm_conv1d.weight", 3, 16, "blk.0.ssm_dt.bias", 4,
			"blk.0.ssm_a", 1, 4, "blk.0.ssm_d", 1, 4,
			"blk.0.ssm_norm.weight", 4, 2, "blk.0.ssm_out.weight", 8, 4,
			"blk.0.ffn_norm.weight", 4, "blk.0.ffn_gate_inp.weight", 4, 4,
			"blk.0.ffn_up_exps.weight", 4, 6, 4, "blk.0.ffn_down_exps.weight", 6, 4, 4,
			"blk.0.ffn_gate_shexp.weight", 4, 5, "blk.0.ffn_up_shexp.weight", 4, 5,
			"blk.0.ffn_down_shexp.weight", 5, 4,
			"blk.1.attn_norm.weight", 4, "blk.1.attn_q.weight", 4, 4,
			"blk.1.attn_k.weight", 4, 2, "blk.1.attn_v.weight", 4, 2,
			"blk.1.attn_output.weight", 4, 4, "blk.1.attn_output.bias", 4,
			"blk.1.ffn_norm.weight", 4, "blk.1.ffn_gate_inp.weight", 4, 4,
			"blk.1.ffn_gate_exps.weight", 4, 6, 4, "blk.1.ffn_up_exps.weight", 4, 6, 4,
			"blk.1.ffn_down_exps.weight", 6, 4, 4, "blk.1.ffn_gate_shexp.weight", 4, 5,
			"blk.1.ffn_up_shexp.weight", 4, 5, "blk.1.ffn_down_shexp.weight", 5, 4,
		)},
	{name: "PLaMo2", recurrent: []int{0},
		spec: Spec{CommonSpec: CommonSpec{Architecture: "plamo2", BlockCount: 2, EmbeddingLength: 4,
			FeedForwardLength: 6, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1,
			KeyLength: 2, ValueLength: 2, LayerKVHeadCounts: []uint32{0, 1}},
			RecurrentSpec: RecurrentSpec{RecurrentLayers: []bool{true, false}, SSMConvKernel: 3, SSMInnerSize: 8,
				SSMStateSize: 2, SSMTimeStepRank: 4, SSMGroupCount: 0}},
		tensors: tensorInfos(
			"token_embd.weight", 4, 32, "output_norm.weight", 4,
			"blk.0.attn_norm.weight", 4, "blk.0.ssm_in.weight", 4, 16,
			"blk.0.ssm_conv1d.weight", 3, 8, "blk.0.ssm_x.weight", 8, 68,
			"blk.0.ssm_dt.weight", 64, 4, "blk.0.ssm_dt.bias", 4,
			"blk.0.ssm_a", 4, "blk.0.ssm_d", 4,
			"blk.0.ssm_out.weight", 8, 4, "blk.0.ssm_dt_norm.weight", 64,
			"blk.0.ssm_b_norm.weight", 2, "blk.0.ssm_c_norm.weight", 2,
			"blk.0.post_attention_norm.weight", 4, "blk.0.ffn_norm.weight", 4,
			"blk.0.ffn_up.weight", 4, 12, "blk.0.ffn_down.weight", 6, 4,
			"blk.0.post_ffw_norm.weight", 4,
			"blk.1.attn_norm.weight", 4, "blk.1.attn_qkv.weight", 4, 8,
			"blk.1.attn_q_norm.weight", 2, 2, "blk.1.attn_k_norm.weight", 2, 1,
			"blk.1.attn_output.weight", 4, 4, "blk.1.post_attention_norm.weight", 4,
			"blk.1.ffn_norm.weight", 4, "blk.1.ffn_up.weight", 4, 12,
			"blk.1.ffn_down.weight", 6, 4, "blk.1.post_ffw_norm.weight", 4,
		)},
	{name: "DeepSeek2FamilyAbsorbedMLADeepSeek2", spec: deepSeek2FamilySpec("deepseek2"), tensors: deepSeek2FamilyTensors()},
	{name: "DeepSeek2FamilyAbsorbedMLAMistral4", spec: deepSeek2FamilySpec("mistral4"), tensors: deepSeek2FamilyTensors()},
	{name: "Qwen2WithOutputBias",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "qwen2", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"output.weight", 8, 32,
			"output.bias", 32,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_q.bias", 8,
			"blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_k.bias", 4,
			"blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_v.bias", 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "GPT2AndStarCoderGPT2", spec: gpt2Spec("gpt2"), tensors: gpt2Tensors()},
	{name: "GPT2AndStarCoderStarCoder", spec: gpt2Spec("starcoder"), tensors: gpt2Tensors()},
	{name: "Bloom",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "bloom", BlockCount: 1, ContextLength: 16,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
				RopeDisabled: true, MaxALiBiBias: 8}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
			"output_norm.weight", 8, "output_norm.bias", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_norm.bias", 8,
			"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
			"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_norm.bias", 8,
			"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_up.bias", 16,
			"blk.0.ffn_down.weight", 16, 8, "blk.0.ffn_down.bias", 8,
		)},
	{name: "MPTBiasFreeVariant", spec: mptSpec,
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "position_embd.weight", 8, 16,
			"output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 24,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "MPTQKLayerNormVariant", spec: mptSpec,
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_qkv.weight", 8, 24,
			"blk.0.attn_q_norm.weight", 8, "blk.0.attn_q_norm.bias", 8,
			"blk.0.attn_k_norm.weight", 8, "blk.0.attn_k_norm.bias", 8,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_act.scales", 16,
			"blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "RejectsIncompleteMPTVariantsQNormWithoutKNorm", spec: incompleteMPTSpec,
		tensors: incompleteMPTTensors("blk.0.attn_q_norm.weight", 8),
		fails:   "optional Q/K norm tensors must both be present or absent"},
	{name: "RejectsIncompleteMPTVariantsActivationScaleWidth", spec: incompleteMPTSpec,
		tensors: incompleteMPTTensors("blk.0.ffn_act.scales", 8),
		fails:   `tensor "blk.0.ffn_act.scales" shape [8]`},
	{name: "DenseRefact",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "refact", BlockCount: 1, ContextLength: 16,
			EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-5},
			AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
				RopeDisabled: true, MaxALiBiBias: 8}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8,
			"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
			"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_down.weight", 16, 8,
		)},
	{name: "RefactExpertsUngated", spec: refactExpertsSpec, tensors: refactExpertsTensors()},
	{name: "RefactExpertsGated", spec: refactExpertsSpec,
		tensors: refactExpertsTensors("blk.0.ffn_gate_exps.weight", 8, 16, 4)},
	{name: "InternLM2EXAONEAndXVERSEInternLM2", spec: denseWeightSpec("internlm2", 16),
		tensors: internLM2Tensors("output.weight", 8, 32)},
	{name: "InternLM2EXAONEAndXVERSEEXAONE", spec: denseWeightSpec("exaone", 16),
		tensors: internLM2Tensors("blk.0.rope_freqs.weight", 2)},
	{name: "InternLM2EXAONEAndXVERSEXVERSE", spec: denseWeightSpec("xverse", 16),
		tensors: internLM2Tensors("output.weight", 8, 32)},
	{name: "InternLM2AndXVERSERequireOutputInternLM2",
		spec:    Spec{CommonSpec: CommonSpec{Architecture: "internlm2", EmbeddingLength: 8, VocabularySize: 32}},
		tensors: tensorInfos("token_embd.weight", 8, 32, "output_norm.weight", 8),
		fails:   "output.weight"},
	{name: "InternLM2AndXVERSERequireOutputXVERSE",
		spec:    Spec{CommonSpec: CommonSpec{Architecture: "xverse", EmbeddingLength: 8, VocabularySize: 32}},
		tensors: tensorInfos("token_embd.weight", 8, 32, "output_norm.weight", 8),
		fails:   "output.weight"},
	{name: "OLMo2PostNormalizedBlock",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "olmo2", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
			"output.weight", 8, 32,
			"blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4,
			"blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8,
			"blk.0.attn_q_norm.weight", 8,
			"blk.0.attn_k_norm.weight", 4,
			"blk.0.post_attention_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16,
			"blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
			"blk.0.post_ffw_norm.weight", 8,
		)},
	{name: "SmolLM3",
		spec: Spec{CommonSpec: CommonSpec{Architecture: "smollm3", BlockCount: 1, EmbeddingLength: 8, FeedForwardLength: 16,
			VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}},
		tensors: tensorInfos(
			"token_embd.weight", 8, 32,
			"output_norm.weight", 8,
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
	longRoPECase("Llama2048", "llama", 2048),
	longRoPECase("Llama8192", "llama", 8192),
	longRoPECase("LlamaEmbed2048", "llama-embed", 2048),
	longRoPECase("LlamaEmbed8192", "llama-embed", 8192),
	longRoPECase("MiniCPM2048", "minicpm", 2048),
	longRoPECase("MiniCPM8192", "minicpm", 8192),
	longRoPECase("Mistral32048", "mistral3", 2048),
	longRoPECase("Mistral38192", "mistral3", 8192),
}

func bertMoESpec(architecture string) Spec {
	return Spec{CommonSpec: CommonSpec{Architecture: architecture, BlockCount: 2, ContextLength: 8192,
		EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
		AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
			NonCausalAttention: true, RopeDimensionCount: 4},
		MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 16, ExpertWeightsScale: 1,
			MoELayerStep: 2}, EncoderSpec: EncoderSpec{TokenTypeCount: 2}}
}

func bertMoETensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "token_types.weight", 8, 2,
		"token_embd_norm.weight", 8, "token_embd_norm.bias", 8,
	)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_qkv.weight", 8, 24, prefix+"attn_output.weight", 8, 8,
			prefix+"attn_output_norm.weight", 8, prefix+"attn_output_norm.bias", 8,
			prefix+"layer_output_norm.weight", 8, prefix+"layer_output_norm.bias", 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_down.weight", 16, 8,
		"blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_up_exps.weight", 8, 16, 4,
		"blk.1.ffn_down_exps.weight", 16, 8, 4,
	)...)
}

func lladaTensors(extra ...any) []gguf.TensorInfo {
	return append(tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
		"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
		"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
	), tensorInfos(extra...)...)
}

func lagunaTensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
	)
	for block, heads := range []uint64{2, 4} {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"attn_q.weight", 8, heads*4,
			prefix+"attn_k.weight", 8, 4,
			prefix+"attn_v.weight", 8, 4,
			prefix+"attn_output.weight", heads*4, 8,
			prefix+"attn_q_norm.weight", 4,
			prefix+"attn_k_norm.weight", 4,
			prefix+"attn_gate.weight", 8, heads,
			prefix+"ffn_norm.weight", 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 16,
		"blk.0.ffn_up.weight", 8, 16,
		"blk.0.ffn_down.weight", 16, 8,
		"blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_gate_exps.weight", 8, 12, 4,
		"blk.1.ffn_up_exps.weight", 8, 12, 4,
		"blk.1.ffn_down_exps.weight", 12, 8, 4,
		"blk.1.exp_probs_b.bias", 4,
		"blk.1.ffn_gate_shexp.weight", 8, 10,
		"blk.1.ffn_up_shexp.weight", 8, 10,
		"blk.1.ffn_down_shexp.weight", 10, 8,
	)...)
}

func lfm2Tensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32,
		"token_embd_norm.weight", 8,
	)
	for block := range 2 {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"ffn_norm.weight", 8,
			prefix+"ffn_gate.weight", 8, 16,
			prefix+"ffn_up.weight", 8, 16,
			prefix+"ffn_down.weight", 16, 8,
		)...)
	}
	return append(tensors, tensorInfos(
		"blk.0.shortconv.conv.weight", 4, 8,
		"blk.0.shortconv.in_proj.weight", 8, 24,
		"blk.0.shortconv.out_proj.weight", 8, 8,
		"blk.1.attn_q.weight", 8, 8,
		"blk.1.attn_k.weight", 8, 4,
		"blk.1.attn_v.weight", 8, 4,
		"blk.1.attn_output.weight", 8, 8,
		"blk.1.attn_q_norm.weight", 4,
		"blk.1.attn_k_norm.weight", 4,
	)...)
}

func lfm2MoETensors(recurrentLayers []bool) []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "token_embd_norm.weight", 8,
	)
	for block, recurrent := range recurrentLayers {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8,
			prefix+"ffn_norm.weight", 8,
		)...)
		if block == 0 {
			tensors = append(tensors, tensorInfos(
				prefix+"ffn_gate.weight", 8, 16,
				prefix+"ffn_up.weight", 8, 16,
				prefix+"ffn_down.weight", 16, 8,
			)...)
		} else {
			tensors = append(tensors, tensorInfos(
				prefix+"ffn_gate_inp.weight", 8, 4,
				prefix+"ffn_gate_exps.weight", 8, 6, 4,
				prefix+"ffn_up_exps.weight", 8, 6, 4,
				prefix+"ffn_down_exps.weight", 6, 8, 4,
				prefix+"exp_probs_b.bias", 4,
			)...)
		}
		if recurrent {
			tensors = append(tensors, tensorInfos(
				prefix+"shortconv.conv.weight", 4, 8,
				prefix+"shortconv.in_proj.weight", 8, 24,
				prefix+"shortconv.out_proj.weight", 8, 8,
			)...)
		} else {
			tensors = append(tensors, tensorInfos(
				prefix+"attn_q.weight", 8, 8,
				prefix+"attn_k.weight", 8, 4,
				prefix+"attn_v.weight", 8, 4,
				prefix+"attn_output.weight", 8, 8,
				prefix+"attn_q_norm.weight", 4,
				prefix+"attn_k_norm.weight", 4,
			)...)
		}
	}
	return tensors
}

// mlaBlockTensors are a latent-attention block's attention tensors and feed-forward norm.
func mlaBlockTensors(prefix string) []gguf.TensorInfo {
	return tensorInfos(
		prefix+"attn_norm.weight", 8, prefix+"attn_q_a.weight", 8, 3,
		prefix+"attn_q_a_norm.weight", 3, prefix+"attn_q_b.weight", 3, 12,
		prefix+"attn_kv_a_mqa.weight", 8, 5, prefix+"attn_kv_a_norm.weight", 3,
		prefix+"attn_k_b.weight", 4, 3, 2, prefix+"attn_v_b.weight", 3, 4, 2,
		prefix+"attn_output.weight", 8, 8, prefix+"ffn_norm.weight", 8,
	)
}

func glmDSATensors() []gguf.TensorInfo {
	tensors := tensorInfos("token_embd.weight", 8, 32, "output_norm.weight", 8)
	for block := range uint32(3) {
		tensors = append(tensors, mlaBlockTensors(fmt.Sprintf("blk.%d.", block))...)
	}
	return append(tensors, tensorInfos(
		"blk.0.indexer.k_norm.weight", 8, "blk.0.indexer.k_norm.bias", 8,
		"blk.0.indexer.proj.weight", 8, 2, "blk.0.indexer.attn_k.weight", 8, 8,
		"blk.0.indexer.attn_q_b.weight", 3, 16,
		"blk.0.ffn_gate.weight", 8, 12, "blk.0.ffn_up.weight", 8, 12,
		"blk.0.ffn_down.weight", 12, 8, "blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_gate_exps.weight", 8, 6, 4, "blk.1.ffn_up_exps.weight", 8, 6, 4,
		"blk.1.ffn_down_exps.weight", 6, 8, 4, "blk.1.ffn_gate_shexp.weight", 8, 6,
		"blk.1.ffn_up_shexp.weight", 8, 6, "blk.1.ffn_down_shexp.weight", 6, 8,
		"blk.2.ffn_gate_inp.weight", 8, 4,
		"blk.2.ffn_gate_exps.weight", 8, 6, 4, "blk.2.ffn_up_exps.weight", 8, 6, 4,
		"blk.2.ffn_down_exps.weight", 6, 8, 4, "blk.2.ffn_gate_shexp.weight", 8, 6,
		"blk.2.ffn_up_shexp.weight", 8, 6, "blk.2.ffn_down_shexp.weight", 6, 8,
		"blk.2.nextn.eh_proj.weight", 16, 8,
		"blk.2.nextn.enorm.weight", 8, "blk.2.nextn.hnorm.weight", 8,
	)...)
}

func deepSeek32Tensors() []gguf.TensorInfo {
	tensors := tensorInfos("token_embd.weight", 8, 32, "output_norm.weight", 8)
	for block := range uint32(2) {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, mlaBlockTensors(prefix)...)
		tensors = append(tensors, tensorInfos(
			prefix+"ffn_gate.weight", 8, 12, prefix+"ffn_up.weight", 8, 12,
			prefix+"ffn_down.weight", 12, 8,
			prefix+"indexer.k_norm.weight", 8, prefix+"indexer.k_norm.bias", 8,
			prefix+"indexer.proj.weight", 8, 2, prefix+"indexer.attn_k.weight", 8, 8,
			prefix+"indexer.attn_q_b.weight", 3, 16,
		)...)
	}
	tensors = append(tensors, mlaBlockTensors("blk.2.")...)
	return append(tensors, tensorInfos(
		"blk.2.ffn_gate_inp.weight", 8, 4,
		"blk.2.ffn_gate_exps.weight", 8, 6, 4,
		"blk.2.ffn_up_exps.weight", 8, 6, 4,
		"blk.2.ffn_down_exps.weight", 6, 8, 4,
		"blk.2.ffn_gate_shexp.weight", 8, 6,
		"blk.2.ffn_up_shexp.weight", 8, 6,
		"blk.2.ffn_down_shexp.weight", 6, 8,
		"blk.2.indexer.k_norm.weight", 8, "blk.2.indexer.k_norm.bias", 8,
		"blk.2.indexer.proj.weight", 8, 2, "blk.2.indexer.attn_k.weight", 8, 8,
		"blk.2.indexer.attn_q_b.weight", 3, 16,
		"blk.2.nextn.eh_proj.weight", 16, 8,
		"blk.2.nextn.enorm.weight", 8, "blk.2.nextn.hnorm.weight", 8,
	)...)
}

func deepSeek4Tensors(compressRatios []uint32) []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"output.weight", 8, 32, "output_hc_fn.weight", 32, 4,
		"output_hc_base.weight", 4, "output_hc_scale.weight", 1,
	)
	for block, ratio := range compressRatios {
		prefix := fmt.Sprintf("blk.%d.", block)
		tensors = append(tensors, tensorInfos(
			prefix+"attn_norm.weight", 8, prefix+"attn_sinks.weight", 2,
			prefix+"attn_q_a.weight", 8, 3, prefix+"attn_q_a_norm.weight", 3,
			prefix+"attn_q_b.weight", 3, 8, prefix+"attn_kv.weight", 8, 4,
			prefix+"attn_kv_a_norm.weight", 4, prefix+"attn_output_a.weight", 8, 3,
			prefix+"attn_output.weight", 3, 8,
			prefix+"hc_attn_fn.weight", 32, 24, prefix+"hc_attn_base.weight", 24,
			prefix+"hc_attn_scale.weight", 3, prefix+"hc_ffn_fn.weight", 32, 24,
			prefix+"hc_ffn_base.weight", 24, prefix+"hc_ffn_scale.weight", 3,
			prefix+"ffn_norm.weight", 8, prefix+"ffn_gate_inp.weight", 8, 4,
			prefix+"ffn_gate_exps.weight", 8, 8, 4, prefix+"ffn_up_exps.weight", 8, 8, 4,
			prefix+"ffn_down_exps.weight", 8, 8, 4, prefix+"ffn_gate_shexp.weight", 8, 8,
			prefix+"ffn_up_shexp.weight", 8, 8, prefix+"ffn_down_shexp.weight", 8, 8,
		)...)
		if block == 0 {
			hash := tensorInfo(prefix+"ffn_gate_tid2eid.weight", 2, 32)
			hash.Type = dtype.I32
			tensors = append(tensors, hash)
		} else {
			tensors = append(tensors, tensorInfo(prefix+"exp_probs_b.bias", 4))
		}
		if ratio != 0 {
			coefficient := uint64(1)
			if ratio == 4 {
				coefficient = 2
			}
			tensors = append(tensors, tensorInfos(
				prefix+"attn_compressor_kv.weight", 8, coefficient*4,
				prefix+"attn_compressor_gate.weight", 8, coefficient*4,
				prefix+"attn_compressor_ape.weight", coefficient*4, uint64(ratio),
				prefix+"attn_compressor_norm.weight", 4,
			)...)
		}
		if ratio == 4 {
			tensors = append(tensors, tensorInfos(
				prefix+"indexer.proj.weight", 8, 2, prefix+"indexer.attn_q_b.weight", 3, 16,
				prefix+"indexer_compressor_kv.weight", 8, 16, prefix+"indexer_compressor_gate.weight", 8, 16,
				prefix+"indexer_compressor_ape.weight", 16, 4, prefix+"indexer_compressor_norm.weight", 8,
			)...)
		}
	}
	return tensors
}

func deepSeek2FamilySpec(architecture string) Spec {
	return Spec{CommonSpec: CommonSpec{Architecture: architecture, BlockCount: 2, EmbeddingLength: 8,
		FeedForwardLength: 12, VocabularySize: 32}, AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2,
		KeyLength: 6, ValueLength: 4, QLoRARank: 3, KVLoRARank: 3, RopeDimensionCount: 2},
		MoESpec: MoESpec{LeadingDenseBlocks: 1, ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 6,
			SharedExpertCount: 1, SharedExpertFF: 6}}
}

func deepSeek2FamilyTensors() []gguf.TensorInfo {
	tensors := tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
	)
	for block := range uint32(2) {
		tensors = append(tensors, mlaBlockTensors(fmt.Sprintf("blk.%d.", block))...)
	}
	return append(tensors, tensorInfos(
		"blk.0.ffn_gate.weight", 8, 12, "blk.0.ffn_up.weight", 8, 12,
		"blk.0.ffn_down.weight", 12, 8, "blk.1.ffn_gate_inp.weight", 8, 4,
		"blk.1.ffn_gate_exps.weight", 8, 6, 4, "blk.1.ffn_up_exps.weight", 8, 6, 4,
		"blk.1.ffn_down_exps.weight", 6, 8, 4, "blk.1.exp_probs_b.bias", 4,
		"blk.1.ffn_gate_shexp.weight", 8, 6, "blk.1.ffn_up_shexp.weight", 8, 6,
		"blk.1.ffn_down_shexp.weight", 6, 8,
	)...)
}

func gpt2Spec(architecture string) Spec {
	return Spec{CommonSpec: CommonSpec{Architecture: architecture, BlockCount: 1, ContextLength: 16,
		EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
		AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4, RopeDisabled: true}}
}

func gpt2Tensors() []gguf.TensorInfo {
	return tensorInfos(
		"token_embd.weight", 8, 32,
		"position_embd.weight", 8, 16,
		"output_norm.weight", 8, "output_norm.bias", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_norm.bias", 8,
		"blk.0.attn_qkv.weight", 8, 24, "blk.0.attn_qkv.bias", 24,
		"blk.0.attn_output.weight", 8, 8, "blk.0.attn_output.bias", 8,
		"blk.0.ffn_norm.weight", 8, "blk.0.ffn_norm.bias", 8,
		"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_up.bias", 16,
		"blk.0.ffn_down.weight", 16, 8, "blk.0.ffn_down.bias", 8,
	)
}

var mptSpec = Spec{CommonSpec: CommonSpec{Architecture: "mpt", BlockCount: 1, ContextLength: 16,
	EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4,
		RopeDisabled: true, MaxALiBiBias: 8}}

var incompleteMPTSpec = Spec{CommonSpec: CommonSpec{Architecture: "mpt", BlockCount: 1, ContextLength: 16,
	EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, LayerNormEpsilon: 1e-5},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 2, KeyLength: 4, ValueLength: 4, RopeDisabled: true}}

func incompleteMPTTensors(extra ...any) []gguf.TensorInfo {
	return append(tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_qkv.weight", 8, 24,
		"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
		"blk.0.ffn_up.weight", 8, 16, "blk.0.ffn_down.weight", 16, 8,
	), tensorInfos(extra...)...)
}

var refactExpertsSpec = Spec{CommonSpec: CommonSpec{Architecture: "refact", BlockCount: 1, ContextLength: 16,
	EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32, RMSNormEpsilon: 1e-5},
	AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4, RopeDisabled: true,
		MaxALiBiBias: 8},
	MoESpec: MoESpec{ExpertCount: 4, ExpertUsedCount: 2, ExpertFeedForward: 16, ExpertWeightsNorm: true,
		ExpertWeightsScale: 1}}

func refactExpertsTensors(extra ...any) []gguf.TensorInfo {
	return append(tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8,
		"blk.0.attn_q.weight", 8, 8, "blk.0.attn_k.weight", 8, 4,
		"blk.0.attn_v.weight", 8, 4, "blk.0.attn_output.weight", 8, 8,
		"blk.0.ffn_norm.weight", 8, "blk.0.ffn_gate_inp.weight", 8, 4,
		"blk.0.ffn_up_exps.weight", 8, 16, 4,
		"blk.0.ffn_down_exps.weight", 16, 8, 4,
	), tensorInfos(extra...)...)
}

func internLM2Tensors(extra ...any) []gguf.TensorInfo {
	return append(tensorInfos(
		"token_embd.weight", 8, 32,
		"output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8,
		"blk.0.attn_q.weight", 8, 8,
		"blk.0.attn_k.weight", 8, 4,
		"blk.0.attn_v.weight", 8, 4,
		"blk.0.attn_output.weight", 8, 8,
		"blk.0.ffn_norm.weight", 8,
		"blk.0.ffn_gate.weight", 8, 16,
		"blk.0.ffn_up.weight", 8, 16,
		"blk.0.ffn_down.weight", 16, 8,
	), tensorInfos(extra...)...)
}

// longRoPECase reads both RoPE factor tables, and chooses the long one past the original context, the short one within it.
func longRoPECase(variant, architecture string, context uint32) weightCase {
	spec := Spec{CommonSpec: CommonSpec{Architecture: architecture, BlockCount: 1, ContextLength: context,
		EmbeddingLength: 8, FeedForwardLength: 16, VocabularySize: 32}, AttentionSpec: AttentionSpec{
		OriginalContextLength: 4096, HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4,
		RopeDimensionCount: 4, RopeScalingType: "longrope"}}
	unread := "blk.0.rope_factors_long.weight"
	if context > spec.OriginalContextLength {
		unread = "blk.0.rope_factors_short.weight"
	}
	return weightCase{name: "NormalRoPELongRoPESelectsContextFactors" + variant, spec: spec,
		tensors: tensorInfos(
			"token_embd.weight", 8, 32, "output_norm.weight", 8,
			"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
			"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
			"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
			"blk.0.ffn_gate.weight", 8, 16, "blk.0.ffn_up.weight", 8, 16,
			"blk.0.ffn_down.weight", 16, 8,
			"blk.0.rope_factors_long.weight", 2,
			"blk.0.rope_factors_short.weight", 2,
		),
		unread: []string{unread}}
}
