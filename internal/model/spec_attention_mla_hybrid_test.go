package model

import (
	"fmt"
	"overgo/internal/gguf"
	"overgo/internal/testcheck"

	"math"

	"strings"

	"testing"
)

func TestReadQwenSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 8,
		".feed_forward_length", 24,
		".attention.head_count", 2,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.FeedForwardLength != 12 || spec.HeadCountKV != 2 || spec.RopeDimensionCount != 4 {
		t.Fatalf("unexpected Qwen spec: %+v", spec)
	}
}

func TestReadChatGLMSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("chatglm",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.RopeDimensionCount != 4 || !usesNormalRoPE(spec.Architecture) || !usesFusedGateUp(spec.Architecture) {
		t.Fatalf("unexpected ChatGLM spec: %+v", spec)
	}
}

func TestReadCogVLMSpecUsesFusedNormalRoPEDecoder(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("cogvlm",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "cogvlm" || spec.RopeDimensionCount != 4 ||
		!usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected CogVLM spec: %+v", spec)
	}
}

func TestReadHunyuanDenseSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("hunyuan-dense",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
		".rope.scaling.alpha", float32(2),
	)}
	spec, err := ReadSpec(file)
	testcheck.NoError(t, err)
	if spec.RopeDimensionCount != 4 || spec.RopeFrequencyBase != 40000 {
		t.Fatalf("unexpected Hunyuan-Dense spec: %+v", spec)
	}
	file.Metadata = append(file.Metadata, gguf.Metadata{
		Key: "hunyuan-dense.rope.dimension_sections",
		Value: gguf.Value{Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeInt32,
			Data: []int32{1, 1, 0, 0}},
	})
	spec = testcheck.Must(ReadSpec(file))(t)
	if spec.RopeSections != [4]int32{1, 1, 0, 0} {
		t.Fatalf("Hunyuan-Dense MRoPE sections = %v", spec.RopeSections)
	}
	file.Metadata[len(file.Metadata)-1].Value.Data = []int32{0, 0, 0}
	if _, err = ReadSpec(file); err == nil || !strings.Contains(err.Error(), "need 4") {
		t.Fatalf("Hunyuan-Dense RoPE sections error = %v", err)
	}
}

func TestReadHunyuanMoESpecDefaultsSharedWidthToModel(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("hunyuan-moe",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 12 || !spec.ExpertWeightsNorm {
		t.Fatalf("unexpected Hunyuan-MoE spec: %+v", spec)
	}
	file.Metadata = file.Metadata[:len(file.Metadata)-1]
	if _, err := ReadSpec(file); err == nil {
		t.Fatal("Hunyuan-MoE accepted missing expert width")
	}
}

func TestReadHunyuanVLSpecUsesOptionalMRoPEAndXDRoPE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("hunyuan_vl",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
		".rope.scaling.alpha", float32(2),
		".vocab_size", 32,
		".rope.dimension_sections", []int32{1, 1, 0, 0},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "hunyuan_vl" || spec.RopeDimensionCount != 4 ||
		spec.RopeFrequencyBase != 40000 || spec.RopeSections != [4]int32{1, 1, 0, 0} ||
		!usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected Hunyuan-VL spec: %+v", spec)
	}
}

func TestReadAFMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("afmoe",
		".block_count", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_count", 2,
		".expert_weights_scale", 2.826,
		".expert_weights_norm", true,
		".rope.freq_base", float32(10000),
		".attention.sliding_window", 64,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "afmoe" || spec.ExpertGatingFunc != expertGatingSigmoid ||
		spec.SharedExpertCount != 2 || spec.SharedExpertFF != 12 ||
		!spec.ExpertWeightsNorm || spec.NoRopeLayerStep != 4 ||
		!spec.IsSlidingLayer(0) || spec.InputEmbeddingScale() != float32(math.Sqrt(8)) {
		t.Fatalf("unexpected AFMoE spec: %+v", spec)
	}
}

func TestReadChameleonSandwichSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("chameleon",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".swin_norm", true,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "chameleon" || !spec.SandwichNorm ||
		spec.QKNormEpsilon != 1e-5 || spec.KeyLength != 4 {
		t.Fatalf("unexpected Chameleon spec: %+v", spec)
	}
}

func TestReadLFM2HybridSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("lfm2",
		".block_count", 3,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", []uint32{0, 1, 0},
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".shortconv.l_cache", 4,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "lfm2" || spec.HeadCountKV != 1 ||
		spec.ShortConvCacheLength != 4 || !spec.IsRecurrentLayer(0) ||
		spec.IsRecurrentLayer(1) || !spec.IsRecurrentLayer(2) {
		t.Fatalf("unexpected LFM2 spec: %+v", spec)
	}
}

func TestReadLFM2MoEHybridSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("lfm2moe",
		".block_count", 3,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".expert_feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_weights_scale", 1.25,
		metadata("lfm2moe.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", []uint32{0, 1, 0},
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".shortconv.l_cache", 4,
		".attention.sliding_window", 128,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "lfm2moe" || spec.HeadCountKV != 1 ||
		spec.ShortConvCacheLength != 4 || spec.LeadingDenseBlocks != 1 ||
		spec.ExpertCount != 8 || spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
		spec.ExpertWeightsScale != 1.25 || spec.ExpertGatingFunc != expertGatingSigmoid ||
		!spec.IsRecurrentLayer(0) || spec.IsRecurrentLayer(1) || !spec.IsRecurrentLayer(2) ||
		!spec.IsSlidingLayer(1) {
		t.Fatalf("unexpected LFM2-MoE spec: %+v", spec)
	}
}

func TestReadPLMMLASpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("plm",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".attention.key_length", 6,
		".attention.value_length", 4,
		".attention.kv_lora_rank", 3,
		".rope.dimension_count", 2,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "plm" || spec.KVLoRARank != 3 || spec.RopeDimensionCount != 2 {
		t.Fatalf("unexpected PLM spec: %+v", spec)
	}
}

func TestReadMiniCPM3Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("minicpm3",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".attention.key_length", 6,
		".attention.q_lora_rank", 3,
		".attention.kv_lora_rank", 3,
		".rope.dimension_count", 2,
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	defaults := spec.Profile().MetadataDefaults
	if spec.QLoRARank != 3 || spec.KVLoRARank != 3 || spec.KeyLength != 6 || spec.ValueLength != 4 ||
		spec.RopeDimensionCount != 2 || spec.RopeFrequencyBase != 10000 ||
		spec.EmbeddingScale != defaults.EmbeddingScale ||
		spec.LogitScale != defaults.LogitScaleNumerator/float32(spec.EmbeddingLength) ||
		spec.ResidualScale != defaults.ResidualScalePerSqrtBlock/float32(math.Sqrt(float64(spec.BlockCount))) {
		t.Fatalf("unexpected MiniCPM3 spec: %+v", spec)
	}
}

func TestReadDeepSeek2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("deepseek2",
		".block_count", 4,
		".context_length", 16384,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length_mla", 6,
		".attention.value_length_mla", 4,
		".attention.q_lora_rank", 3,
		".attention.kv_lora_rank", 3,
		".rope.dimension_count", 2,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "yarn",
		".rope.scaling.factor", float32(4),
		".rope.scaling.original_context_length", 4096,
		".rope.scaling.yarn_log_multiplier", 0.1,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".attention.temperature_scale", 0.1,
		".attention.temperature_length", 8192,
		".leading_dense_block_count", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_count", 1,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.QLoRARank != 3 || spec.KVLoRARank != 3 || spec.KeyLength != 6 || spec.ValueLength != 4 ||
		spec.RopeDimensionCount != 2 || spec.RopeScalingType != "yarn" ||
		spec.RopeYaRNLogMultiplier != 1 || spec.LeadingDenseBlocks != 1 ||
		spec.SharedExpertFF != 6 || spec.ExpertGatingFunc != expertGatingSoftmax || spec.AttentionTempFloor != 8192 {
		t.Fatalf("unexpected DeepSeek2 spec: %+v", spec)
	}
	wantAttentionFactor := float32(1 / (1 + 0.1*math.Log(4)))
	if spec.YaRNAttentionFactor != wantAttentionFactor {
		t.Fatalf("DeepSeek2 YaRN attention factor = %v, want %v", spec.YaRNAttentionFactor, wantAttentionFactor)
	}
	profile := spec.Profile()
	profile.Experts.Routing = expertRouteSigmoid
	sigmoid := testcheck.Must(ReadSpecWithProfile(file, profile))(t)
	if sigmoid.ExpertGatingFunc != expertGatingSigmoid {
		t.Fatalf("profile-selected expert gating = %d", sigmoid.ExpertGatingFunc)
	}
}

func TestReadGLMDSASpec(t *testing.T) {
	prefix := "glm-dsa."
	file := &gguf.File{Metadata: archMetadata("glm-dsa",
		prefix+"block_count", 7,
		prefix+"nextn_predict_layers", 1,
		prefix+"context_length", 1048576,
		prefix+"embedding_length", 8,
		prefix+"feed_forward_length", 12,
		prefix+"vocab_size", 32,
		prefix+"attention.head_count", 2,
		prefix+"attention.head_count_kv", 1,
		prefix+"attention.key_length_mla", 6,
		prefix+"attention.value_length_mla", 4,
		prefix+"attention.q_lora_rank", 3,
		prefix+"attention.kv_lora_rank", 3,
		prefix+"rope.dimension_count", 2,
		prefix+"rope.freq_base", float32(10000),
		prefix+"rope.scaling.type", "yarn",
		prefix+"rope.scaling.factor", float32(8),
		prefix+"rope.scaling.original_context_length", 131072,
		prefix+"rope.scaling.yarn_log_multiplier", 0.1,
		prefix+"attention.layer_norm_rms_epsilon", 1e-6,
		prefix+"leading_dense_block_count", 1,
		prefix+"expert_count", 4,
		prefix+"expert_used_count", 2,
		prefix+"expert_feed_forward_length", 6,
		prefix+"expert_shared_count", 1,
		prefix+"attention.indexer.head_count", 2,
		prefix+"attention.indexer.key_length", 8,
		prefix+"attention.indexer.top_k", 4,
		prefix+"rope.dimension_sections", []int32{1, 0, 0, 0},
		prefix+"attention.indexer.types", []uint32{1, 1, 1, 0, 0, 0},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "glm-dsa" || spec.BlockCount != 6 || spec.NextNPredictLayers != 1 ||
		spec.IndexerHeadCount != 2 || spec.IndexerKeyLength != 8 ||
		spec.IndexerTopK != 4 || spec.ExpertGatingFunc != expertGatingSigmoid || spec.RopeScalingType != "yarn" ||
		spec.RopeYaRNLogMultiplier != 1 || !spec.LayerHasFullIndexer(2) ||
		spec.LayerHasFullIndexer(3) || spec.RopeSections != [4]int32{1, 0, 0, 0} {
		t.Fatalf("unexpected GLM-DSA spec: %+v", spec)
	}
	withoutSections := &gguf.File{}
	for _, item := range file.Metadata {
		if item.Key != prefix+"rope.dimension_sections" {
			withoutSections.Metadata = append(withoutSections.Metadata, item)
		}
	}
	if _, err := ReadSpec(withoutSections); err != nil {
		t.Fatalf("optional GLM-DSA RoPE sections: %v", err)
	}
}

func TestReadDeepSeek32Spec(t *testing.T) {
	prefix := "deepseek32."
	file := &gguf.File{Metadata: archMetadata("deepseek32",
		prefix+"block_count", 63,
		prefix+"nextn_predict_layers", 1,
		prefix+"context_length", 163840,
		prefix+"embedding_length", 8,
		prefix+"feed_forward_length", 12,
		prefix+"vocab_size", 32,
		prefix+"attention.head_count", 2,
		prefix+"attention.head_count_kv", 1,
		prefix+"attention.key_length_mla", 6,
		prefix+"attention.value_length_mla", 4,
		prefix+"attention.q_lora_rank", 3,
		prefix+"attention.kv_lora_rank", 3,
		prefix+"rope.dimension_count", 2,
		prefix+"rope.freq_base", float32(10000),
		prefix+"rope.scaling.type", "yarn",
		prefix+"rope.scaling.factor", float32(8),
		prefix+"rope.scaling.original_context_length", 4096,
		prefix+"rope.scaling.yarn_log_multiplier", 0.1,
		prefix+"attention.layer_norm_rms_epsilon", 1e-6,
		prefix+"leading_dense_block_count", 1,
		prefix+"expert_count", 4,
		prefix+"expert_used_count", 2,
		prefix+"expert_feed_forward_length", 6,
		prefix+"expert_shared_count", 1,
		metadata(prefix+"expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		prefix+"attention.indexer.head_count", 2,
		prefix+"attention.indexer.key_length", 8,
		prefix+"attention.indexer.top_k", 4,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "deepseek32" || spec.BlockCount != 62 || spec.NextNPredictLayers != 1 ||
		spec.IndexerHeadCount != 2 || spec.IndexerKeyLength != 8 || spec.IndexerTopK != 4 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || spec.LayerNormEpsilon != 1e-6 ||
		!spec.LayerHasFullIndexer(0) || !spec.LayerHasFullIndexer(61) {
		t.Fatalf("unexpected DeepSeek 3.2 spec: %+v", spec)
	}
}

func TestReadDeepSeek4Spec(t *testing.T) {
	prefix := "deepseek4."
	ratios := make([]uint32, 44)
	ratios[0], ratios[1], ratios[2] = 0, 4, 128
	file := &gguf.File{Metadata: archMetadata("deepseek4",
		prefix+"block_count", 43,
		prefix+"context_length", 16384,
		prefix+"embedding_length", 8,
		prefix+"feed_forward_length", 12,
		prefix+"vocab_size", 32,
		prefix+"attention.head_count", 2,
		prefix+"attention.head_count_kv", 1,
		prefix+"attention.key_length", 4,
		prefix+"attention.value_length", 4,
		prefix+"attention.q_lora_rank", 3,
		prefix+"attention.sliding_window", 128,
		prefix+"attention.indexer.head_count", 2,
		prefix+"attention.indexer.key_length", 8,
		prefix+"attention.indexer.top_k", 4,
		prefix+"attention.output_group_count", 1,
		prefix+"attention.output_lora_rank", 3,
		prefix+"attention.compress_rope_freq_base", float32(10000),
		prefix+"hyper_connection.count", 4,
		prefix+"hyper_connection.sinkhorn_iterations", 2,
		prefix+"hyper_connection.epsilon", 1e-6,
		prefix+"hash_layer_count", 1,
		prefix+"expert_count", 4,
		prefix+"expert_used_count", 2,
		prefix+"expert_feed_forward_length", 8,
		prefix+"expert_shared_count", 1,
		metadata(prefix+"expert_gating_func", gguf.ValueTypeUint32, expertGatingSqrtSoftplus),
		prefix+"expert_weights_scale", 1.25,
		prefix+"expert_weights_norm", true,
		prefix+"swiglu_clamp_exp", float32(7),
		prefix+"swiglu_clamp_shexp", float32(6),
		prefix+"rope.dimension_count", 2,
		prefix+"rope.freq_base", float32(10000),
		prefix+"rope.scaling.type", "yarn",
		prefix+"rope.scaling.factor", float32(4),
		prefix+"rope.scaling.original_context_length", 4096,
		prefix+"attention.layer_norm_rms_epsilon", 1e-6,
		gguf.Metadata{Key: prefix + "attention.compress_ratios", Value: gguf.Value{Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeUint32, Data: ratios}},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "deepseek4" || spec.BlockCount != 43 || spec.QLoRARank != 3 ||
		len(spec.CompressRatios) != 43 || spec.CompressRatios[1] != 4 || spec.CompressRatios[2] != 128 || spec.HyperConnectionCount != 4 ||
		spec.AttentionOutputGroups != 1 || spec.AttentionOutputRank != 3 || spec.HashLayerCount != 1 ||
		spec.ExpertGatingFunc != expertGatingSqrtSoftplus || spec.SharedExpertFF != 8 || spec.LayerExpertSwiGLUClamp(0) != 7 ||
		spec.LayerSharedSwiGLUClampLimit(0) != 6 || !usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected DeepSeek 4 spec: %+v", spec)
	}
}

func TestReadMistral4Spec(t *testing.T) {
	prefix := "mistral4."
	file := &gguf.File{Metadata: archMetadata("mistral4",
		prefix+"block_count", 4,
		prefix+"context_length", 16384,
		prefix+"embedding_length", 8,
		prefix+"feed_forward_length", 12,
		prefix+"vocab_size", 32,
		prefix+"attention.head_count", 2,
		prefix+"attention.head_count_kv", 1,
		prefix+"attention.key_length_mla", 6,
		prefix+"attention.value_length_mla", 4,
		prefix+"attention.q_lora_rank", 3,
		prefix+"attention.kv_lora_rank", 3,
		prefix+"rope.dimension_count", 2,
		prefix+"rope.freq_base", float32(10000),
		prefix+"attention.layer_norm_rms_epsilon", 1e-6,
		prefix+"leading_dense_block_count", 1,
		prefix+"expert_count", 4,
		prefix+"expert_used_count", 2,
		prefix+"expert_feed_forward_length", 6,
		prefix+"expert_shared_count", 1,
		prefix+"attention.temperature_scale", 0.1,
		prefix+"attention.temperature_length", 8192,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "mistral4" || spec.QLoRARank != 3 || spec.KVLoRARank != 3 ||
		spec.KeyLength != 6 || spec.ValueLength != 4 || spec.LeadingDenseBlocks != 1 ||
		spec.ExpertCount != 4 || spec.ExpertUsedCount != 2 || spec.SharedExpertFF != 6 ||
		spec.AttentionTempFloor != 8192 {
		t.Fatalf("unexpected Mistral 4 spec: %+v", spec)
	}
}

func TestReadDenseDeepSeek2LiteSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("deepseek2",
		".block_count", 27,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length_mla", 6,
		".attention.value_length_mla", 4,
		".attention.kv_lora_rank", 3,
		".rope.dimension_count", 2,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".leading_dense_block_count", 27,
		".expert_feed_forward_length", 12,
		".expert_shared_count", 0,
	)}
	profile, ok := LookupArchitecture("deepseek2")
	if !ok {
		t.Fatal("DeepSeek2 profile is absent")
	}
	profile.Validation.QLoRARankOptional = true
	spec := testcheck.Must(ReadSpecWithProfile(file, profile))(t)
	if spec.QLoRARank != 0 || spec.ExpertCount != 0 || spec.ExpertUsedCount != 0 ||
		spec.LeadingDenseBlocks != spec.BlockCount || spec.HeadCountKV != 1 {
		t.Fatalf("unexpected dense DeepSeek2 spec: %+v", spec)
	}
}

func TestReadQwen2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen2",
		".block_count", 28,
		".context_length", 32768,
		".embedding_length", 3584,
		".feed_forward_length", 18944,
		".attention.head_count", 28,
		".attention.head_count_kv", 4,
		".attention.key_length", 128,
		".attention.value_length", 128,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen2" || spec.BlockCount != 28 || spec.KeyLength != 128 {
		t.Fatalf("unexpected Qwen 2 spec: %+v", spec)
	}
}

func TestReadGPT2AndStarCoderLearnedPositionSpecs(t *testing.T) {
	for _, architecture := range []string{"gpt2", "starcoder"} {
		t.Run(architecture, func(t *testing.T) {
			prefix := architecture + "."
			file := &gguf.File{Metadata: archMetadata(architecture,
				prefix+"block_count", 2,
				prefix+"context_length", 128,
				prefix+"embedding_length", 16,
				prefix+"feed_forward_length", 64,
				prefix+"attention.head_count", 4,
				prefix+"attention.layer_norm_epsilon", 1e-5,
				prefix+"vocab_size", 32,
			)}
			spec := testcheck.Must(ReadSpec(file))(t)
			if spec.Architecture != architecture || spec.HeadCountKV != 4 ||
				spec.KeyLength != 4 || !spec.RopeDisabled || spec.UsesRoPE(0) ||
				!spec.UsesLayerNorm() {
				t.Fatalf("unexpected learned-position spec: %+v", spec)
			}
		})
	}
}

func TestReadBloomALiBiSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("bloom",
		".block_count", 2,
		".context_length", 128,
		".embedding_length", 16,
		".feed_forward_length", 64,
		".attention.head_count", 4,
		".attention.layer_norm_epsilon", 1e-5,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if !spec.RopeDisabled || spec.MaxALiBiBias != 8 || spec.HeadCountKV != 4 ||
		!spec.UsesLayerNorm() {
		t.Fatalf("unexpected Bloom spec: %+v", spec)
	}
}

func TestReadMPTAndRefactALiBiSpecs(t *testing.T) {
	tests := []struct {
		architecture string
		layerNorm    bool
	}{
		{architecture: "mpt", layerNorm: true},
		{architecture: "refact", layerNorm: false},
	}
	for _, test := range tests {
		t.Run(test.architecture, func(t *testing.T) {
			prefix := test.architecture + "."
			metadataItems := archMetadata("",
				metadata("general.architecture", gguf.ValueTypeString, test.architecture),
				prefix+"block_count", 2,
				prefix+"context_length", 128,
				prefix+"embedding_length", 16,
				prefix+"feed_forward_length", 64,
				prefix+"attention.head_count", 4,
				prefix+"attention.head_count_kv", 2,
				prefix+"attention.max_alibi_bias", float32(8),
				prefix+"vocab_size", 32,
			)
			if test.layerNorm {
				if test.architecture == "mpt" {
					metadataItems = append(metadataItems, metadata(
						prefix+"attention.clamp_kqv", gguf.ValueTypeFloat32, float32(4),
					))
				}
				metadataItems = append(metadataItems, metadata(
					prefix+"attention.layer_norm_epsilon", gguf.ValueTypeFloat32, float32(1e-5),
				))
			} else {
				metadataItems = append(metadataItems, metadata(
					prefix+"attention.layer_norm_rms_epsilon", gguf.ValueTypeFloat32, float32(1e-5),
				))
			}
			spec := testcheck.Must(ReadSpec(&gguf.File{Metadata: metadataItems}))(t)
			if !spec.RopeDisabled || spec.MaxALiBiBias != 8 ||
				spec.HeadCountKV != 2 || spec.UsesLayerNorm() != test.layerNorm {
				t.Fatalf("unexpected %s spec: %+v", test.architecture, spec)
			}
			if test.architecture == "mpt" && spec.AttentionClamp != 4 {
				t.Fatalf("MPT clamp = %g, want 4", spec.AttentionClamp)
			}
		})
	}
}

func TestReadRefactMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("refact",
		".block_count", 2,
		".context_length", 128,
		".embedding_length", 16,
		".feed_forward_length", 64,
		".attention.head_count", 4,
		".attention.head_count_kv", 2,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".vocab_size", 32,
		".expert_count", 8,
		".expert_used_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertCount != 8 || spec.ExpertUsedCount != 2 ||
		spec.ExpertFeedForward != 64 || !spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1 {
		t.Fatalf("unexpected Refact MoE spec: %+v", spec)
	}
}

func TestReadInternLM2EXAONEAndXVERSESpecs(t *testing.T) {
	for _, architecture := range []string{"internlm2", "exaone", "xverse"} {
		t.Run(architecture, func(t *testing.T) {
			prefix := architecture + "."
			file := &gguf.File{Metadata: archMetadata(architecture,
				prefix+"block_count", 2,
				prefix+"context_length", 4096,
				prefix+"embedding_length", 128,
				prefix+"feed_forward_length", 256,
				prefix+"attention.head_count", 4,
				prefix+"attention.head_count_kv", 2,
				prefix+"rope.freq_base", float32(10000),
				prefix+"attention.layer_norm_rms_epsilon", 1e-6,
			)}
			spec := testcheck.Must(ReadSpec(file))(t)
			if spec.Architecture != architecture ||
				spec.KeyLength != 32 ||
				spec.ValueLength != 32 {
				t.Fatalf("unexpected %s spec: %+v", architecture, spec)
			}
		})
	}
}

func TestReadOLMo2SlidingSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("olmo2",
		".block_count", 32,
		".context_length", 4096,
		".embedding_length", 4096,
		".feed_forward_length", 11008,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".attention.sliding_window", 1024,
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "olmo2" ||
		spec.SlidingWindow != 1024 ||
		spec.SlidingPattern != 4 ||
		spec.RopeFrequencySWA != 20000 ||
		!spec.IsSlidingLayer(0) ||
		!spec.IsSlidingLayer(2) ||
		spec.IsSlidingLayer(3) {
		t.Fatalf("unexpected OLMo2 spec: %+v", spec)
	}
}

func TestReadCohere2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("cohere2",
		".block_count", 32,
		".context_length", 131072,
		".embedding_length", 4096,
		".feed_forward_length", 14336,
		".vocab_size", 256000,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".rope.dimension_count", 32,
		".attention.sliding_window", 4096,
		".attention.sliding_window_pattern", 4,
		".attention.layer_norm_epsilon", 1e-5,
		".logit_scale", 0.125,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "cohere2" ||
		spec.VocabularySize != 256000 ||
		spec.RopeDimensionCount != 32 ||
		spec.SlidingWindow != 4096 ||
		spec.SlidingPattern != 4 ||
		spec.NoRopeLayerStep != 4 ||
		!spec.IsSlidingLayer(2) || spec.IsSlidingLayer(3) ||
		!spec.UsesRoPE(2) || spec.UsesRoPE(3) ||
		!spec.UsesWeightOnlyLayerNorm() ||
		spec.OutputLogitMultiplier() != 0.125 {
		t.Fatalf("unexpected Cohere2 spec: %+v", spec)
	}
}

func TestReadCohere2ArraySlidingSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("cohere2",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".rope.dimension_count", 4,
		".attention.sliding_window", 128,
		".attention.layer_norm_epsilon", 1e-5,
		".logit_scale", 0.5,
		".attention.sliding_window_pattern", []bool{true, false, true, false},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if len(spec.SlidingLayers) != 4 || spec.NoRopeLayerStep != 0 ||
		!spec.IsSlidingLayer(0) || spec.IsSlidingLayer(1) ||
		!spec.IsSlidingLayer(2) || spec.IsSlidingLayer(3) ||
		!spec.UsesRoPE(0) || spec.UsesRoPE(1) ||
		!spec.UsesRoPE(2) || spec.UsesRoPE(3) {
		t.Fatalf("unexpected Cohere2 array spec: %+v", spec)
	}
}

func TestReadCohere2MoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("cohere2moe",
		".block_count", 5,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".rope.dimension_count", 4,
		".attention.sliding_window", 128,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".logit_scale", 0.5,
		".nextn_predict_layers", 1,
		".leading_dense_block_count", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_count", 1,
		".expert_weights_norm", true,
		".expert_weights_scale", 1.25,
		".attention.sliding_window_pattern", []bool{false, true, false, true},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "cohere2moe" || spec.BlockCount != 4 || spec.RMSNormEpsilon != 1e-5 ||
		spec.NextNPredictLayers != 1 ||
		spec.UsesWeightOnlyLayerNorm() || spec.LeadingDenseBlocks != 1 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 6 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || !spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1.25 ||
		spec.IsSlidingLayer(0) || !spec.IsSlidingLayer(1) ||
		!spec.UsesRoPE(0) || !spec.UsesRoPE(1) || spec.UsesRoPE(2) ||
		spec.OutputLogitMultiplier() != 0.5 {
		t.Fatalf("unexpected Cohere2-MoE spec: %+v", spec)
	}
}

func TestReadHYV3SpecPreservesNextNCount(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("hy_v3",
		".block_count", 5,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".nextn_predict_layers", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_weights_norm", true,
		".expert_weights_scale", 1.25,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "hy_v3" || spec.BlockCount != 4 || spec.NextNPredictLayers != 1 || spec.RMSNormEpsilon != 1e-5 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 6 || spec.ExpertGatingFunc != expertGatingSigmoid ||
		!spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1.25 ||
		spec.RopeDimensionCount != 4 || usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected HY-V3 spec: %+v", spec)
	}
}

func TestReadDeepSeek2OCRSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("deepseek2-ocr",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".leading_dense_block_count", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "deepseek2-ocr" || spec.LeadingDenseBlocks != 1 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 12 ||
		spec.ExpertGatingFunc != expertGatingSoftmax || spec.RopeDimensionCount != 4 ||
		spec.RopeFrequencyBase != 10000 || usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected DeepSeek2-OCR spec: %+v", spec)
	}
	spec.RopeScalingType = "linear"
	spec.RopeScalingFactor = 2
	if err := spec.validate(); err == nil {
		t.Fatal("expected DeepSeek2-OCR RoPE scaling rejection")
	}
}

func TestReadCommandRSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("command-r",
		".block_count", 40,
		".context_length", 131072,
		".embedding_length", 8192,
		".feed_forward_length", 22528,
		".attention.head_count", 64,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(8000000),
		".attention.layer_norm_epsilon", 1e-5,
		".logit_scale", 0.0625,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "command-r" || spec.KeyLength != 128 ||
		!spec.UsesWeightOnlyLayerNorm() || !spec.UsesRoPE(39) ||
		spec.OutputLogitMultiplier() != 0.0625 {
		t.Fatalf("unexpected Command R spec: %+v", spec)
	}
}

func TestReadPLaMoSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("plamo",
		".block_count", 40,
		".context_length", 4096,
		".embedding_length", 5120,
		".feed_forward_length", 13824,
		".attention.head_count", 40,
		".attention.head_count_kv", 5,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "plamo" || spec.KeyLength != 128 ||
		!usesParallelResidual(spec.Architecture) {
		t.Fatalf("unexpected PLaMo spec: %+v", spec)
	}
}

func TestReadPLaMo3Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("plamo3",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", []uint32{12, 16},
		".attention.head_count", []uint32{2, 4},
		".attention.head_count_kv", []uint32{1, 2},
		".attention.key_length", 2,
		".attention.value_length", 2,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".attention.sliding_window", 128,
		".attention.sliding_window_pattern", 2,
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.LayerHeadCount(0) != 2 || spec.LayerHeadCount(1) != 4 ||
		spec.LayerKVHeadCount(0) != 1 || spec.LayerKVHeadCount(1) != 2 ||
		spec.LayerFeedForwardLength(0) != 12 || spec.LayerFeedForwardLength(1) != 16 ||
		!spec.IsSlidingLayer(0) || spec.IsSlidingLayer(1) ||
		spec.RopeFrequencySWA != 20000 || usesNormalRoPE(spec.Architecture) ||
		!hasPostNorm(spec.Architecture) || !usesFusedGateUp(spec.Architecture) {
		t.Fatalf("unexpected PLaMo 3 spec: %+v", spec)
	}
}

func TestReadJaisSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("jais",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.max_alibi_bias", float32(8),
		".attention.layer_norm_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "jais" || spec.HeadCountKV != 2 || spec.KeyLength != 4 ||
		spec.AttentionScale != 0.25 || spec.MaxALiBiBias != 8 || spec.UsesRoPE(0) ||
		!spec.UsesLayerNorm() || !spec.RequiresLayerNormBias() {
		t.Fatalf("unexpected Jais spec: %+v", spec)
	}
}

func TestReadStableLMSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("stablelm",
		".block_count", 40,
		".context_length", 4096,
		".embedding_length", 5120,
		".feed_forward_length", 13824,
		".attention.head_count", 40,
		".attention.head_count_kv", 5,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 32,
		".attention.layer_norm_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "stablelm" || spec.KeyLength != 128 ||
		spec.RopeDimensionCount != 32 || !spec.UsesLayerNorm() {
		t.Fatalf("unexpected StableLM spec: %+v", spec)
	}
}

func TestReadPhi2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("phi2",
		".block_count", 32,
		".context_length", 2048,
		".embedding_length", 2560,
		".feed_forward_length", 10240,
		".attention.head_count", 32,
		".attention.head_count_kv", 32,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 32,
		".attention.layer_norm_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "phi2" || spec.KeyLength != 80 ||
		spec.RopeDimensionCount != 32 || !spec.UsesLayerNorm() ||
		!usesParallelResidual(spec.Architecture) {
		t.Fatalf("unexpected Phi-2 spec: %+v", spec)
	}
}

func TestReadGPTJSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gptj",
		".block_count", 28,
		".context_length", 2048,
		".embedding_length", 4096,
		".feed_forward_length", 16384,
		".attention.head_count", 16,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 64,
		".attention.layer_norm_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gptj" || spec.HeadCountKV != 16 || spec.KeyLength != 256 ||
		spec.RopeDimensionCount != 64 || spec.RopeFrequencyBase != 10000 ||
		!spec.UsesLayerNorm() || !spec.RequiresLayerNormBias() ||
		!usesNormalRoPE(spec.Architecture) || !usesParallelResidual(spec.Architecture) ||
		!usesGELU(spec.Architecture) {
		t.Fatalf("unexpected GPT-J spec: %+v", spec)
	}
}

func TestReadGPTJSpecRejectsInvalidRotaryWidth(t *testing.T) {
	for _, width := range []uint32{0, 3, 6} {
		t.Run(fmt.Sprint(width), func(t *testing.T) {
			file := &gguf.File{Metadata: archMetadata("gptj",
				".block_count", 1,
				".context_length", 16,
				".embedding_length", 8,
				".feed_forward_length", 12,
				".attention.head_count", 2,
				".rope.freq_base", float32(10000),
				metadata("gptj.rope.dimension_count", gguf.ValueTypeUint32, width),
				".attention.layer_norm_epsilon", 1e-5,
			)}
			if _, err := ReadSpec(file); err == nil {
				t.Fatal("expected invalid GPT-J rotary width")
			}
		})
	}
}

func TestReadPhi3LongRoPESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("phi3",
		".block_count", 32,
		".context_length", 131072,
		".embedding_length", 3072,
		".feed_forward_length", 8192,
		".attention.head_count", 32,
		".attention.head_count_kv", 32,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 96,
		".rope.scaling.type", "longrope",
		".rope.scaling.original_context_length", 4096,
		".rope.scaling.attn_factor", 1.19,
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "phi3" || spec.KeyLength != 96 ||
		spec.RopeScalingType != "longrope" || spec.OriginalContextLength != 4096 ||
		spec.RopeAttentionFactor != 1.19 || spec.RMSNormEpsilon != 1e-5 {
		t.Fatalf("unexpected Phi-3 spec: %+v", spec)
	}
}

func TestReadApertusSpecWithLayerXIELU(t *testing.T) {
	floatArray := func(key string, values ...float32) gguf.Metadata {
		return gguf.ArrayMetadata(key, gguf.ValueTypeFloat32, values)
	}
	file := &gguf.File{Metadata: archMetadata("apertus",
		".block_count", 2,
		".context_length", 32768,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "longrope",
		".rope.scaling.original_context_length", 8192,
		".rope.scaling.attn_factor", 1.2,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".xielu.alpha_n", 0.8,
		floatArray("apertus.xielu.alpha_p", 0.1, 0.2),
		floatArray("apertus.xielu.beta", 0.5, 0.6),
		".xielu.eps", float32(-1e-6),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "apertus" || spec.RopeDimensionCount != 4 ||
		spec.OriginalContextLength != 8192 || spec.RopeAttentionFactor != 1.2 ||
		len(spec.XIELUAlphaN) != 2 || spec.XIELUAlphaN[1] != 0.8 ||
		spec.XIELUAlphaP[1] != 0.2 || spec.XIELUBeta[0] != 0.5 ||
		spec.XIELUEpsilon[1] != -1e-6 {
		t.Fatalf("unexpected Apertus spec: %+v", spec)
	}
}

func TestReadGPTNeoXSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gptneox",
		".block_count", 24,
		".context_length", 2048,
		".embedding_length", 1024,
		".feed_forward_length", 4096,
		".attention.head_count", 16,
		".rope.dimension_count", 16,
		".attention.layer_norm_epsilon", 1e-5,
		".use_parallel_residual", true,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gptneox" || spec.HeadCountKV != 16 ||
		spec.KeyLength != 64 || spec.RopeDimensionCount != 16 ||
		spec.RopeFrequencyBase != 10000 || !spec.ParallelResidual ||
		!spec.UsesLayerNorm() {
		t.Fatalf("unexpected GPT-NeoX spec: %+v", spec)
	}
}

func TestReadTextGLM4Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("glm4",
		".block_count", 40,
		".context_length", 131072,
		".embedding_length", 4096,
		".feed_forward_length", 13696,
		".attention.head_count", 32,
		".attention.head_count_kv", 2,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 64,
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "glm4" || spec.KeyLength != 128 ||
		spec.RopeDimensionCount != 64 || !usesNormalRoPE(spec.Architecture) ||
		!hasPostNorm(spec.Architecture) || !usesFusedGateUp(spec.Architecture) {
		t.Fatalf("unexpected GLM4 spec: %+v", spec)
	}

	file.Metadata = append(file.Metadata, metadata("glm4.nextn_predict_layers", gguf.ValueTypeUint32, uint32(1)))
	nextNSpec := testcheck.Must(ReadSpec(file))(t)
	if nextNSpec.BlockCount != 39 || nextNSpec.NextNPredictLayers != 1 {
		t.Fatalf("GLM4 NextN tail was not preserved: %+v", nextNSpec)
	}
	file.Metadata[len(file.Metadata)-1] = gguf.Metadata{
		Key: "glm4.rope.dimension_sections",
		Value: gguf.Value{
			Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeInt32,
			Data: []int32{16, 24, 24, 0},
		},
	}
	spec = testcheck.Must(ReadSpec(file))(t)
	if spec.RopeSections != [4]int32{16, 24, 24, 0} {
		t.Fatalf("GLM4 MRoPE sections = %v", spec.RopeSections)
	}
}

func TestReadEXAONE4Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("exaone4",
		".block_count", 64,
		".context_length", 32768,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "exaone4" || spec.RopeDimensionCount != 4 ||
		spec.SlidingWindow != 4096 || spec.SlidingPattern != 4 ||
		spec.NoRopeLayerStep != 4 || !spec.IsSlidingLayer(0) ||
		spec.IsSlidingLayer(3) || !spec.UsesRoPE(0) || spec.UsesRoPE(3) ||
		!usesPostOnlyNorm(spec.Architecture) {
		t.Fatalf("unexpected EXAONE 4 spec: %+v", spec)
	}
	file.Metadata[1] = metadata("exaone4.block_count", gguf.ValueTypeUint32, uint32(65))
	file.Metadata = append(file.Metadata, metadata("exaone4.nextn_predict_layers", gguf.ValueTypeUint32, uint32(1)))
	nextNSpec := testcheck.Must(ReadSpec(file))(t)
	if nextNSpec.BlockCount != 64 || nextNSpec.NextNPredictLayers != 1 ||
		nextNSpec.SlidingWindow != 4096 {
		t.Fatalf("EXAONE 4 NextN tail was not preserved: %+v", nextNSpec)
	}
}
