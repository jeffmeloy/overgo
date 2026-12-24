package model

import (
	"overgo/internal/gguf"
	"overgo/internal/testcheck"

	"math"

	"testing"
)

func TestReadQwen3Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen3",
		"general.name", "fixture",
		".block_count", 36,
		".context_length", 40960,
		".embedding_length", 2560,
		".feed_forward_length", 9728,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".attention.key_length", 128,
		".attention.value_length", 128,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		"tokenizer.ggml.tokens", []string{"a", "b", "c"},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen3" || spec.BlockCount != 36 || spec.VocabularySize != 3 {
		t.Fatalf("unexpected spec: %+v", spec)
	}
	profile, _ := LookupArchitecture("qwen3")
	profile.LayerTopology = LayerTopologyCausalPostQKNormSkip
	resolved := testcheck.Must(ReadSpecWithProfile(file, profile))(t)
	if resolved.Profile().LayerTopology != LayerTopologyCausalPostQKNormSkip {
		t.Fatal("resolved profile was not pinned to the spec")
	}
	profile.Name = "llama"
	if _, err := ReadSpecWithProfile(file, profile); err == nil {
		t.Fatal("mismatched resolved profile accepted")
	}
}

func TestReadQwen3MoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen3moe",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 24,
		".expert_feed_forward_length", 12,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_weights_scale", 1.5,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen3moe" || spec.ExpertCount != 8 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 12 ||
		spec.ExpertWeightsScale != 1.5 {
		t.Fatalf("unexpected Qwen3-MoE spec: %+v", spec)
	}
}

func TestReadLlama4Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama4",
		".block_count", 4,
		".context_length", 131072,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(500000),
		".rope.dimension_count", 4,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".attention.sliding_window_pattern", 4,
		".expert_count", 16,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".interleave_moe_layer_step", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	defaults := spec.Profile().MetadataDefaults
	if spec.Architecture != "llama4" || spec.SlidingWindow != defaults.SlidingWindow || spec.SlidingPattern != defaults.SlidingPattern ||
		spec.AttentionTempFloor != defaults.SlidingWindow || spec.AttentionTempScale != defaults.AttentionTemperatureScale ||
		spec.AttentionTempOffset != defaults.AttentionTemperatureOffset ||
		spec.ExpertCount != 16 || spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
		spec.SharedExpertFF != 6 || !spec.IsSlidingLayer(2) || spec.IsSlidingLayer(3) ||
		!spec.UsesRoPE(2) || spec.UsesRoPE(3) || !spec.IsInterleavedMoELayer(1) {
		t.Fatalf("unexpected Llama 4 spec: %+v", spec)
	}
}

func TestReadGPTOSSSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gpt-oss",
		".block_count", 24,
		".context_length", 131072,
		".embedding_length", 2880,
		".feed_forward_length", 2880,
		".attention.head_count", 64,
		".attention.head_count_kv", 8,
		".attention.key_length", 64,
		".attention.value_length", 64,
		".rope.freq_base", float32(150000),
		".rope.freq_base_swa", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".attention.sliding_window", 128,
		".expert_count", 32,
		".expert_used_count", 4,
		".expert_feed_forward_length", 2880,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.KeyLength != 64 || spec.RopeDimensionCount != 64 || spec.SlidingWindow != 128 ||
		spec.SlidingPattern != 2 || !spec.IsSlidingLayer(0) || spec.IsSlidingLayer(1) ||
		spec.RopeFrequencySWA != 10000 || spec.ExpertGatingFunc != expertGatingSelectedSoftmax || spec.ExpertWeightsNorm {
		t.Fatalf("unexpected GPT-OSS spec: %+v", spec)
	}
}

func TestReadGroveMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("grovemoe",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 24,
		".expert_feed_forward_length", 12,
		".expert_chunk_feed_forward_length", 4,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_group_scale", 0.5,
		".experts_per_group", 4,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "grovemoe" || spec.ExpertCount != 8 ||
		spec.ExpertChunkFeedForward != 4 || spec.ExpertsPerGroup != 4 ||
		spec.ExpertGroupScale != 0.5 {
		t.Fatalf("unexpected GroveMoE spec: %+v", spec)
	}
}

func TestReadGLM4MoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("glm4moe",
		".block_count", 3,
		".nextn_predict_layers", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_feed_forward_length", 6,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_shared_count", 2,
		".leading_dense_block_count", 1,
		".expert_weights_scale", 1.5,
		".expert_weights_norm", true,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.dimension_count", 4,
		".rope.dimension_sections", []int32{1, 1, 0, 0},
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "glm4moe" || spec.BlockCount != 2 || spec.NextNPredictLayers != 1 ||
		spec.LeadingDenseBlocks != 1 || spec.SharedExpertFF != 12 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || !spec.ExpertWeightsNorm || spec.RopeSections[1] != 1 {
		t.Fatalf("unexpected GLM4-MoE spec: %+v", spec)
	}
}

func TestReadMiMo2SpecTrimsMTPArrays(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("mimo2",
		".block_count", 4,
		".nextn_predict_layers", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_feed_forward_length", 6,
		".expert_count", 4,
		".expert_used_count", 2,
		".attention.head_count", 2,
		".attention.head_count_kv", []int32{1, 2, 1, 1},
		".attention.key_length", 4,
		".attention.value_length", 3,
		".rope.dimension_count", 4,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".attention.sliding_window", 128,
		".attention.sliding_window_pattern", []int32{1, 0, 1, 1},
		".attention.value_scale", 0.5,
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "mimo2" || spec.BlockCount != 3 || spec.NextNPredictLayers != 1 ||
		len(spec.LayerKVHeadCounts) != 3 || spec.LayerKVHeadCount(1) != 2 ||
		len(spec.SlidingLayers) != 3 || !spec.IsSlidingLayer(0) || spec.IsSlidingLayer(1) ||
		!spec.IsSlidingLayer(2) || spec.AttentionValueScale != 0.5 ||
		spec.RopeDimensionCount != 4 || spec.RopeFrequencySWA != 20000 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || !spec.ExpertWeightsNorm {
		t.Fatalf("unexpected MiMo2 spec: %+v", spec)
	}
}

func TestReadStep35SpecPreservesMTPArrays(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("step35",
		".block_count", 3,
		".nextn_predict_layers", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 8,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_weights_scale", 1.25,
		".expert_weights_norm", true,
		".leading_dense_block_count", 1,
		".moe_every_n_layers", 1,
		".attention.head_count", []int32{2, 4, 2},
		".attention.head_count_kv", []int32{1, 2, 1},
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".attention.sliding_window", 128,
		".attention.sliding_window_pattern", []bool{false, true, false},
		".swiglu_clamp_exp", []float32{2, 3, 0},
		".swiglu_clamp_shexp", []float32{4, 5, 0},
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.BlockCount != 2 || spec.NextNPredictLayers != 1 ||
		len(spec.LayerHeadCounts) != 3 || len(spec.LayerKVHeadCounts) != 3 ||
		spec.LayerHeadCount(1) != 4 || spec.LayerKVHeadCount(1) != 2 ||
		spec.LayerHeadCount(2) != 2 || spec.LayerKVHeadCount(2) != 1 ||
		spec.LayerRopeDimensionCount(0) != 2 || spec.LayerRopeDimensionCount(1) != 4 ||
		spec.IsSlidingLayer(0) || !spec.IsSlidingLayer(1) || spec.IsSlidingLayer(2) ||
		spec.LayerExpertSwiGLUClamp(1) != 3 || spec.LayerSharedSwiGLUClampLimit(1) != 5 ||
		spec.LayerExpertSwiGLUClamp(2) != 0 || spec.LayerSharedSwiGLUClampLimit(2) != 0 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || !spec.ExpertWeightsNorm || spec.SharedExpertFF != 8 {
		t.Fatalf("unexpected Step3.5 spec: %+v", spec)
	}
}

func TestReadGemma4Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gemma4",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", []int32{6, 6, 12, 12},
		".attention.head_count", 2,
		".attention.head_count_kv", []int32{1, 1, 1, 1},
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.key_length_swa", 2,
		".attention.value_length_swa", 2,
		".rope.dimension_count", 4,
		".rope.dimension_count_swa", 2,
		".rope.freq_base", float32(1_000_000),
		".rope.freq_base_swa", float32(10_000),
		".attention.sliding_window", 512,
		".attention.sliding_window_pattern", []bool{true, false, true, false},
		".attention.shared_kv_layers", 2,
		".embedding_length_per_layer_input", 3,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 3,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gemma4" || spec.LayerFeedForwardLength(3) != 12 ||
		spec.LayerKeyLength(0) != 2 || spec.LayerKeyLength(1) != 4 ||
		spec.LayerRopeDimensionCount(0) != 2 || spec.LayerRopeDimensionCount(1) != 4 ||
		spec.LayerHasKV(2) || spec.LayerSharedKVSource(2) != 0 || spec.LayerSharedKVSource(3) != 1 ||
		spec.EmbeddingPerLayer != 3 || spec.ExpertCount != 4 || spec.AttentionScale != 1 {
		t.Fatalf("unexpected Gemma 4 spec: %+v", spec)
	}
}

func TestReadGemma3nSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gemma3n",
		".block_count", 30,
		".context_length", 32768,
		".embedding_length", 2048,
		".feed_forward_length", 8192,
		".attention.head_count", 8,
		".attention.head_count_kv", 4,
		".attention.key_length", 256,
		".attention.value_length", 256,
		".rope.freq_base", float32(1_000_000),
		".rope.freq_base_swa", float32(10_000),
		".attention.sliding_window", 1024,
		".attention.sliding_window_pattern", 5,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".final_logit_softcapping", float32(30),
		".vocab_size", 262144,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gemma3n" || spec.AltUpCount != 4 || spec.LaurelRank != 64 ||
		spec.EmbeddingPerLayer != 256 || spec.KVFromStart != 20 || spec.SharedKVLayers != 10 ||
		!spec.IsSlidingLayer(18) || spec.IsSlidingLayer(19) || spec.LayerHasKV(20) ||
		spec.LayerSharedKVSource(20) != 18 || spec.LayerSharedKVSource(24) != 19 ||
		spec.InputEmbeddingScale() != float32(math.Sqrt(2048)) {
		t.Fatalf("unexpected Gemma 3n spec: %+v", spec)
	}
}

func TestReadGemma4AssistantSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gemma4-assistant",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".embedding_length_out", 12,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.key_length_swa", 2,
		".attention.value_length_swa", 2,
		".rope.freq_base", float32(1_000_000),
		".rope.freq_base_swa", float32(10_000),
		".attention.sliding_window", 512,
		".attention.sliding_window_pattern", []bool{true, false},
		".attention.layer_norm_rms_epsilon", 1e-6,
		".nextn_predict_layers", 2,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gemma4-assistant" || spec.TargetHiddenSize != 12 ||
		spec.LayerKeyLength(0) != 2 || spec.LayerKeyLength(1) != 4 ||
		spec.LayerRopeDimensionCount(0) != 2 || spec.LayerRopeDimensionCount(1) != 4 ||
		!spec.IsSlidingLayer(0) || spec.IsSlidingLayer(1) || spec.AttentionScale != 1 {
		t.Fatalf("unexpected Gemma 4 assistant spec: %+v", spec)
	}
}

func TestReadArcticSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("arctic",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 128,
		".expert_used_count", 3,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "arctic" || spec.ExpertCount != 128 ||
		spec.ExpertUsedCount != 3 || spec.ExpertFeedForward != 12 ||
		spec.ExpertWeightsScale != 1 || !usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected Arctic spec: %+v", spec)
	}
}

func TestReadBailingMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("bailingmoe",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".expert_feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_shared_count", 2,
		".expert_weights_scale", 1.25,
		".expert_weights_norm", true,
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "bailingmoe" || spec.ExpertCount != 8 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
		spec.SharedExpertCount != 2 || spec.SharedExpertFF != 12 ||
		spec.ExpertWeightsScale != 1.25 || !spec.ExpertWeightsNorm ||
		spec.LeadingDenseBlocks != 1 || !usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected BailingMoE spec: %+v", spec)
	}
}

func TestReadDeepSeekSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("deepseek",
		".block_count", 3,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".expert_feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_shared_count", 2,
		".expert_weights_scale", 1.3,
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "deepseek" || spec.ExpertCount != 8 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
		spec.SharedExpertCount != 2 || spec.SharedExpertFF != 12 ||
		spec.ExpertWeightsScale != 1.3 || spec.ExpertWeightsNorm ||
		spec.LeadingDenseBlocks != 1 || !usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected DeepSeek spec: %+v", spec)
	}
}

func TestReadDBRXSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("dbrx",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_weights_scale", 1.25,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.clamp_kqv", float32(8),
		".rope.freq_base", float32(10000),
		".attention.layer_norm_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "dbrx" || spec.ExpertCount != 8 || spec.ExpertUsedCount != 2 ||
		spec.ExpertFeedForward != 6 || spec.ExpertWeightsScale != 1.25 || !spec.ExpertWeightsNorm ||
		spec.AttentionClamp != 8 || !spec.UsesLayerNorm() || spec.RequiresLayerNormBias() ||
		usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected DBRX spec: %+v", spec)
	}
}

func TestReadBailingMoE2SpecTrimsNextNLayers(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("bailingmoe2",
		".block_count", 3,
		".nextn_predict_layers", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 5,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_shared_count", 2,
		".expert_weights_scale", 1.25,
		".expert_weights_norm", true,
		metadata("bailingmoe2.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "bailingmoe2" || spec.BlockCount != 2 || spec.NextNPredictLayers != 1 ||
		spec.LeadingDenseBlocks != 1 || spec.ExpertCount != 8 || spec.ExpertUsedCount != 2 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertCount != 2 || spec.SharedExpertFF != 10 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || !spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1.25 ||
		spec.RopeDimensionCount != 4 || usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected BailingMoE2 spec: %+v", spec)
	}
}

func TestReadQwen2MoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen2moe",
		".block_count", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 10,
		".expert_count", 4,
		".expert_used_count", 2,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 10 || spec.ExpertWeightsScale != 1 {
		t.Fatalf("unexpected Qwen2-MoE spec: %+v", spec)
	}
}

func TestReadOLMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("olmoe",
		".block_count", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 8,
		".expert_used_count", 2,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "olmoe" || spec.ExpertFeedForward != 12 ||
		spec.ExpertCount != 8 || spec.ExpertUsedCount != 2 {
		t.Fatalf("unexpected OLMoE spec: %+v", spec)
	}
}

func TestReadPhiMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("phimoe",
		".block_count", 2,
		".context_length", 131072,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 4,
		".expert_used_count", 2,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
		".rope.scaling.type", "longrope",
		".rope.scaling.original_context_length", 4096,
		".rope.scaling.attn_factor", 1.19,
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "phimoe" || spec.ExpertFeedForward != 12 ||
		spec.ExpertCount != 4 || spec.ExpertUsedCount != 2 ||
		spec.RopeDimensionCount != 4 || spec.OriginalContextLength != 4096 ||
		!spec.RequiresLayerNormBias() {
		t.Fatalf("unexpected PhiMoE spec: %+v", spec)
	}
}

func TestReadEXAOneMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("exaone-moe",
		".block_count", 5,
		".nextn_predict_layers", 1,
		".context_length", 32768,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 12,
		".expert_shared_count", 2,
		".expert_count", 4,
		".expert_used_count", 2,
		metadata("exaone-moe.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		".expert_weights_scale", 1.5,
		".expert_weights_norm", true,
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(500000),
		".attention.sliding_window", 128,
		".attention.sliding_window_pattern", []bool{true, true, false, true},
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.BlockCount != 4 || spec.NextNPredictLayers != 1 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 12 ||
		spec.ExpertGatingFunc != expertGatingSigmoid || !spec.ExpertWeightsNorm ||
		!spec.IsSlidingLayer(0) || spec.IsSlidingLayer(2) || spec.UsesRoPE(2) {
		t.Fatalf("unexpected EXAONE-MoE spec: %+v", spec)
	}
}

func TestReadDreamSpecIsNonCausal(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("dream",
		".block_count", 28,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "dream" || !spec.NonCausalAttention {
		t.Fatalf("unexpected Dream spec: %+v", spec)
	}
}

func TestReadEuroBERTSpecIsNonCausalNeoX(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("eurobert",
		".block_count", 12,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "eurobert" || !spec.NonCausalAttention ||
		spec.KeyLength != 4 || spec.ValueLength != 4 || usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected EuroBERT spec: %+v", spec)
	}
}

func TestReadBERTSpecUsesLearnedPositions(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("bert",
		".block_count", 12,
		".context_length", 512,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_epsilon", 1e-5,
		"tokenizer.ggml.token_type_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "bert" || !spec.NonCausalAttention || !spec.RopeDisabled ||
		spec.HeadCountKV != 2 || spec.KeyLength != 4 || spec.ValueLength != 4 ||
		spec.TokenTypeCount != 2 || !spec.UsesLayerNorm() || !usesPostOnlyNorm(spec.Architecture) {
		t.Fatalf("unexpected BERT spec: %+v", spec)
	}
}

func TestReadNeoBERTSpecIsNonCausalNormalRoPE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("neo-bert",
		".block_count", 28,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "neo-bert" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		spec.HeadCountKV != 2 || spec.KeyLength != 4 || spec.RopeDimensionCount != 4 ||
		spec.RopeFrequencyBase != 10000 || !usesNormalRoPE(spec.Architecture) ||
		!usesFusedGateUp(spec.Architecture) {
		t.Fatalf("unexpected NeoBERT spec: %+v", spec)
	}
}

func TestReadNomicBERTSpecIsNonCausalNeoXRoPE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("nomic-bert",
		".block_count", 12,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_epsilon", 1e-5,
		"tokenizer.ggml.token_type_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "nomic-bert" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		spec.HeadCountKV != 2 || spec.KeyLength != 4 || spec.ValueLength != 4 ||
		spec.RopeDimensionCount != 4 || spec.RopeFrequencyBase != 10000 ||
		spec.TokenTypeCount != 2 || !spec.UsesLayerNorm() ||
		usesNormalRoPE(spec.Architecture) || !usesPostOnlyNorm(spec.Architecture) {
		t.Fatalf("unexpected NomicBERT spec: %+v", spec)
	}
}

func TestReadNomicBERTSpecRejectsMoECadence(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("nomic-bert",
		".block_count", 12,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_epsilon", 1e-5,
		".moe_every_n_layers", 2,
		"tokenizer.ggml.token_type_count", 2,
	)}
	if _, err := ReadSpec(file); err == nil {
		t.Fatal("expected NomicBERT MoE cadence rejection")
	}
}

func TestReadJinaBERTV2SpecUsesBidirectionalALiBi(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("jina-bert-v2",
		".block_count", 12,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_epsilon", 1e-5,
		"tokenizer.ggml.token_type_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "jina-bert-v2" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		!spec.RopeDisabled || spec.MaxALiBiBias != 8 || spec.HeadCountKV != 2 ||
		spec.KeyLength != 4 || spec.ValueLength != 4 || spec.TokenTypeCount != 2 ||
		!spec.UsesLayerNorm() || !usesPostOnlyNorm(spec.Architecture) {
		t.Fatalf("unexpected JinaBERT v2 spec: %+v", spec)
	}
}

func TestReadJinaBERTV3SpecUsesBidirectionalNeoXRoPE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("jina-bert-v3",
		".block_count", 24,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_epsilon", 1e-5,
		"tokenizer.ggml.token_type_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "jina-bert-v3" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		spec.HeadCountKV != 2 || spec.KeyLength != 4 || spec.ValueLength != 4 ||
		spec.RopeDimensionCount != 4 || spec.RopeFrequencyBase != 10000 ||
		spec.TokenTypeCount != 2 || !spec.UsesLayerNorm() || usesNormalRoPE(spec.Architecture) ||
		!usesPostOnlyNorm(spec.Architecture) || !usesGELU(spec.Architecture) {
		t.Fatalf("unexpected JinaBERT v3 spec: %+v", spec)
	}
	moeFile := &gguf.File{Metadata: append([]gguf.Metadata(nil), file.Metadata...)}
	moeFile.Metadata = append(moeFile.Metadata,
		metadata("jina-bert-v3.expert_count", gguf.ValueTypeUint32, uint32(4)),
		metadata("jina-bert-v3.expert_used_count", gguf.ValueTypeUint32, uint32(2)),
		metadata("jina-bert-v3.moe_every_n_layers", gguf.ValueTypeUint32, uint32(2)),
	)
	moeSpec := testcheck.Must(ReadSpec(moeFile))(t)
	if moeSpec.ExpertCount != 4 || moeSpec.ExpertUsedCount != 2 ||
		moeSpec.ExpertFeedForward != 16 || moeSpec.MoELayerStep != 2 ||
		moeSpec.IsInterleavedMoELayer(0) || !moeSpec.IsInterleavedMoELayer(1) {
		t.Fatalf("unexpected JinaBERT v3 MoE spec: %+v", moeSpec)
	}
}

func TestReadNomicBERTMoESpecUsesInterleavedExperts(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("nomic-bert-moe",
		".block_count", 12,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".vocab_size", 32,
		".attention.head_count", 2,
		".attention.layer_norm_epsilon", 1e-5,
		".expert_count", 4,
		".expert_used_count", 2,
		".moe_every_n_layers", 2,
		"tokenizer.ggml.token_type_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if !spec.NonCausalAttention || !spec.IsEncoderOnly() || spec.ExpertCount != 4 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 16 || spec.MoELayerStep != 2 ||
		spec.IsInterleavedMoELayer(0) || !spec.IsInterleavedMoELayer(1) ||
		spec.IsInterleavedMoELayer(2) || !spec.IsInterleavedMoELayer(3) ||
		spec.RopeDimensionCount != 4 || spec.RopeFrequencyBase != 10000 {
		t.Fatalf("unexpected NomicBERT-MoE spec: %+v", spec)
	}
}

func TestReadRND1SpecIsNonCausalMoE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("rnd1",
		".block_count", 48,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 24,
		".expert_feed_forward_length", 12,
		".expert_count", 8,
		".expert_used_count", 2,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "rnd1" || !spec.NonCausalAttention ||
		spec.ExpertCount != 8 || spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 12 {
		t.Fatalf("unexpected RND1 spec: %+v", spec)
	}
}

func TestReadLLaDASpecsAreNonCausal(t *testing.T) {
	for _, architecture := range []string{"llada", "llada-moe"} {
		t.Run(architecture, func(t *testing.T) {
			metadataItems := archMetadata(architecture,
				".block_count", 2,
				".context_length", 4096,
				".embedding_length", 8,
				".feed_forward_length", 12,
				".attention.head_count", 2,
				".attention.head_count_kv", 1,
				".attention.key_length", 4,
				".attention.value_length", 4,
				".rope.freq_base", float32(10000),
				".attention.layer_norm_rms_epsilon", 1e-6,
			)
			if architecture == "llada-moe" {
				metadataItems = append(metadataItems,
					metadata("llada-moe.expert_count", gguf.ValueTypeUint32, uint32(4)),
					metadata("llada-moe.expert_used_count", gguf.ValueTypeUint32, uint32(2)),
					metadata("llada-moe.expert_feed_forward_length", gguf.ValueTypeUint32, uint32(6)),
				)
			}
			spec := testcheck.Must(ReadSpec(&gguf.File{Metadata: metadataItems}))(t)
			if !spec.NonCausalAttention || (architecture == "llada") != usesNormalRoPE(architecture) {
				t.Fatalf("unexpected %s spec: %+v", architecture, spec)
			}
			if architecture == "llada-moe" && (spec.ExpertCount != 4 || spec.ExpertFeedForward != 6) {
				t.Fatalf("unexpected LLaDA-MoE experts: %+v", spec)
			}
		})
	}
}

func TestReadLagunaSpecPreservesPerLayerHeadsAndHybridRoPE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("laguna",
		".block_count", 2,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", []uint32{2, 4},
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".leading_dense_block_count", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 12,
		".expert_shared_feed_forward_length", 10,
		".expert_weights_scale", 1.25,
		".expert_weights_norm", true,
		".rope.freq_base", float32(500000),
		".rope.dimension_count", 4,
		".rope.scaling.type", "yarn",
		".rope.scaling.factor", float32(4),
		".rope.scaling.original_context_length", 2048,
		".attention.sliding_window", 1024,
		".attention.sliding_window_pattern", 2,
		".rope.freq_base_swa", float32(10000),
		".rope.dimension_count_swa", 4,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.LayerHeadCount(0) != 2 || spec.LayerHeadCount(1) != 4 ||
		spec.LayerKVHeadCount(1) != 1 || spec.IsSlidingLayer(0) || !spec.IsSlidingLayer(1) ||
		spec.RopeScalingType != "yarn" || spec.SharedExpertFF != 10 ||
		!spec.ExpertWeightsNorm || spec.ExpertGatingFunc != expertGatingSigmoid ||
		spec.YaRNAttentionFactor != 1/(1+0.1*float32(math.Log(4))) {
		t.Fatalf("unexpected Laguna spec: %+v", spec)
	}
}

func TestReadOpenELMSpecPreservesPerLayerWidths(t *testing.T) {
	array := func(key string, values []uint32) gguf.Metadata {
		return gguf.ArrayMetadata(key, gguf.ValueTypeUint32, values)
	}
	file := &gguf.File{Metadata: archMetadata("openelm",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		array("openelm.feed_forward_length", []uint32{12, 16}),
		array("openelm.attention.head_count", []uint32{2, 4}),
		array("openelm.attention.head_count_kv", []uint32{1, 2}),
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "openelm" || spec.LayerHeadCount(1) != 4 ||
		spec.LayerKVHeadCount(1) != 2 || spec.LayerFeedForwardLength(0) != 12 ||
		spec.LayerFeedForwardLength(1) != 16 {
		t.Fatalf("unexpected OpenELM spec: %+v", spec)
	}
}

func TestReadDeciSpecPreservesSparseLayerSchedule(t *testing.T) {
	array := func(key string, values []uint32) gguf.Metadata {
		return gguf.ArrayMetadata(key, gguf.ValueTypeUint32, values)
	}
	file := &gguf.File{Metadata: archMetadata("deci",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		array("deci.feed_forward_length", []uint32{12, 12, 12, 0}),
		array("deci.attention.head_count", []uint32{2, 2, 0, 0}),
		array("deci.attention.head_count_kv", []uint32{1, 0, 0, 0}),
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(500000),
		".rope.dimension_count", 4,
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "deci" || spec.HeadCount != 2 || spec.HeadCountKV != 1 ||
		spec.FeedForwardLength != 12 || spec.LayerHeadCount(2) != 0 ||
		spec.LayerKVHeadCount(1) != 0 || spec.LayerFeedForwardLength(3) != 0 ||
		spec.RopeDimensionCount != 4 || !usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected Deci spec: %+v", spec)
	}
}

func TestReadGrokSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("grok",
		".block_count", 2,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
		".rope.scaling.type", "yarn",
		".rope.scaling.factor", float32(4),
		".rope.scaling.original_context_length", 2048,
		".rope.scaling.yarn_ext_factor", float32(1),
		".rope.scaling.yarn_attn_factor", 1.25,
		".rope.scaling.yarn_beta_fast", float32(8),
		".rope.scaling.yarn_beta_slow", float32(1),
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_weights_scale", 1.5,
		".embedding_scale", float32(2),
		".logit_scale", 0.5,
		".attention.output_scale", 0.25,
		".attn_logit_softcapping", float32(30),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "grok" || spec.ExpertFeedForward != 6 ||
		!spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1.5 ||
		spec.InputEmbeddingScale() != 2 || spec.OutputLogitMultiplier() != 0.5 ||
		spec.AttentionScale != 0.25 || spec.AttentionSoftcap != 30 ||
		spec.RopeScalingType != "yarn" || spec.YaRNAttentionFactor != 1.25 ||
		spec.YaRNBetaFast != 8 {
		t.Fatalf("unexpected Grok spec: %+v", spec)
	}
}

func TestReadGrokSpecUsesLegacyDefaults(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("grok",
		".block_count", 2,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".rope.freq_base", float32(10000),
		".expert_count", 4,
		".expert_used_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 12 || !spec.ExpertWeightsNorm ||
		spec.RopeDimensionCount != 4 || spec.AttentionSoftcap != 30 ||
		spec.AttentionScale != float32(0.08838834764831845) ||
		spec.InputEmbeddingScale() != float32(78.38367176906169) ||
		spec.OutputLogitMultiplier() != float32(0.5773502691896257) {
		t.Fatalf("unexpected Grok legacy defaults: %+v", spec)
	}
}

func TestReadMellumSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("mellum",
		".block_count", 4,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "yarn",
		".rope.scaling.factor", float32(4),
		".rope.scaling.original_context_length", 2048,
		".attention.sliding_window", 128,
		".attention.sliding_window_pattern", 4,
		".rope.freq_base_swa", float32(20000),
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 6 || !spec.ExpertWeightsNorm ||
		spec.RopeDimensionCount != 4 || spec.RopeScalingType != "yarn" ||
		spec.RopeFrequencySWA != 20000 || !spec.IsSlidingLayer(0) || spec.IsSlidingLayer(3) {
		t.Fatalf("unexpected Mellum spec: %+v", spec)
	}
}
