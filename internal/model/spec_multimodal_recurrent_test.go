package model

import (
	"errors"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"

	"math"

	"strings"

	"overgo/internal/gguftest"
	"testing"
)

func TestReadWavTokenizerDecoderSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("wavtokenizer-dec",
		".block_count", 6,
		".context_length", 128,
		".embedding_length", 16,
		".features_length", 8,
		".feed_forward_length", 24,
		".posnet.embedding_length", 12,
		".posnet.block_count", 6,
		".convnext.embedding_length", 12,
		".convnext.block_count", 4,
		".attention.layer_norm_epsilon", 1e-5,
		".attention.group_norm_epsilon", 1e-5,
		".attention.group_norm_groups", 3,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "wavtokenizer-dec" || spec.EmbeddingLength != 8 ||
		spec.OutputEmbeddingLength != 16 || spec.PosNetEmbeddingLength != 12 ||
		spec.PosNetBlockCount != 6 || spec.ConvNextBlockCount != 4 ||
		spec.GroupNormGroups != 3 || !spec.NonCausalAttention || !spec.RopeDisabled ||
		spec.HeadCount != 1 || spec.HeadCountKV != 1 || spec.KeyLength != 12 || spec.ValueLength != 12 {
		t.Fatalf("unexpected AudioDecoder decoder spec: %+v", spec)
	}
}

func TestReadDFlashSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("dflash",
		".block_count", 2,
		".context_length", 128,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".block_size", 8,
		".target_layers", []int32{2, 7},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "dflash" || !spec.NonCausalAttention || spec.DFlashBlockSize != 8 ||
		len(spec.TargetLayers) != 2 || spec.TargetLayers[1] != 7 || spec.RopeDimensionCount != 4 {
		t.Fatalf("unexpected DFlash spec: %+v", spec)
	}
}

func TestReadEagle3Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("eagle3",
		".block_count", 1,
		".context_length", 128,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".target_hidden_size", 12,
		".norm_before_residual", true,
		".target_layers", []int32{2, 7, 11},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "eagle3" || spec.TargetHiddenSize != 12 ||
		len(spec.TargetLayers) != 3 || !spec.NormBeforeResidual || spec.RopeDimensionCount != 4 {
		t.Fatalf("unexpected Eagle3 spec: %+v", spec)
	}
}

func TestReadErnie45MoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("ernie4_5-moe",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 5,
		".expert_weights_scale", 1.25,
		".interleave_moe_layer_step", 2,
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.MoELayerStep != 2 || spec.LeadingDenseBlocks != 1 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 5 ||
		spec.ExpertWeightsScale != 1.25 || !spec.ExpertWeightsNorm ||
		spec.IsInterleavedMoELayer(0) || !spec.IsInterleavedMoELayer(1) ||
		spec.IsInterleavedMoELayer(2) || !spec.IsInterleavedMoELayer(3) ||
		!usesNormalRoPE(spec.Architecture) || !spec.UsesRoPE(0) {
		t.Fatalf("unexpected ERNIE 4.5 MoE spec: %+v", spec)
	}
}

func TestReadPaddleOCRSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("paddleocr",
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
		".rope.dimension_sections", []int32{1, 1, 0, 0},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.RopeDimensionCount != 4 || spec.RopeSections != [4]int32{1, 1, 0, 0} ||
		usesNormalRoPE(spec.Architecture) || !spec.UsesRoPE(1) {
		t.Fatalf("unexpected PaddleOCR spec: %+v", spec)
	}
}

func TestReadQwen2VLSpecUsesMRoPESections(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen2vl",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "linear",
		".rope.scaling.factor", float32(4),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".vocab_size", 32,
		".rope.dimension_sections", []int32{1, 1, 0, 0},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen2vl" || spec.RopeDimensionCount != 4 ||
		spec.RopeSections != [4]int32{1, 1, 0, 0} || spec.RopeScalingFactor != 4 ||
		usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected Qwen2-VL spec: %+v", spec)
	}
}

func TestReadQwen3VLSpecUsesMRoPEAndDeepstackMetadata(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen3vl",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "linear",
		".rope.scaling.factor", float32(4),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".n_deepstack_layers", 3,
		".pooling_type", 4,
		".vocab_size", 32,
		".classifier.output_labels", []string{"no", "yes"},
		".rope.dimension_sections", []int32{1, 1, 0, 0},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen3vl" || spec.RopeDimensionCount != 4 ||
		spec.RopeSections != [4]int32{1, 1, 0, 0} || spec.RopeScalingFactor != 4 ||
		spec.DeepstackLayerCount != 3 || spec.PoolingType != 4 ||
		len(spec.ClassifierLabels) != 2 || spec.ClassifierLabels[1] != "yes" ||
		usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected Qwen3-VL spec: %+v", spec)
	}
}

func TestReadQwen3VLMoESpecUsesMRoPEExpertsAndDeepstackMetadata(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen3vlmoe",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 24,
		".expert_feed_forward_length", 12,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_weights_scale", 1.25,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "linear",
		".rope.scaling.factor", float32(4),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".n_deepstack_layers", 3,
		".vocab_size", 32,
		".rope.dimension_sections", []int32{1, 1, 0, 0},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen3vlmoe" || spec.RopeDimensionCount != 4 ||
		spec.RopeSections != [4]int32{1, 1, 0, 0} || spec.RopeScalingFactor != 4 ||
		spec.DeepstackLayerCount != 3 || spec.ExpertCount != 4 || spec.ExpertUsedCount != 2 ||
		spec.ExpertFeedForward != 12 || spec.ExpertWeightsScale != 1.25 || usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected Qwen3-VL-MoE spec: %+v", spec)
	}
}

func TestReadSpecRejectsUnsupportedArchitecture(t *testing.T) {
	for _, architecture := range []string{
		"unsupported-test",
	} {
		t.Run(architecture, func(t *testing.T) {
			file := &gguf.File{Metadata: archMetadata(architecture)}
			_, err := ReadSpec(file)
			unsupported, ok := errors.AsType[*UnsupportedArchitectureError](err)
			if !ok || unsupported.Architecture != architecture {
				t.Fatalf("error = %v, want UnsupportedArchitectureError for %q", err, architecture)
			}
		})
	}
}

func TestReadMambaSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("mamba",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 4,
		".feed_forward_length", 0,
		".attention.head_count", 0,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 8,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 2,
		".ssm.dt_b_c_rms", true,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "mamba" || !spec.RopeDisabled || spec.HeadCount != 0 || spec.HeadCountKV != 0 ||
		spec.FeedForwardLength != 0 || spec.SSMConvKernel != 3 || spec.SSMInnerSize != 8 ||
		spec.SSMStateSize != 2 || spec.SSMTimeStepRank != 2 || spec.SSMGroupCount != 1 || !spec.SSMDtBCNorm {
		t.Fatalf("unexpected Mamba spec: %+v", spec)
	}
}

func TestReadMamba2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("mamba2",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 4,
		".feed_forward_length", 0,
		".attention.head_count", 0,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 8,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 4,
		".ssm.group_count", 2,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "mamba2" || !spec.RopeDisabled || spec.HeadCount != 0 || spec.HeadCountKV != 0 ||
		spec.FeedForwardLength != 0 || spec.SSMConvKernel != 3 || spec.SSMInnerSize != 8 ||
		spec.SSMStateSize != 2 || spec.SSMTimeStepRank != 4 || spec.SSMGroupCount != 2 {
		t.Fatalf("unexpected Mamba2 spec: %+v", spec)
	}
}

func TestReadFalconH1Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("falcon-h1",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".rope.freq_base", float32(10000),
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 8,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 4,
		".ssm.group_count", 2,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "falcon-h1" || spec.RopeDisabled || spec.HeadCount != 2 ||
		spec.HeadCountKV != 1 || spec.KeyLength != 4 || spec.ValueLength != 4 ||
		spec.RopeDimensionCount != 4 || spec.SSMConvKernel != 3 || spec.SSMInnerSize != 8 ||
		spec.SSMStateSize != 2 || spec.SSMTimeStepRank != 4 || spec.SSMGroupCount != 2 {
		t.Fatalf("unexpected Falcon-H1 spec: %+v", spec)
	}
}

func TestReadJambaSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("jamba",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 4,
		".feed_forward_length", 6,
		".attention.head_count", 2,
		".attention.head_count_kv", []uint32{0, 1},
		".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 8,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 2,
		".expert_count", 4,
		".expert_used_count", 2,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "jamba" || !spec.RopeDisabled || !spec.IsRecurrentLayer(0) ||
		spec.IsRecurrentLayer(1) || spec.LayerKVHeadCount(1) != 1 || spec.SSMInnerSize != 8 ||
		spec.SSMGroupCount != 1 || spec.ExpertFeedForward != 6 || spec.ExpertWeightsNorm {
		t.Fatalf("unexpected Jamba spec: %+v", spec)
	}
}

func TestReadGraniteHybridSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("granitehybrid",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 4,
		".feed_forward_length", 6,
		".attention.head_count", 2,
		".attention.head_count_kv", []uint32{0, 1},
		".rope.freq_base", float32(10000),
		".rope.scaling.finetuned", false,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".attention.scale", 0.25,
		".embedding_scale", float32(2),
		".residual_scale", 0.5,
		".logit_scale", float32(8),
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 8,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 4,
		".ssm.group_count", 2,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_shared_feed_forward_length", 5,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "granitehybrid" || !spec.RopeDisabled || !spec.IsRecurrentLayer(0) ||
		spec.IsRecurrentLayer(1) || spec.LayerKVHeadCount(1) != 1 || spec.SSMInnerSize != 8 ||
		spec.SSMTimeStepRank != 4 || spec.SSMGroupCount != 2 || spec.ExpertFeedForward != 6 ||
		!spec.ExpertWeightsNorm || spec.SharedExpertFF != 5 || spec.AttentionScale != 0.25 ||
		spec.EmbeddingScale != 2 || spec.ResidualScale != 0.5 || spec.OutputLogitMultiplier() != 0.125 {
		t.Fatalf("unexpected Granite Hybrid spec: %+v", spec)
	}
}

func TestReadPLaMo2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("plamo2",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 4,
		".feed_forward_length", 6,
		".attention.head_count", 2,
		".attention.head_count_kv", []uint32{0, 1},
		".attention.key_length", 2,
		".attention.value_length", 2,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 8,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 4,
		".ssm.group_count", 0,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "plamo2" || !spec.IsRecurrentLayer(0) || spec.IsRecurrentLayer(1) ||
		spec.LayerKVHeadCount(1) != 1 || spec.SSMInnerSize != 8 || spec.SSMStateSize != 2 ||
		spec.SSMTimeStepRank != 4 || spec.SSMGroupCount != 0 ||
		math.Abs(float64(spec.AttentionScale)-1/math.Sqrt(2)) > 1e-6 || !usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected PLaMo2 spec: %+v", spec)
	}
}

func TestReadNemotronHMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("nemotron_h_moe",
		".block_count", 3,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", []uint32{0, 0, 6},
		".attention.head_count", []uint32{2, 0, 2},
		".attention.head_count_kv", []uint32{1, 0, 1},
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 16,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 4,
		".ssm.group_count", 2,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 5,
		".expert_shared_count", 1,
		".expert_weights_norm", true,
		".expert_weights_scale", 1.25,
		".moe_latent_size", 4,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "nemotron_h_moe" || !spec.RopeDisabled || spec.IsRecurrentLayer(0) ||
		!spec.IsRecurrentLayer(1) || spec.IsRecurrentLayer(2) || spec.LayerFeedForwardLength(2) != 6 ||
		spec.LayerHeadCount(1) != 0 || spec.LayerKVHeadCount(0) != 1 || spec.SSMInnerSize != 16 ||
		spec.SSMGroupCount != 2 || spec.ExpertCount != 4 || spec.ExpertUsedCount != 2 ||
		spec.ExpertFeedForward != 6 || spec.SharedExpertFF != 5 || spec.MoELatentSize != 4 ||
		!spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1.25 || spec.ExpertGatingFunc != expertGatingSigmoid {
		t.Fatalf("unexpected Nemotron-H MoE spec: %+v", spec)
	}
}

func TestReadNemotronHDenseSpecReadsGroupedSSM(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("nemotron_h",
		".block_count", 3,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", []uint32{0, 0, 6},
		".attention.head_count", []uint32{2, 0, 2},
		".attention.head_count_kv", []uint32{1, 0, 1},
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 16,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 4,
		".ssm.group_count", 2,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "nemotron_h" || spec.IsRecurrentLayer(0) || !spec.IsRecurrentLayer(1) ||
		spec.LayerFeedForwardLength(2) != 6 || spec.SSMInnerSize != 16 || spec.SSMGroupCount != 2 ||
		spec.ExpertCount != 0 {
		t.Fatalf("unexpected Nemotron-H spec: %+v", spec)
	}
}

func TestReadTalkieSpecUsesUnweightedRMSNormAndDirectLogitScale(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("talkie",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".logit_scale", 0.125,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "talkie" || !spec.UsesUnweightedRMSNorm() ||
		spec.UsesUnweightedLayerNorm() || spec.RopeDimensionCount != 4 ||
		usesNormalRoPE(spec.Architecture) || spec.OutputLogitMultiplier() != 0.125 {
		t.Fatalf("unexpected Talkie spec: %+v", spec)
	}
}

func TestReadSpecRejectsUnsupportedRoPEScaling(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 128,
		".feed_forward_length", 256,
		".attention.head_count", 4,
		".attention.head_count_kv", 2,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "llama3",
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	_, err := ReadSpec(file)
	if err == nil || !strings.Contains(err.Error(), "unsupported RoPE scaling") {
		t.Fatalf("error = %v, want unsupported RoPE scaling", err)
	}
}

func TestReadNormalRoPELongRoPESpecs(t *testing.T) {
	for _, architecture := range []string{"llama", "llama-embed", "minicpm", "mistral3"} {
		t.Run(architecture, func(t *testing.T) {
			prefix := architecture + "."
			file := &gguf.File{Metadata: archMetadata(architecture,
				prefix+"block_count", 1,
				prefix+"context_length", 8192,
				prefix+"embedding_length", 8,
				prefix+"feed_forward_length", 16,
				prefix+"attention.head_count", 2,
				prefix+"attention.head_count_kv", 1,
				prefix+"rope.freq_base", float32(10000),
				prefix+"rope.scaling.type", "longrope",
				prefix+"rope.scaling.original_context_length", 4096,
				prefix+"rope.scaling.attn_factor", 1.25,
				prefix+"attention.layer_norm_rms_epsilon", 1e-5,
			)}
			spec := testcheck.Must(ReadSpec(file))(t)
			if spec.RopeScalingType != "longrope" || spec.RopeDimensionCount != 4 ||
				spec.OriginalContextLength != 4096 || spec.RopeAttentionFactor != 1.25 ||
				!supportsLongRoPE(architecture) {
				t.Fatalf("unexpected %s LongRoPE spec: %+v", architecture, spec)
			}
		})
	}
}

func metadata(key string, valueType gguf.ValueType, data any) gguf.Metadata {
	return gguftest.Metadata(key, valueType, data)
}

func graniteMetadata() []gguf.Metadata {
	return archMetadata("granite",
		".block_count", 32,
		".context_length", 4096,
		".embedding_length", 4096,
		".feed_forward_length", 11008,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".logit_scale", float32(8),
	)
}

func mistral3Metadata() []gguf.Metadata {
	return archMetadata("mistral3",
		".block_count", 34,
		".context_length", 32768,
		".embedding_length", 4096,
		".feed_forward_length", 14336,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(1_000_000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)
}
