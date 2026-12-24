package model

import (
	"overgo/internal/gguf"
	"overgo/internal/testcheck"

	"math"

	"slices"
	"strings"

	"testing"
)

func TestReadFalconSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("falcon",
		".block_count", 60,
		".context_length", 2048,
		".embedding_length", 8192,
		".feed_forward_length", 32768,
		".attention.head_count", 128,
		".rope.dimension_count", 64,
		".attention.layer_norm_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "falcon" || spec.HeadCountKV != 128 ||
		spec.KeyLength != 64 || spec.RopeDimensionCount != 64 ||
		spec.RopeFrequencyBase != 10000 || !spec.UsesLayerNorm() ||
		!usesParallelResidual(spec.Architecture) {
		t.Fatalf("unexpected Falcon spec: %+v", spec)
	}
}

func TestReadBitNetSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("bitnet",
		".block_count", 26,
		".context_length", 4096,
		".embedding_length", 2560,
		".feed_forward_length", 6912,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "bitnet" || spec.KeyLength != 80 ||
		spec.HeadCountKV != 8 || spec.RMSNormEpsilon != 1e-5 {
		t.Fatalf("unexpected BitNet spec: %+v", spec)
	}
}

func TestReadSmolLM3Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("smollm3",
		".block_count", 36,
		".context_length", 65536,
		".embedding_length", 2048,
		".feed_forward_length", 8192,
		".attention.head_count", 16,
		".attention.head_count_kv", 4,
		".rope.freq_base", float32(1_000_000),
		".attention.scale", 0.125,
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "smollm3" ||
		spec.NoRopeLayerStep != 4 ||
		spec.AttentionScale != 0.125 ||
		!spec.UsesRoPE(2) ||
		spec.UsesRoPE(3) {
		t.Fatalf("unexpected SmolLM3 spec: %+v", spec)
	}
}

func TestReadMiniCPMSpecScales(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("minicpm",
		".block_count", 40,
		".context_length", 4096,
		".embedding_length", 2304,
		".feed_forward_length", 5760,
		".attention.head_count", 36,
		".attention.head_count_kv", 36,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".embedding_scale", float32(10),
		".residual_scale", 0.2,
		".logit_scale", 0.5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "minicpm" ||
		spec.EmbeddingScale != 10 ||
		spec.ResidualScale != 0.2 ||
		spec.LogitScale != 0.5 ||
		spec.InputEmbeddingScale() != 10 ||
		spec.OutputLogitMultiplier() != 2 {
		t.Fatalf("unexpected MiniCPM spec: %+v", spec)
	}
}

func TestReadMiniCPMSpecUsesProfileScaleDefaults(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("minicpm",
		".block_count", 40,
		".context_length", 4096,
		".embedding_length", 2304,
		".feed_forward_length", 5760,
		".attention.head_count", 36,
		".attention.head_count_kv", 36,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	defaults := spec.Profile().MetadataDefaults
	if spec.EmbeddingScale != defaults.EmbeddingScale ||
		math.Abs(float64(spec.ResidualScale)-float64(defaults.ResidualScalePerSqrtBlock)/math.Sqrt(float64(spec.BlockCount))) > 1e-7 ||
		math.Abs(float64(spec.LogitScale)-float64(defaults.LogitScaleNumerator)/float64(spec.EmbeddingLength)) > 1e-7 {
		t.Fatalf("unexpected MiniCPM default scales: %+v", spec)
	}
}

func TestReadGraniteDenseSpec(t *testing.T) {
	file := &gguf.File{Metadata: append(graniteMetadata(),
		metadata("granite.embedding_scale", gguf.ValueTypeFloat32, float32(2)),
		metadata("granite.residual_scale", gguf.ValueTypeFloat32, float32(0.5)),
		metadata("granite.attention.scale", gguf.ValueTypeFloat32, float32(0.25)),
		metadata("granite.rope.scaling.finetuned", gguf.ValueTypeBool, false),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "granite" ||
		spec.EmbeddingScale != 2 ||
		spec.ResidualScale != 0.5 ||
		spec.AttentionScale != 0.25 ||
		spec.LogitScale != 8 ||
		spec.UsesRoPE(0) ||
		spec.OutputLogitMultiplier() != 0.125 {
		t.Fatalf("unexpected Granite spec: %+v", spec)
	}
}

func TestReadGraniteSameArchitectureMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: append(graniteMetadata(),
		metadata("granite.expert_count", gguf.ValueTypeUint32, uint32(8)),
		metadata("granite.expert_used_count", gguf.ValueTypeUint32, uint32(2)),
		metadata("granite.expert_shared_feed_forward_length", gguf.ValueTypeUint32, uint32(4096)),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "granite" || spec.ExpertCount != 8 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != spec.FeedForwardLength ||
		spec.SharedExpertFF != 4096 || !spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1 {
		t.Fatalf("unexpected Granite MoE spec: %+v", spec)
	}
}

func TestReadGraniteLongRoPESpec(t *testing.T) {
	file := &gguf.File{Metadata: append(graniteMetadata(),
		metadata("granite.rope.scaling.type", gguf.ValueTypeString, "longrope"),
		metadata("granite.rope.dimension_count", gguf.ValueTypeUint32, uint32(128)),
		metadata("granite.rope.scaling.original_context_length", gguf.ValueTypeUint32, uint32(2048)),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.RopeScalingType != "longrope" || spec.RopeDimensionCount != 128 ||
		spec.OriginalContextLength != 2048 || !supportsLongRoPE(spec.Architecture) {
		t.Fatalf("unexpected Granite LongRoPE spec: %+v", spec)
	}
}

func TestReadGraniteMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("granitemoe",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_shared_feed_forward_length", 5,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".logit_scale", float32(8),
		".embedding_scale", float32(2),
		".residual_scale", 0.5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "granitemoe" || spec.ExpertCount != 8 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
		spec.SharedExpertFF != 5 || !spec.ExpertWeightsNorm ||
		spec.ExpertWeightsScale != 1 || spec.EmbeddingScale != 2 ||
		spec.ResidualScale != 0.5 || spec.OutputLogitMultiplier() != 0.125 ||
		!usesNormalRoPE(spec.Architecture) {
		t.Fatalf("unexpected GraniteMoE spec: %+v", spec)
	}
}

func TestReadSmallThinkerSpec(t *testing.T) {
	const slidingWindow = uint32(1024)
	file := &gguf.File{Metadata: archMetadata("smallthinker",
		".block_count", 8,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		metadata("smallthinker.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		metadata("smallthinker.attention.sliding_window", gguf.ValueTypeUint32, slidingWindow),
		".attention.sliding_window_pattern", 4,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(20000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	defaults := spec.Profile().MetadataDefaults
	if spec.ExpertFeedForward != 6 || !spec.ExpertWeightsNorm || spec.ExpertGatingFunc != expertGatingSigmoid ||
		spec.SlidingWindow != slidingWindow || spec.SlidingPattern != defaults.SlidingPattern ||
		spec.NoRopeLayerStep != defaults.SlidingPattern ||
		spec.RopeFrequencySWA != 20000 || spec.IsSlidingLayer(0) || !spec.IsSlidingLayer(1) ||
		spec.IsSlidingLayer(4) || spec.UsesRoPE(0) || !spec.UsesRoPE(1) || spec.UsesRoPE(4) {
		t.Fatalf("unexpected SmallThinker spec: %+v", spec)
	}
}

func TestReadSmallThinkerWithoutSlidingUsesRoPEEverywhere(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("smallthinker",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 6,
		".expert_count", 8,
		".expert_used_count", 2,
		metadata("smallthinker.expert_gating_func", gguf.ValueTypeUint32, expertGatingSoftmax),
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.SlidingWindow != 0 || spec.NoRopeLayerStep != 2 ||
		!spec.UsesRoPE(0) || !spec.UsesRoPE(1) {
		t.Fatalf("unexpected non-sliding SmallThinker spec: %+v", spec)
	}
}

func TestReadDOTS1Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("dots1",
		".block_count", 4,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 8,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_count", 2,
		".expert_weights_scale", 1.25,
		".expert_weights_norm", true,
		metadata("dots1.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		".leading_dense_block_count", 1,
		".attention.head_count", 2,
		".attention.head_count_kv", 2,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 6 || spec.SharedExpertCount != 2 ||
		spec.SharedExpertFF != 12 || spec.ExpertWeightsScale != 1.25 ||
		!spec.ExpertWeightsNorm || spec.ExpertGatingFunc != expertGatingSigmoid || spec.LeadingDenseBlocks != 1 {
		t.Fatalf("unexpected DOTS1 spec: %+v", spec)
	}
}

func TestReadMiniMaxM2Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("minimax-m2",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 6,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		metadata("minimax-m2.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.dimension_count", 2,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 6 || !spec.ExpertWeightsNorm ||
		spec.ExpertGatingFunc != expertGatingSigmoid || spec.RopeDimensionCount != 2 {
		t.Fatalf("unexpected MiniMax-M2 spec: %+v", spec)
	}
}

func TestReadGraniteRejectsIncompleteMoE(t *testing.T) {
	file := &gguf.File{Metadata: append(
		graniteMetadata(),
		metadata("granite.expert_count", gguf.ValueTypeUint32, uint32(8)),
	)}
	if _, err := ReadSpec(file); err == nil {
		t.Fatal("incomplete Granite MoE metadata was accepted")
	}
}

func TestReadGraniteDeepstackMapping(t *testing.T) {
	mapping := make([]int32, 32)
	for index := range mapping {
		mapping[index] = -1
	}
	mapping[0], mapping[3], mapping[7] = 0, 1, 2
	file := &gguf.File{Metadata: append(graniteMetadata(), gguf.Metadata{
		Key: "granite.deepstack_mapping",
		Value: gguf.Value{
			Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeInt32, Data: mapping,
		},
	})}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.DeepstackLayerCount != 3 || !slices.Equal(spec.DeepstackMapping, mapping) {
		t.Fatalf("Granite deepstack count/mapping = %d/%v", spec.DeepstackLayerCount, spec.DeepstackMapping)
	}
}

// TestReadPlainDenseSpecs covers the dense decoders whose metadata differs only
// in norm kind and attention scale: each derives a 128-wide head and RoPE.
func TestReadPlainDenseSpecs(t *testing.T) {
	for _, entry := range []struct {
		common    CommonSpec
		attention AttentionSpec
		layerNorm bool
		scale     float32
	}{
		{CommonSpec{Architecture: "maincoder", BlockCount: 32, ContextLength: 32768, EmbeddingLength: 2048, FeedForwardLength: 8192},
			AttentionSpec{HeadCount: 16, HeadCountKV: 4, RopeFrequencyBase: 1_000_000}, false, 0},
		{CommonSpec{Architecture: "orion", BlockCount: 40, ContextLength: 4096, EmbeddingLength: 5120, FeedForwardLength: 13696},
			AttentionSpec{HeadCount: 40, HeadCountKV: 40, RopeFrequencyBase: 10000}, true, 0},
		{CommonSpec{Architecture: "starcoder2", BlockCount: 30, ContextLength: 16384, EmbeddingLength: 3072, FeedForwardLength: 12288},
			AttentionSpec{HeadCount: 24, HeadCountKV: 2, RopeFrequencyBase: 100000}, true, 0},
		{CommonSpec{Architecture: "codeshell", BlockCount: 42, ContextLength: 8192, EmbeddingLength: 4096, FeedForwardLength: 16384},
			AttentionSpec{HeadCount: 32, HeadCountKV: 8, RopeFrequencyBase: 10000}, true, 0},
		{CommonSpec{Architecture: "arcee", BlockCount: 36, ContextLength: 32768, EmbeddingLength: 3072, FeedForwardLength: 8192},
			AttentionSpec{HeadCount: 24, HeadCountKV: 8, RopeFrequencyBase: 10000}, false, 0.125},
		{CommonSpec{Architecture: "nemotron", BlockCount: 32, ContextLength: 4096, EmbeddingLength: 4096, FeedForwardLength: 11008},
			AttentionSpec{HeadCount: 32, HeadCountKV: 8, RopeFrequencyBase: 10000}, true, 0},
		{CommonSpec{Architecture: "jais2", BlockCount: 32, ContextLength: 32768, EmbeddingLength: 4096, FeedForwardLength: 14336},
			AttentionSpec{HeadCount: 32, HeadCountKV: 32, RopeFrequencyBase: 10000}, true, 0},
		{CommonSpec{Architecture: "seed_oss", BlockCount: 64, ContextLength: 32768, EmbeddingLength: 5120, FeedForwardLength: 13824},
			AttentionSpec{HeadCount: 40, HeadCountKV: 8, RopeFrequencyBase: 10000}, false, 0.125},
	} {
		architecture := entry.common.Architecture
		t.Run(architecture, func(t *testing.T) {
			epsilonKey := architecture + ".attention.layer_norm_rms_epsilon"
			if entry.layerNorm {
				epsilonKey = architecture + ".attention.layer_norm_epsilon"
			}
			extra := archMetadata("", epsilonKey, 1e-5)
			if entry.scale != 0 {
				extra = append(extra, metadata(architecture+".attention.scale", gguf.ValueTypeFloat32, entry.scale))
			}
			spec := testcheck.Must(ReadSpec(denseSpecFixture(entry.common, entry.attention, extra...)))(t)
			epsilon, other := spec.RMSNormEpsilon, spec.LayerNormEpsilon
			if entry.layerNorm {
				epsilon, other = other, epsilon
			}
			if spec.Architecture != architecture || spec.UsesLayerNorm() != entry.layerNorm ||
				epsilon != 1e-5 || other != 0 || spec.AttentionScale != entry.scale ||
				spec.KeyLength != 128 || spec.ValueLength != 128 || !spec.UsesRoPE(0) {
				t.Fatalf("unexpected %s spec: %+v", architecture, spec)
			}
		})
	}
}

func TestReadDenseMistral3Spec(t *testing.T) {
	file := &gguf.File{Metadata: mistral3Metadata()}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "mistral3" ||
		spec.KeyLength != 128 ||
		spec.ValueLength != 128 ||
		!spec.UsesRoPE(0) {
		t.Fatalf("unexpected Mistral 3 spec: %+v", spec)
	}
}

func TestReadBaichuanVariantsSpec(t *testing.T) {
	metadataValues := archMetadata("baichuan",
		".block_count", 32,
		".context_length", 4096,
		".embedding_length", 4096,
		".feed_forward_length", 11008,
		".attention.head_count", 32,
		".attention.head_count_kv", 32,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)
	spec := testcheck.Must(ReadSpec(&gguf.File{Metadata: metadataValues}))(t)
	if spec.Architecture != "baichuan" ||
		spec.BlockCount != 32 ||
		spec.KeyLength != 128 ||
		!spec.UsesRoPE(0) {
		t.Fatalf("unexpected Baichuan spec: %+v", spec)
	}

	metadataValues[1] = metadata("baichuan.block_count", gguf.ValueTypeUint32, uint32(40))
	metadataValues = append(metadataValues[:7], metadataValues[8:]...)
	profile, ok := LookupArchitecture("baichuan")
	if !ok {
		t.Fatal("Baichuan profile is absent")
	}
	profile.MetadataDefaults.RopeDisabled = true
	profile.MetadataDefaults.MaxALiBiBias = 8
	spec = testcheck.Must(ReadSpecWithProfile(&gguf.File{Metadata: metadataValues}, profile))(t)
	if spec.BlockCount != 40 || spec.UsesRoPE(0) || spec.MaxALiBiBias != 8 {
		t.Fatalf("unexpected Baichuan 13B spec: %+v", spec)
	}
}

func TestReadOLMoSpec(t *testing.T) {
	metadataValues := archMetadata("olmo",
		".block_count", 32,
		".context_length", 4096,
		".embedding_length", 4096,
		".feed_forward_length", 11008,
		".attention.head_count", 32,
		".attention.head_count_kv", 8,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_epsilon", 1e-5,
	)
	spec := testcheck.Must(ReadSpec(&gguf.File{Metadata: metadataValues}))(t)
	if spec.Architecture != "olmo" || !spec.UsesUnweightedLayerNorm() || spec.KeyLength != 128 {
		t.Fatalf("unexpected OLMo spec: %+v", spec)
	}
	metadataValues = append(metadataValues,
		metadata("olmo.attention.clamp_kqv", gguf.ValueTypeFloat32, float32(8)),
	)
	clamped := testcheck.Must(ReadSpec(&gguf.File{Metadata: metadataValues}))(t)
	if clamped.AttentionClamp != 8 {
		t.Fatalf("OLMo clamp = %g, want 8", clamped.AttentionClamp)
	}
}

func TestReadMPTAndOLMoRejectInvalidClamp(t *testing.T) {
	for _, architecture := range []string{"mpt", "olmo"} {
		prefix := architecture + "."
		metadataItems := archMetadata(architecture,
			prefix+"block_count", 2,
			prefix+"context_length", 128,
			prefix+"embedding_length", 16,
			prefix+"feed_forward_length", 64,
			prefix+"attention.head_count", 4,
			prefix+"attention.head_count_kv", 2,
			prefix+"attention.layer_norm_epsilon", 1e-5,
			prefix+"attention.clamp_kqv", float32(-1),
			prefix+"vocab_size", 32,
		)
		if _, err := ReadSpec(&gguf.File{Metadata: metadataItems}); err == nil {
			t.Fatalf("negative %s clamp was accepted", architecture)
		}
	}
}

func TestReadMistral3TemperatureAndMoESpec(t *testing.T) {
	file := &gguf.File{Metadata: append(mistral3Metadata(),
		metadata("mistral3.rope.scaling.original_context_length", gguf.ValueTypeUint32, uint32(8192)),
		metadata("mistral3.attention.temperature_scale", gguf.ValueTypeFloat32, float32(0.1)),
		metadata("mistral3.expert_count", gguf.ValueTypeUint32, uint32(8)),
		metadata("mistral3.expert_used_count", gguf.ValueTypeUint32, uint32(2)),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.AttentionTempScale != 0.1 || spec.AttentionTempFloor != 8192 ||
		spec.OriginalContextLength != 8192 || spec.ExpertCount != 8 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != spec.FeedForwardLength ||
		!spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 1 {
		t.Fatalf("unexpected Mistral 3 variant spec: %+v", spec)
	}
}

func TestReadMistral3RejectsInvalidVariants(t *testing.T) {
	tests := [][]gguf.Metadata{
		{
			metadata("mistral3.attention.temperature_scale", gguf.ValueTypeFloat32, float32(-0.1)),
		},
		{
			metadata("mistral3.expert_count", gguf.ValueTypeUint32, uint32(8)),
		},
		{
			metadata("mistral3.expert_count", gguf.ValueTypeUint32, uint32(8)),
			metadata("mistral3.expert_used_count", gguf.ValueTypeUint32, uint32(9)),
		},
	}
	for index, extra := range tests {
		file := &gguf.File{Metadata: append(mistral3Metadata(), extra...)}
		if _, err := ReadSpec(file); err == nil {
			t.Fatalf("invalid Mistral 3 variant %d was accepted", index)
		}
	}
}

func TestReadMistral3YaRNSpec(t *testing.T) {
	file := &gguf.File{Metadata: append(mistral3Metadata(),
		metadata("mistral3.rope.scaling.type", gguf.ValueTypeString, "yarn"),
		metadata("mistral3.rope.scaling.factor", gguf.ValueTypeFloat32, float32(4)),
		metadata("mistral3.rope.scaling.original_context_length", gguf.ValueTypeUint32, uint32(8192)),
		metadata("mistral3.rope.scaling.attn_factor", gguf.ValueTypeFloat32, float32(1.2)),
		metadata("mistral3.rope.scaling.yarn_log_multiplier", gguf.ValueTypeFloat32, float32(2)),
		metadata("mistral3.rope.scaling.yarn_beta_fast", gguf.ValueTypeFloat32, float32(16)),
		metadata("mistral3.rope.scaling.yarn_beta_slow", gguf.ValueTypeFloat32, float32(2)),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	wantAttention := float32(1.2 / (1 + 0.2*math.Log(4)))
	if spec.RopeScalingType != "yarn" || spec.RopeScalingFactor != 4 ||
		spec.OriginalContextLength != 8192 || spec.YaRNExtFactor != 1 ||
		math.Abs(float64(spec.YaRNAttentionFactor-wantAttention)) > 1e-6 ||
		spec.YaRNBetaFast != 16 || spec.YaRNBetaSlow != 2 ||
		spec.RopeYaRNLogMultiplier != 2 {
		t.Fatalf("unexpected Mistral 3 YaRN spec: %+v", spec)
	}
}

func TestReadNormalRoPEYaRNSpecs(t *testing.T) {
	for _, architecture := range []string{"llama", "llama-embed", "minicpm"} {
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
				prefix+"rope.scaling.type", "yarn",
				prefix+"rope.scaling.factor", float32(4),
				prefix+"rope.scaling.original_context_length", 4096,
				prefix+"rope.scaling.attn_factor", 1.2,
				prefix+"attention.layer_norm_rms_epsilon", 1e-5,
			)}
			spec := testcheck.Must(ReadSpec(file))(t)
			if spec.RopeScalingType != "yarn" || spec.RopeScalingFactor != 4 ||
				spec.OriginalContextLength != 4096 || spec.YaRNExtFactor != 1 ||
				spec.YaRNAttentionFactor != 1.2 || spec.YaRNBetaFast != 32 ||
				spec.YaRNBetaSlow != 1 {
				t.Fatalf("unexpected %s YaRN spec: %+v", architecture, spec)
			}
		})
	}
}

func TestReadSpecDerivesHeadLength(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 128,
		".feed_forward_length", 256,
		".attention.head_count", 4,
		".attention.head_count_kv", 2,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.KeyLength != 32 || spec.ValueLength != 32 {
		t.Fatalf("derived lengths = %d/%d, want 32/32", spec.KeyLength, spec.ValueLength)
	}
}

func TestReadLlamaEmbedSpecUsesBidirectionalLlamaExecution(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama-embed",
		".block_count", 2,
		".context_length", 2048,
		".embedding_length", 128,
		".feed_forward_length", 256,
		".attention.head_count", 4,
		".attention.head_count_kv", 2,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-5,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "llama-embed" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		!usesNormalRoPE(spec.Architecture) || spec.KeyLength != 32 || spec.ValueLength != 32 {
		t.Fatalf("unexpected Llama Embed spec: %+v", spec)
	}
}

func TestReadPanguEmbeddedSpecUsesCausalNeoXLongRoPE(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("pangu-embedded",
		".block_count", 26,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
		".rope.scaling.type", "longrope",
		".rope.scaling.original_context_length", 2048,
		".rope.scaling.attn_factor", 1.25,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "pangu-embedded" || spec.NonCausalAttention || spec.IsEncoderOnly() ||
		usesNormalRoPE(spec.Architecture) || !supportsLongRoPE(spec.Architecture) ||
		spec.RopeDimensionCount != 4 || spec.OriginalContextLength != 2048 ||
		spec.RopeAttentionFactor != 1.25 {
		t.Fatalf("unexpected Pangu Embedded spec: %+v", spec)
	}
}

func TestReadModernBERTSpecUsesDenseFirstSymmetricWindows(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("modern-bert",
		".block_count", 22,
		".context_length", 8192,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".rope.freq_base", float32(10000),
		".rope.freq_base_swa", float32(50000),
		".attention.sliding_window", 128,
		".attention.sliding_window_pattern", 3,
		".attention.layer_norm_epsilon", 1e-5,
		".hidden_activation", "swish",
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "modern-bert" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		!spec.UsesWeightOnlyLayerNorm() || spec.HeadCountKV != 2 || spec.RopeDimensionCount != 4 ||
		spec.HiddenActivation != "swiglu" || spec.IsSlidingLayer(0) || !spec.IsSlidingLayer(1) ||
		!spec.IsSlidingLayer(2) || spec.IsSlidingLayer(3) {
		t.Fatalf("unexpected ModernBERT spec: %+v", spec)
	}
}

func TestReadGemmaEmbeddingSpecUsesPeriodicSymmetricWindows(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gemma-embedding",
		".block_count", 24,
		".context_length", 2048,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.sliding_window", 128,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".dense_2_feat_in", 8,
		".dense_2_feat_out", 6,
		".dense_3_feat_in", 6,
		".dense_3_feat_out", 8,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gemma-embedding" || !spec.NonCausalAttention || !spec.IsEncoderOnly() ||
		spec.HeadCountKV != 1 || spec.RopeFrequencyBase != 10000 || spec.RopeFrequencySWA != 10000 ||
		spec.RopeDimensionCount != 4 || spec.SlidingPattern != 6 || !spec.IsSlidingLayer(0) ||
		!spec.IsSlidingLayer(4) || spec.IsSlidingLayer(5) || spec.InputEmbeddingScale() != float32(math.Sqrt(8)) ||
		spec.Dense2FeatureOut != 6 || spec.Dense3FeatureIn != 6 {
		t.Fatalf("unexpected Gemma embedding spec: %+v", spec)
	}
}

func TestReadSpecAcceptsLinearRoPEScaling(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama",
		".block_count", 2,
		".context_length", 8192,
		".embedding_length", 128,
		".feed_forward_length", 256,
		".attention.head_count", 4,
		".attention.head_count_kv", 2,
		".rope.freq_base", float32(10000),
		".rope.scaling.type", "linear",
		".rope.scaling.factor", float32(4),
		".final_logit_softcapping", float32(30),
		".attention.layer_norm_rms_epsilon", 1e-5,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.RopeScalingType != "linear" ||
		spec.RopeScalingFactor != 4 ||
		spec.FinalLogitSoftcap != 30 {
		t.Fatalf(
			"scaling = %q/%v softcap=%v, want linear/4/30",
			spec.RopeScalingType,
			spec.RopeScalingFactor,
			spec.FinalLogitSoftcap,
		)
	}
}

func TestReadGemma2SpecDefaults(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gemma2",
		".block_count", 26,
		".context_length", 8192,
		".embedding_length", 2304,
		".feed_forward_length", 9216,
		".attention.head_count", 8,
		".attention.head_count_kv", 4,
		".attention.key_length", 256,
		".attention.value_length", 256,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".attn_logit_softcapping", float32(50),
		".final_logit_softcapping", float32(30),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gemma2" ||
		spec.RopeFrequencySWA != 10000 ||
		spec.SlidingWindow != 4096 ||
		spec.SlidingPattern != 2 ||
		spec.AttentionSoftcap != 50 ||
		spec.FinalLogitSoftcap != 30 ||
		!spec.IsSlidingLayer(0) ||
		spec.IsSlidingLayer(1) {
		t.Fatalf("unexpected Gemma 2 spec: %+v", spec)
	}
}

func TestReadGemmaSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("gemma",
		".block_count", 18,
		".context_length", 8192,
		".embedding_length", 2048,
		".feed_forward_length", 16384,
		".attention.head_count", 8,
		".attention.head_count_kv", 1,
		".attention.key_length", 256,
		".attention.value_length", 256,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "gemma" ||
		spec.BlockCount != 18 ||
		spec.IsSlidingLayer(0) {
		t.Fatalf("unexpected Gemma spec: %+v", spec)
	}
}

func TestReadQwen35Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen35",
		".block_count", 33,
		".nextn_predict_layers", 1,
		".context_length", 262144,
		".embedding_length", 4096,
		".feed_forward_length", 12288,
		".attention.head_count", 16,
		".attention.head_count_kv", 4,
		".attention.key_length", 256,
		".attention.value_length", 256,
		".rope.freq_base", float32(10_000_000),
		".rope.dimension_count", 64,
		".rope.dimension_sections", []int32{11, 11, 10, 0},
		".attention.layer_norm_rms_epsilon", 1e-6,
		".ssm.conv_kernel", 4,
		".ssm.inner_size", 4096,
		".ssm.state_size", 128,
		".ssm.time_step_rank", 32,
		".ssm.group_count", 16,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen35" || spec.BlockCount != 32 || spec.NextNPredictLayers != 1 || spec.SSMStateSize != 128 ||
		spec.FullAttentionInterval != 4 ||
		spec.RopeSections != [4]int32{11, 11, 10, 0} ||
		!spec.IsRecurrentLayer(0) || spec.IsRecurrentLayer(3) {
		t.Fatalf("unexpected Qwen3.5 spec: %+v", spec)
	}
}

func TestReadKimiLinearSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("kimi-linear",
		".block_count", 2,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", []uint32{0, 1},
		".attention.key_length_mla", 4,
		".attention.value_length_mla", 2,
		".attention.kv_lora_rank", 3,
		".rope.dimension_count", 2,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".ssm.conv_kernel", 3,
		".kda.head_dim", 2,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_count", 1,
		".leading_dense_block_count", 1,
		".expert_weights_scale", 2.446,
		metadata("kimi-linear.expert_gating_func", gguf.ValueTypeUint32, expertGatingSigmoid),
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "kimi-linear" || !spec.RopeDisabled ||
		!spec.IsRecurrentLayer(0) || spec.IsRecurrentLayer(1) ||
		spec.KDAHeadDim != 2 || spec.SSMInnerSize != 4 ||
		spec.KVLoRARank != 3 || spec.SharedExpertFF != 6 ||
		!spec.ExpertWeightsNorm || spec.ExpertWeightsScale != 2.446 {
		t.Fatalf("unexpected Kimi Linear spec: %+v", spec)
	}
}

func TestReadRWKV6Qwen2Spec(t *testing.T) {
	prefix := "rwkv6qwen2."
	file := &gguf.File{Metadata: archMetadata("rwkv6qwen2",
		prefix+"block_count", 2,
		prefix+"context_length", 4096,
		prefix+"embedding_length", 8,
		prefix+"feed_forward_length", 12,
		prefix+"vocab_size", 32,
		prefix+"attention.head_count", 2,
		prefix+"attention.head_count_kv", 1,
		prefix+"attention.layer_norm_rms_epsilon", 1e-6,
		prefix+"wkv.head_size", 4,
		prefix+"time_mix_extra_dim", 3,
		prefix+"time_decay_extra_dim", 2,
		prefix+"rescale_every_n_layers", 2,
		prefix+"token_shift_count", 1,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "rwkv6qwen2" || !spec.RopeDisabled || spec.WKVHeadSize != 4 ||
		spec.TimeMixExtraDim != 3 || spec.TimeDecayExtraDim != 2 || spec.RescaleEvery != 2 ||
		spec.TokenShiftCount != 1 || spec.KeyLength != 4 || spec.ValueLength != 4 {
		t.Fatalf("unexpected WKV6-Qwen2 spec: %+v", spec)
	}
}

func TestReadRWKV6Spec(t *testing.T) {
	prefix := "rwkv6."
	file := &gguf.File{Metadata: archMetadata("rwkv6",
		prefix+"block_count", 2,
		prefix+"context_length", 4096,
		prefix+"embedding_length", 8,
		prefix+"feed_forward_length", 12,
		prefix+"vocab_size", 32,
		prefix+"attention.head_count", 2,
		prefix+"attention.head_count_kv", 2,
		prefix+"attention.layer_norm_epsilon", 1e-5,
		prefix+"wkv.head_size", 4,
		prefix+"time_mix_extra_dim", 3,
		prefix+"time_decay_extra_dim", 2,
		prefix+"rescale_every_n_layers", 2,
		prefix+"token_shift_count", 2,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "rwkv6" || !spec.RopeDisabled || !spec.UsesLayerNorm() ||
		spec.WKVHeadSize != 4 || spec.TimeMixExtraDim != 3 || spec.TimeDecayExtraDim != 2 ||
		spec.RescaleEvery != 2 || spec.TokenShiftCount != 2 || spec.KeyLength != 4 || spec.ValueLength != 4 {
		t.Fatalf("unexpected WKV6 spec: %+v", spec)
	}
}

func TestReadRWKV7FamilySpec(t *testing.T) {
	for _, test := range []struct {
		architecture string
		shiftCount   uint32
		gateRank     uint32
		layerNorm    bool
	}{{"rwkv7", 2, 2, true}, {"arwkv7", 1, 0, false}} {
		t.Run(test.architecture, func(t *testing.T) {
			prefix := test.architecture + "."
			items := archMetadata("",
				metadata("general.architecture", gguf.ValueTypeString, test.architecture),
				prefix+"block_count", 2,
				prefix+"context_length", 4096,
				prefix+"embedding_length", 8,
				prefix+"feed_forward_length", 12,
				prefix+"vocab_size", 32,
				prefix+"attention.head_count", 2,
				prefix+"attention.head_count_kv", 2,
				prefix+"wkv.head_size", 4,
				prefix+"attention.decay_lora_rank", 3,
				prefix+"attention.iclr_lora_rank", 2,
				prefix+"attention.value_residual_mix_lora_rank", 3,
			)
			if test.layerNorm {
				items = append(items,
					metadata(prefix+"attention.layer_norm_epsilon", gguf.ValueTypeFloat32, float32(1e-5)),
					metadata(prefix+"attention.gate_lora_rank", gguf.ValueTypeUint32, test.gateRank),
				)
			} else {
				items = append(items, metadata(prefix+"attention.layer_norm_rms_epsilon", gguf.ValueTypeFloat32, float32(1e-6)))
			}
			spec := testcheck.Must(ReadSpec(&gguf.File{Metadata: items}))(t)
			if spec.Architecture != test.architecture || !spec.RopeDisabled ||
				spec.WKVHeadSize != 4 || spec.DecayLoRARank != 3 || spec.ICLRLoRARank != 2 ||
				spec.ValueMixLoRARank != 3 || spec.GateLoRARank != test.gateRank ||
				spec.TokenShiftCount != test.shiftCount || spec.UsesLayerNorm() != test.layerNorm {
				t.Fatalf("unexpected %s spec: %+v", test.architecture, spec)
			}
		})
	}
}

func TestReadQwen3NextSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen3next",
		".block_count", 48,
		".context_length", 262144,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10_000_000),
		".rope.dimension_count", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 4,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 2,
		".ssm.group_count", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 10,
		".expert_weights_scale", 1.25,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "qwen3next" || spec.BlockCount != 48 ||
		spec.RopeDimensionCount != 4 || spec.ExpertCount != 4 ||
		spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
		spec.SharedExpertFF != 10 || spec.ExpertWeightsScale != 1.25 ||
		!spec.IsRecurrentLayer(0) || spec.IsRecurrentLayer(3) {
		t.Fatalf("unexpected Qwen3-Next spec: %+v", spec)
	}
}

func TestReadQwen35MoESpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen35moe",
		".block_count", 4,
		".context_length", 1024,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 4,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 2,
		".ssm.group_count", 1,
		".expert_count", 4,
		".expert_used_count", 2,
		".expert_feed_forward_length", 6,
		".expert_shared_feed_forward_length", 10,
		".expert_weights_scale", 1.25,
		".rope.dimension_sections", []int32{1, 1, 0, 0},
	)}
	for _, architecture := range []string{"qwen35moe", "qwen4exp"} {
		t.Run(architecture, func(t *testing.T) {
			candidate := &gguf.File{Metadata: slices.Clone(file.Metadata)}
			for i := range candidate.Metadata {
				entry := &candidate.Metadata[i]
				entry.Key = strings.Replace(entry.Key, "qwen35moe.", architecture+".", 1)
				if entry.Key == "general.architecture" {
					entry.Value.Data = architecture
				}
			}
			if architecture == "qwen4exp" {
				candidate.Metadata = slices.DeleteFunc(candidate.Metadata, func(entry gguf.Metadata) bool {
					return entry.Key == architecture+".feed_forward_length"
				})
				candidate.Metadata = append(candidate.Metadata,
					metadata(architecture+".hyper_connection.count", gguf.ValueTypeUint32, uint32(4)),
					metadata(architecture+".hyper_connection.low_rank", gguf.ValueTypeUint32, uint32(3)),
					metadata(architecture+".attention.indexer.head_count", gguf.ValueTypeUint32, uint32(2)),
					metadata(architecture+".attention.indexer.key_length", gguf.ValueTypeUint32, uint32(4)),
					metadata(architecture+".attention.indexer.top_k", gguf.ValueTypeUint32, uint32(6)),
					gguf.Metadata{Key: architecture + ".attention.compress_ratios", Value: gguf.Value{Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeInt32, Data: []int32{0, 0, 0, 3}}},
				)
			}
			spec := testcheck.Must(ReadSpec(candidate))(t)
			if spec.Architecture != architecture || spec.ExpertCount != 4 ||
				spec.ExpertUsedCount != 2 || spec.ExpertFeedForward != 6 ||
				spec.SharedExpertFF != 10 || spec.ExpertWeightsScale != 1.25 ||
				!spec.IsRecurrentLayer(0) || spec.IsRecurrentLayer(3) {
				t.Fatalf("unexpected hybrid MoE spec: %+v", spec)
			}
			if architecture == "qwen4exp" && (spec.HyperConnectionCount != 4 || spec.HyperConnectionRank != 3) {
				t.Fatalf("hyperconnection dimensions = %d, %d", spec.HyperConnectionCount, spec.HyperConnectionRank)
			}
			if architecture == "qwen4exp" && (spec.IndexerHeadCount != 2 || spec.IndexerKeyLength != 4 || spec.IndexerTopK != 6 || !slices.Equal(spec.CompressRatios, []uint32{0, 0, 0, 3})) {
				t.Fatalf("sparse indexer dimensions or schedule = %+v", spec)
			}
			if architecture == "qwen4exp" {
				if plan := fixtureModelPlan(t, spec, Weights{}); plan.SelectsAttentionBlocks(spec.IndexerTopK) || !plan.SelectsAttentionBlocks(spec.IndexerTopK+1) {
					t.Fatal("block-sparse plan does not change its graph at the indexer budget")
				}
				candidate.Metadata = append(candidate.Metadata, gguf.Metadata{Key: architecture + ".ple.layers", Value: gguf.Value{Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeInt32, Data: []int32{0}}})
				if _, err := ReadSpec(candidate); err == nil {
					t.Fatal("incomplete ngram metadata accepted")
				}
				candidate.Metadata = append(candidate.Metadata,
					metadata(architecture+".vocab_size", gguf.ValueTypeUint32, uint32(32)),
					metadata(architecture+".ple.ngram_size", gguf.ValueTypeUint32, uint32(3)),
					metadata(architecture+".ple.heads_per_ngram", gguf.ValueTypeUint32, uint32(2)),
					metadata(architecture+".ple.conv_kernel", gguf.ValueTypeUint32, uint32(4)),
					metadata(architecture+".ple.eos_token_id", gguf.ValueTypeUint32, uint32(31)),
					metadata(architecture+".embedding_length_per_layer_input", gguf.ValueTypeUint32, uint32(2)),
				)
				for _, entry := range []struct {
					key    string
					values []uint64
				}{
					{"ple.layer_multipliers", []uint64{3, 5, 7}},
					{"ple.head_offsets", []uint64{0, 19, 42, 71}},
					{"ple.head_vocab_sizes", []uint64{19, 23, 29, 31}},
				} {
					candidate.Metadata = append(candidate.Metadata, gguf.Metadata{Key: architecture + "." + entry.key, Value: gguf.Value{Type: gguf.ValueTypeArray, ArrayType: gguf.ValueTypeUint64, Data: entry.values}})
				}
				withNGram := testcheck.Must(ReadSpec(candidate))(t)
				if withNGram.NGram == nil || withNGram.NGram.RowWidth != 2 || !slices.Equal(withNGram.NGram.Multipliers, []uint64{3, 5, 7}) {
					t.Fatalf("ngram metadata = %+v", withNGram.NGram)
				}
				withNGram.NGram.Multipliers[0] = math.MaxUint64
				if err := withNGram.validateNGram(); err == nil {
					t.Fatal("overflowing reference hash product accepted")
				}
			}
		})
	}
}

func TestReadQwen35ExplicitRecurrentLayers(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("qwen35",
		".block_count", 3,
		".nextn_predict_layers", 1,
		".context_length", 1024,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".rope.freq_base", float32(10000),
		".rope.dimension_count", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".ssm.conv_kernel", 3,
		".ssm.inner_size", 4,
		".ssm.state_size", 2,
		".ssm.time_step_rank", 2,
		".ssm.group_count", 1,
		".rope.dimension_sections", []int32{1, 1, 0, 0},
		".attention.recurrent_layers", []bool{false, true, false},
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.BlockCount != 2 || spec.NextNPredictLayers != 1 ||
		spec.IsRecurrentLayer(0) || !spec.IsRecurrentLayer(1) {
		t.Fatalf("explicit recurrent layers were not preserved: %v", spec.RecurrentLayers)
	}
}

func TestReadT5EncoderSpec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("t5encoder",
		".block_count", 24,
		".context_length", 512,
		".embedding_length", 4096,
		".feed_forward_length", 10240,
		".attention.head_count", 64,
		".attention.key_length", 64,
		".attention.value_length", 64,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".attention.relative_buckets_count", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.Architecture != "t5encoder" || spec.HeadCountKV != 64 ||
		spec.RelativeBuckets != 32 || spec.RopeFrequencyBase != 0 {
		t.Fatalf("unexpected T5 encoder spec: %+v", spec)
	}
}

func TestReadT5Spec(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("t5",
		".block_count", 2,
		".decoder_block_count", 3,
		".decoder_start_token_id", 7,
		".context_length", 512,
		".embedding_length", 8,
		".feed_forward_length", 16,
		".attention.head_count", 2,
		".attention.key_length", 4,
		".attention.value_length", 4,
		".attention.layer_norm_rms_epsilon", 1e-6,
		".attention.relative_buckets_count", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.DecoderBlockCount != 3 || spec.DecoderStartTokenID != 7 ||
		spec.HeadCountKV != 2 || spec.RopeFrequencyBase != 0 {
		t.Fatalf("unexpected T5 spec: %+v", spec)
	}
}

// denseSpecFixture preserves declared metadata; assertions stay with each case.
func denseSpecFixture(common CommonSpec, attention AttentionSpec, extra ...gguf.Metadata) *gguf.File {
	prefix := common.Architecture + "."
	return &gguf.File{Metadata: append([]gguf.Metadata{
		metadata("general.architecture", gguf.ValueTypeString, common.Architecture),
		metadata(prefix+"block_count", gguf.ValueTypeUint32, common.BlockCount),
		metadata(prefix+"context_length", gguf.ValueTypeUint32, common.ContextLength),
		metadata(prefix+"embedding_length", gguf.ValueTypeUint32, common.EmbeddingLength),
		metadata(prefix+"feed_forward_length", gguf.ValueTypeUint32, common.FeedForwardLength),
		metadata(prefix+"attention.head_count", gguf.ValueTypeUint32, attention.HeadCount),
		metadata(prefix+"attention.head_count_kv", gguf.ValueTypeUint32, attention.HeadCountKV),
		metadata(prefix+"rope.freq_base", gguf.ValueTypeFloat32, attention.RopeFrequencyBase),
	}, extra...)}
}
