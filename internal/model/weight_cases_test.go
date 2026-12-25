package model

import (
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

// weightCase is one model family's weight reading: the tensors a file of the family holds, and what the reader makes of
// them (TestReadWeights). The file is the expectation, and a case names only where its family departs from it:
//   - every tensor is read, but those unread names, and nothing else is: the catalogue's tensors are the file's, each
//     catalogued as the file holds it, shape and type, and nothing in it is set and holds no tensor
//   - a tensor is read into the field weightFields names for it, or the place lands gives it where the family departs:
//     a place of its own, or the fields that share one tensor ("TokenEmbedding,Output")
//   - a tensor of a block drafts names ("blk.1": "SingleCatalogDraft") is read into that draft
//   - the layers are the spec's blocks, recurrent names the recurrent ones, and nothing else is flagged; a sidecar is
//     a draft's file alone, read into no layers and a draft flagged MTPOnly
//   - refuses names tensors the family is not read without, each in turn, and fails the error of a reading refused whole
type weightCase struct {
	name      string
	spec      Spec
	tensors   []gguf.TensorInfo
	drafts    map[string]string
	lands     map[string]string
	unread    []string
	recurrent []int
	sidecar   bool
	refuses   []string
	fails     string
}

// TestReadWeights reads every family's case (weightCase).
func TestReadWeights(t *testing.T) {
	for _, family := range slices.Concat(denseWeightCases, hybridWeightCases, recurrentWeightCases, draftWeightCases) {
		t.Run(family.name, family.read)
	}
}

// weightFields is the field of the catalogue each tensor name is read into, N standing for the number in the name and
// in the place: a block's layer, an encoder layer, a decoder stage.
//   - "blk.N." names are a block's, read into Layers[N], or into its draft's Layer where the block is a draft's
//   - "blk.D." names are a draft's own, read into the draft
var weightFields = map[string]string{
	"altup_proj.weight":                    "AltUpProjection",
	"altup_unembd_proj.weight":             "AltUpUnembedding",
	"cls.output.weight":                    "ClassifierOutput",
	"conv1d.bias":                          "AudioDecoder.InputConvBias",
	"conv1d.weight":                        "AudioDecoder.InputConv",
	"d2t":                                  "DraftToTarget",
	"dec.output_norm.weight":               "OutputNorm",
	"dense_2.weight":                       "Dense2Output",
	"dense_3.weight":                       "Dense3Output",
	"enc.output_norm.weight":               "EncoderOutputNorm",
	"fc.weight":                            "FeatureProjection",
	"nextn.post_projection.weight":         "FeatureProjectionPost",
	"output.bias":                          "OutputBias",
	"output.weight":                        "Output",
	"output_norm.bias":                     "OutputNormBias",
	"output_norm.weight":                   "OutputNorm",
	"per_layer_model_proj.weight":          "PerLayerModelProjection",
	"per_layer_proj_norm.weight":           "PerLayerProjectionNorm",
	"per_layer_token_embd.weight":          "PerLayerTokenEmbedding",
	"position_embd.weight":                 "PositionEmbedding",
	"token_embd.weight":                    "TokenEmbedding",
	"token_embd_norm.bias":                 "TokenEmbeddingNormBias",
	"token_embd_norm.weight":               "TokenEmbeddingNorm",
	"token_types.weight":                   "TokenTypeEmbedding",
	"blk.N.altup_correct_coef.weight":      "Layers[N].AltUpCorrectCoefficient",
	"blk.N.altup_correct_scale.weight":     "Layers[N].AltUpCorrectScale",
	"blk.N.altup_predict_coef.weight":      "Layers[N].AltUpPredictCoefficient",
	"blk.N.altup_router.weight":            "Layers[N].AltUpRouter",
	"blk.N.altup_router_norm.weight":       "Layers[N].AltUpRouterNorm",
	"blk.N.attn_compressor_ape.weight":     "Layers[N].AttentionCompressorAPE",
	"blk.N.attn_compressor_gate.weight":    "Layers[N].AttentionCompressorGate",
	"blk.N.attn_compressor_kv.weight":      "Layers[N].AttentionCompressorKV",
	"blk.N.attn_compressor_norm.weight":    "Layers[N].AttentionCompressorNorm",
	"blk.N.attn_gate.weight":               "Layers[N].AttentionOutputGate",
	"blk.N.attn_k.bias":                    "Layers[N].AttentionKBias",
	"blk.N.attn_k.scale":                   "Layers[N].AttentionKScale",
	"blk.N.attn_k.weight":                  "Layers[N].AttentionK",
	"blk.N.attn_k_b.weight":                "Layers[N].AttentionKB",
	"blk.N.attn_k_norm.bias":               "Layers[N].AttentionKNormBias",
	"blk.N.attn_k_norm.weight":             "Layers[N].AttentionKNorm",
	"blk.N.attn_kv.weight":                 "Layers[N].AttentionK",
	"blk.N.attn_kv_a_mqa.weight":           "Layers[N].AttentionKVAMQA",
	"blk.N.attn_kv_a_norm.weight":          "Layers[N].AttentionKVANorm",
	"blk.N.attn_kv_b.weight":               "Layers[N].AttentionKVB",
	"blk.N.attn_norm.bias":                 "Layers[N].AttentionNormBias",
	"blk.N.attn_norm.weight":               "Layers[N].AttentionNorm",
	"blk.N.attn_norm_2.bias":               "Layers[N].AttentionNorm2Bias",
	"blk.N.attn_norm_2.weight":             "Layers[N].AttentionNorm2",
	"blk.N.attn_output.bias":               "Layers[N].AttentionOutputBias",
	"blk.N.attn_output.scale":              "Layers[N].AttentionOutputScale",
	"blk.N.attn_output.weight":             "Layers[N].AttentionOutput",
	"blk.N.attn_output_a.weight":           "Layers[N].AttentionOutputA",
	"blk.N.attn_output_norm.bias":          "Layers[N].AttentionPostNormBias",
	"blk.N.attn_output_norm.weight":        "Layers[N].AttentionPostNorm",
	"blk.N.attn_post_norm.weight":          "Layers[N].FeedForwardNorm",
	"blk.N.attn_q.bias":                    "Layers[N].AttentionQBias",
	"blk.N.attn_q.scale":                   "Layers[N].AttentionQScale",
	"blk.N.attn_q.weight":                  "Layers[N].AttentionQ",
	"blk.N.attn_q_a.weight":                "Layers[N].AttentionQ",
	"blk.N.attn_q_a_norm.weight":           "Layers[N].AttentionQNorm",
	"blk.N.attn_q_b.weight":                "Layers[N].AttentionQB",
	"blk.N.attn_q_norm.bias":               "Layers[N].AttentionQNormBias",
	"blk.N.attn_q_norm.weight":             "Layers[N].AttentionQNorm",
	"blk.N.attn_qkv.bias":                  "Layers[N].AttentionQKVBias",
	"blk.N.attn_qkv.weight":                "Layers[N].AttentionQKV",
	"blk.N.attn_sinks.weight":              "Layers[N].AttentionSinks",
	"blk.N.attn_sub_norm.weight":           "Layers[N].AttentionSubNorm",
	"blk.N.attn_v.bias":                    "Layers[N].AttentionVBias",
	"blk.N.attn_v.scale":                   "Layers[N].AttentionVScale",
	"blk.N.attn_v.weight":                  "Layers[N].AttentionV",
	"blk.N.attn_v_b.weight":                "Layers[N].AttentionVB",
	"blk.N.channel_mix_key.weight":         "Layers[N].ChannelMixKey",
	"blk.N.channel_mix_lerp_k.weight":      "Layers[N].ChannelMixLerpK",
	"blk.N.channel_mix_lerp_r.weight":      "Layers[N].ChannelMixLerpR",
	"blk.N.channel_mix_receptance.weight":  "Layers[N].ChannelMixReceptance",
	"blk.N.channel_mix_value.weight":       "Layers[N].ChannelMixValue",
	"blk.N.exp_probs_b":                    "Layers[N].FeedForwardExpertBias",
	"blk.N.exp_probs_b.bias":               "Layers[N].FeedForwardExpertBias",
	"blk.N.ffn_act.scales":                 "Layers[N].FeedForwardActivationScale",
	"blk.N.ffn_down.bias":                  "Layers[N].FeedForwardDownBias",
	"blk.N.ffn_down.scale":                 "Layers[N].FeedForwardDownScale",
	"blk.N.ffn_down.weight":                "Layers[N].FeedForwardDown",
	"blk.N.ffn_down_chexps.weight":         "Layers[N].FeedForwardDownChunkExperts",
	"blk.N.ffn_down_exps.bias":             "Layers[N].FeedForwardDownBias",
	"blk.N.ffn_down_exps.scale":            "Layers[N].FeedForwardDownExpertsScale",
	"blk.N.ffn_down_exps.weight":           "Layers[N].FeedForwardDownExperts",
	"blk.N.ffn_down_shexp.weight":          "Layers[N].FeedForwardSharedDown",
	"blk.N.ffn_gate.bias":                  "Layers[N].FeedForwardGateBias",
	"blk.N.ffn_gate.scale":                 "Layers[N].FeedForwardGateScale",
	"blk.N.ffn_gate.weight":                "Layers[N].FeedForwardGate",
	"blk.N.ffn_gate_chexps.weight":         "Layers[N].FeedForwardGateChunkExperts",
	"blk.N.ffn_gate_exps.bias":             "Layers[N].FeedForwardGateBias",
	"blk.N.ffn_gate_exps.weight":           "Layers[N].FeedForwardGateExperts",
	"blk.N.ffn_gate_inp.bias":              "Layers[N].FeedForwardRouterBias",
	"blk.N.ffn_gate_inp.scale":             "Layers[N].FeedForwardRouterScale",
	"blk.N.ffn_gate_inp.weight":            "Layers[N].FeedForwardRouter",
	"blk.N.ffn_gate_inp_shexp.weight":      "Layers[N].FeedForwardSharedRouter",
	"blk.N.ffn_gate_shexp.weight":          "Layers[N].FeedForwardSharedGate",
	"blk.N.ffn_gate_tid2eid.weight":        "Layers[N].FeedForwardHashExperts",
	"blk.N.ffn_gate_up_exps.weight":        "Layers[N].FeedForwardGateUpExperts",
	"blk.N.ffn_latent_down.weight":         "Layers[N].FeedForwardLatentDown",
	"blk.N.ffn_latent_up.weight":           "Layers[N].FeedForwardLatentUp",
	"blk.N.ffn_norm":                       "Layers[N].FeedForwardNorm",
	"blk.N.ffn_norm.bias":                  "Layers[N].FeedForwardNormBias",
	"blk.N.ffn_norm.weight":                "Layers[N].FeedForwardNorm",
	"blk.N.ffn_norm_exps.weight":           "Layers[N].FeedForwardExpertNorm",
	"blk.N.ffn_sub_norm.weight":            "Layers[N].FeedForwardSubNorm",
	"blk.N.ffn_up.bias":                    "Layers[N].FeedForwardUpBias",
	"blk.N.ffn_up.scale":                   "Layers[N].FeedForwardUpScale",
	"blk.N.ffn_up.weight":                  "Layers[N].FeedForwardUp",
	"blk.N.ffn_up_chexps.weight":           "Layers[N].FeedForwardUpChunkExperts",
	"blk.N.ffn_up_exps.bias":               "Layers[N].FeedForwardUpBias",
	"blk.N.ffn_up_exps.weight":             "Layers[N].FeedForwardUpExperts",
	"blk.N.ffn_up_shexp.weight":            "Layers[N].FeedForwardSharedUp",
	"blk.N.hc_attn_base.weight":            "Layers[N].HyperAttentionBase",
	"blk.N.hc_attn_fn.weight":              "Layers[N].HyperAttentionFN",
	"blk.N.hc_attn_scale.weight":           "Layers[N].HyperAttentionScale",
	"blk.N.hc_ffn_base.weight":             "Layers[N].HyperFeedForwardBase",
	"blk.N.hc_ffn_fn.weight":               "Layers[N].HyperFeedForwardFN",
	"blk.N.hc_ffn_scale.weight":            "Layers[N].HyperFeedForwardScale",
	"blk.N.indexer.attn_k.weight":          "Layers[N].IndexerAttentionK",
	"blk.N.indexer.attn_q_b.weight":        "Layers[N].IndexerAttentionQB",
	"blk.N.indexer.k_norm.bias":            "Layers[N].IndexerKNormBias",
	"blk.N.indexer.k_norm.weight":          "Layers[N].IndexerKNorm",
	"blk.N.indexer.proj.weight":            "Layers[N].IndexerProjection",
	"blk.N.indexer_compressor_ape.weight":  "Layers[N].IndexerCompressorAPE",
	"blk.N.indexer_compressor_gate.weight": "Layers[N].IndexerCompressorGate",
	"blk.N.indexer_compressor_kv.weight":   "Layers[N].IndexerCompressorKV",
	"blk.N.indexer_compressor_norm.weight": "Layers[N].IndexerCompressorNorm",
	"blk.N.laurel_l.weight":                "Layers[N].LaurelLeft",
	"blk.N.laurel_post_norm.weight":        "Layers[N].LaurelPostNorm",
	"blk.N.laurel_r.weight":                "Layers[N].LaurelRight",
	"blk.N.layer_out_scale.weight":         "Layers[N].LayerOutputScale",
	"blk.N.layer_output_norm.bias":         "Layers[N].FeedForwardPostNormBias",
	"blk.N.layer_output_norm.weight":       "Layers[N].FeedForwardPostNorm",
	"blk.N.layer_output_scale.weight":      "Layers[N].LayerOutputScale",
	"blk.N.per_layer_inp_gate.weight":      "Layers[N].PerLayerInputGate",
	"blk.N.per_layer_post_norm.weight":     "Layers[N].PerLayerPostNorm",
	"blk.N.per_layer_proj.weight":          "Layers[N].PerLayerProjection",
	"blk.N.post_attention_norm.weight":     "Layers[N].AttentionPostNorm",
	"blk.N.post_ffw_norm.weight":           "Layers[N].FeedForwardPostNorm",
	"blk.N.post_ffw_norm_1.weight":         "Layers[N].FeedForwardPostNorm1",
	"blk.N.post_ffw_norm_2.weight":         "Layers[N].FeedForwardPostNorm2",
	"blk.N.pre_ffw_norm_2.weight":          "Layers[N].FeedForwardPreNorm2",
	"blk.N.rope_factors_long.weight":       "Layers[N].RopeFactors",
	"blk.N.rope_factors_short.weight":      "Layers[N].RopeFactors",
	"blk.N.rope_freqs.weight":              "Layers[N].RopeFactors",
	"blk.N.shortconv.conv.weight":          "Layers[N].ShortConvKernel",
	"blk.N.shortconv.in_proj.weight":       "Layers[N].ShortConvInput",
	"blk.N.shortconv.out_proj.weight":      "Layers[N].ShortConvOutput",
	"blk.N.ssm_a":                          "Layers[N].SSMA",
	"blk.N.ssm_alpha.weight":               "Layers[N].SSMAlpha",
	"blk.N.ssm_b_norm.weight":              "Layers[N].SSMBNorm",
	"blk.N.ssm_ba.weight":                  "Layers[N].SSMBetaAlpha",
	"blk.N.ssm_beta.weight":                "Layers[N].SSMBeta",
	"blk.N.ssm_c_norm.weight":              "Layers[N].SSMCNorm",
	"blk.N.ssm_conv1d.bias":                "Layers[N].SSMConv1DBias",
	"blk.N.ssm_conv1d.weight":              "Layers[N].SSMConv1D",
	"blk.N.ssm_conv1d_k.weight":            "Layers[N].SSMKeyConv",
	"blk.N.ssm_conv1d_q.weight":            "Layers[N].SSMQueryConv",
	"blk.N.ssm_conv1d_v.weight":            "Layers[N].SSMValueConv",
	"blk.N.ssm_d":                          "Layers[N].SSMD",
	"blk.N.ssm_dt.bias":                    "Layers[N].SSMTimeStep",
	"blk.N.ssm_dt.weight":                  "Layers[N].SSMTimeStepWeight",
	"blk.N.ssm_dt_norm.weight":             "Layers[N].SSMTimeStepNorm",
	"blk.N.ssm_f_a.weight":                 "Layers[N].SSMForgetA",
	"blk.N.ssm_f_b.weight":                 "Layers[N].SSMForgetB",
	"blk.N.ssm_g_a.weight":                 "Layers[N].SSMOutputGateA",
	"blk.N.ssm_g_b.weight":                 "Layers[N].SSMOutputGateB",
	"blk.N.ssm_in.weight":                  "Layers[N].SSMInput",
	"blk.N.ssm_norm.weight":                "Layers[N].SSMNorm",
	"blk.N.ssm_out.weight":                 "Layers[N].SSMOutput",
	"blk.N.ssm_x.weight":                   "Layers[N].SSMX",
	"blk.N.time_mix_a0.weight":             "Layers[N].TimeMixA0",
	"blk.N.time_mix_a1.weight":             "Layers[N].TimeMixA1",
	"blk.N.time_mix_a2.weight":             "Layers[N].TimeMixA2",
	"blk.N.time_mix_decay.weight":          "Layers[N].TimeMixDecay",
	"blk.N.time_mix_decay_w1.weight":       "Layers[N].TimeMixDecayW1",
	"blk.N.time_mix_decay_w2.weight":       "Layers[N].TimeMixDecayW2",
	"blk.N.time_mix_first.weight":          "Layers[N].TimeMixFirst",
	"blk.N.time_mix_g1.weight":             "Layers[N].TimeMixG1",
	"blk.N.time_mix_g2.weight":             "Layers[N].TimeMixG2",
	"blk.N.time_mix_gate.weight":           "Layers[N].TimeMixGate",
	"blk.N.time_mix_k_a.weight":            "Layers[N].TimeMixKA",
	"blk.N.time_mix_k_k.weight":            "Layers[N].TimeMixKK",
	"blk.N.time_mix_key.bias":              "Layers[N].AttentionKBias",
	"blk.N.time_mix_key.weight":            "Layers[N].TimeMixKey",
	"blk.N.time_mix_lerp_fused.weight":     "Layers[N].TimeMixLerpFused",
	"blk.N.time_mix_lerp_g.weight":         "Layers[N].TimeMixLerpG",
	"blk.N.time_mix_lerp_k.weight":         "Layers[N].TimeMixLerpK",
	"blk.N.time_mix_lerp_r.weight":         "Layers[N].TimeMixLerpR",
	"blk.N.time_mix_lerp_v.weight":         "Layers[N].TimeMixLerpV",
	"blk.N.time_mix_lerp_w.weight":         "Layers[N].TimeMixLerpW",
	"blk.N.time_mix_lerp_x.weight":         "Layers[N].TimeMixLerpX",
	"blk.N.time_mix_ln.bias":               "Layers[N].TimeMixLNBias",
	"blk.N.time_mix_ln.weight":             "Layers[N].TimeMixLN",
	"blk.N.time_mix_output.weight":         "Layers[N].TimeMixOutput",
	"blk.N.time_mix_r_k.weight":            "Layers[N].TimeMixRK",
	"blk.N.time_mix_receptance.bias":       "Layers[N].AttentionQBias",
	"blk.N.time_mix_receptance.weight":     "Layers[N].TimeMixReceptance",
	"blk.N.time_mix_v0.weight":             "Layers[N].TimeMixV0",
	"blk.N.time_mix_v1.weight":             "Layers[N].TimeMixV1",
	"blk.N.time_mix_v2.weight":             "Layers[N].TimeMixV2",
	"blk.N.time_mix_value.bias":            "Layers[N].AttentionVBias",
	"blk.N.time_mix_value.weight":          "Layers[N].TimeMixValue",
	"blk.N.time_mix_w0.weight":             "Layers[N].TimeMixW0",
	"blk.N.time_mix_w1.weight":             "Layers[N].TimeMixW1",
	"blk.N.time_mix_w2.weight":             "Layers[N].TimeMixW2",
	"blk.N.vis_attn_output.weight":         "Layers[N].VisualAttentionOutput",
	"blk.N.vis_attn_qkv.weight":            "Layers[N].VisualAttentionQKV",
	"blk.N.vis_down.weight":                "Layers[N].VisualFeedForwardDown",
	"blk.N.vis_gate.weight":                "Layers[N].VisualFeedForwardGate",
	"blk.N.vis_up.weight":                  "Layers[N].VisualFeedForwardUp",
	"blk.D.layer_output_norm.weight":       "LayerOutputNorm",
	"blk.D.nextn.eh_proj.weight":           "EHProjection",
	"blk.D.nextn.embed_tokens.weight":      "TokenEmbedding",
	"blk.D.nextn.enorm.weight":             "EmbeddingNorm",
	"blk.D.nextn.hnorm.weight":             "HiddenNorm",
	"blk.D.nextn.shared_head_head.weight":  "Output",
	"blk.D.nextn.shared_head_norm.weight":  "OutputNorm",
	"convnext.N.dw.bias":                   "AudioDecoder.ConvNext[N].DepthwiseBias",
	"convnext.N.dw.weight":                 "AudioDecoder.ConvNext[N].Depthwise",
	"convnext.N.gamma.weight":              "AudioDecoder.ConvNext[N].Gamma",
	"convnext.N.norm.bias":                 "AudioDecoder.ConvNext[N].NormBias",
	"convnext.N.norm.weight":               "AudioDecoder.ConvNext[N].Norm",
	"convnext.N.pw1.bias":                  "AudioDecoder.ConvNext[N].Pointwise1Bias",
	"convnext.N.pw1.weight":                "AudioDecoder.ConvNext[N].Pointwise1",
	"convnext.N.pw2.bias":                  "AudioDecoder.ConvNext[N].Pointwise2Bias",
	"convnext.N.pw2.weight":                "AudioDecoder.ConvNext[N].Pointwise2",
	"dec.blk.N.attn_k.weight":              "Layers[N].AttentionK",
	"dec.blk.N.attn_norm.weight":           "Layers[N].AttentionNorm",
	"dec.blk.N.attn_o.weight":              "Layers[N].AttentionOutput",
	"dec.blk.N.attn_q.weight":              "Layers[N].AttentionQ",
	"dec.blk.N.attn_v.weight":              "Layers[N].AttentionV",
	"dec.blk.N.cross_attn_k.weight":        "Layers[N].CrossAttentionK",
	"dec.blk.N.cross_attn_norm.weight":     "Layers[N].CrossAttentionNorm",
	"dec.blk.N.cross_attn_o.weight":        "Layers[N].CrossAttentionOutput",
	"dec.blk.N.cross_attn_q.weight":        "Layers[N].CrossAttentionQ",
	"dec.blk.N.cross_attn_v.weight":        "Layers[N].CrossAttentionV",
	"dec.blk.N.ffn_down.weight":            "Layers[N].FeedForwardDown",
	"dec.blk.N.ffn_norm.weight":            "Layers[N].FeedForwardNorm",
	"dec.blk.N.ffn_up.weight":              "Layers[N].FeedForwardUp",
	"enc.blk.N.attn_k.weight":              "EncoderLayers[N].AttentionK",
	"enc.blk.N.attn_norm.weight":           "EncoderLayers[N].AttentionNorm",
	"enc.blk.N.attn_o.weight":              "EncoderLayers[N].AttentionOutput",
	"enc.blk.N.attn_q.weight":              "EncoderLayers[N].AttentionQ",
	"enc.blk.N.attn_v.weight":              "EncoderLayers[N].AttentionV",
	"enc.blk.N.ffn_down.weight":            "EncoderLayers[N].FeedForwardDown",
	"enc.blk.N.ffn_norm.weight":            "EncoderLayers[N].FeedForwardNorm",
	"enc.blk.N.ffn_up.weight":              "EncoderLayers[N].FeedForwardUp",
	"posnet.N.attn_k.bias":                 "AudioDecoder.PosNet[N].AttentionKBias",
	"posnet.N.attn_k.weight":               "AudioDecoder.PosNet[N].AttentionK",
	"posnet.N.attn_norm.bias":              "AudioDecoder.PosNet[N].AttentionNormBias",
	"posnet.N.attn_norm.weight":            "AudioDecoder.PosNet[N].AttentionNorm",
	"posnet.N.attn_output.bias":            "AudioDecoder.PosNet[N].AttentionOutBias",
	"posnet.N.attn_output.weight":          "AudioDecoder.PosNet[N].AttentionOutput",
	"posnet.N.attn_q.bias":                 "AudioDecoder.PosNet[N].AttentionQBias",
	"posnet.N.attn_q.weight":               "AudioDecoder.PosNet[N].AttentionQ",
	"posnet.N.attn_v.bias":                 "AudioDecoder.PosNet[N].AttentionVBias",
	"posnet.N.attn_v.weight":               "AudioDecoder.PosNet[N].AttentionV",
	"posnet.N.conv1.bias":                  "AudioDecoder.PosNet[N].Conv1Bias",
	"posnet.N.conv1.weight":                "AudioDecoder.PosNet[N].Conv1",
	"posnet.N.conv2.bias":                  "AudioDecoder.PosNet[N].Conv2Bias",
	"posnet.N.conv2.weight":                "AudioDecoder.PosNet[N].Conv2",
	"posnet.N.norm1.bias":                  "AudioDecoder.PosNet[N].Norm1Bias",
	"posnet.N.norm1.weight":                "AudioDecoder.PosNet[N].Norm1",
	"posnet.N.norm2.bias":                  "AudioDecoder.PosNet[N].Norm2Bias",
	"posnet.N.norm2.weight":                "AudioDecoder.PosNet[N].Norm2",
}

// field is where weightFields has a tensor of the family read: by its name with the first number in it written N, and
// for a block the case drafts, as the draft's own tensor or its layer's.
func (c weightCase) field(name string) (string, bool) {
	parts := strings.Split(name, ".")
	for index, part := range parts[:len(parts)-1] {
		if part == "" || strings.Trim(part, "0123456789") != "" {
			continue
		}
		if draft, drafted := c.drafts[strings.Join(parts[:index+1], ".")]; drafted {
			rest := strings.Join(parts[index+1:], ".")
			if own, named := weightFields["blk.D."+rest]; named {
				return draft + "." + own, true
			}
			field, named := strings.CutPrefix(weightFields["blk.N."+rest], "Layers[N]")
			return draft + ".Layer" + field, named
		}
		numbered := slices.Clone(parts)
		numbered[index] = "N"
		field, named := weightFields[strings.Join(numbered, ".")]
		return strings.ReplaceAll(field, "[N]", "["+part+"]"), named
	}
	field, named := weightFields[name]
	return field, named
}

func (c weightCase) read(t *testing.T) {
	weights, err := readFixtureWeights(&gguf.File{Tensors: c.tensors}, c.spec)
	if c.fails != "" {
		if err == nil {
			t.Fatalf("the file was read, want it refused: %s", c.fails)
		}
		if !strings.Contains(err.Error(), c.fails) {
			t.Fatalf("the file was refused with %q, want an error naming %q", err, c.fails)
		}
		return
	}
	testcheck.NoError(t, err)
	layers, flagged := int(c.spec.BlockCount), []string{}
	for _, layer := range c.recurrent {
		flagged = append(flagged, fmt.Sprintf("Layers[%d].Recurrent", layer))
	}
	if c.sidecar {
		layers = 0
		for _, draft := range slices.Sorted(maps.Values(c.drafts)) {
			flagged = append(flagged, draft+".MTPOnly")
		}
	}
	if len(weights.Layers) != layers {
		t.Errorf("the catalogue holds %d layers, want %d", len(weights.Layers), layers)
	}
	catalogue := map[string][]catalogued{}
	found := catalogueTensors(reflect.ValueOf(weights), "", catalogue)
	for _, field := range found.empty {
		t.Errorf("%s is set and holds no tensor", field)
	}
	if !slices.Equal(found.flagged, flagged) {
		t.Errorf("the catalogue flags %v, want %v", found.flagged, flagged)
	}
	held := map[string]bool{}
	for _, tensor := range c.tensors {
		held[tensor.Name] = true
		var fields []string
		for _, entry := range catalogue[tensor.Name] {
			fields = append(fields, entry.field)
			if !reflect.DeepEqual(entry.tensor, tensor) {
				t.Errorf("%s is catalogued in %s as %+v, and the file holds %+v", tensor.Name, entry.field, entry.tensor, tensor)
			}
		}
		at := strings.Join(fields, ",")
		if slices.Contains(c.unread, tensor.Name) {
			if at != "" {
				t.Errorf("%s is read into %q, and the case names it unread", tensor.Name, at)
			}
			continue
		}
		place, named := c.field(tensor.Name)
		if own, departs := c.lands[tensor.Name]; departs {
			if named && own == place {
				t.Errorf("the case names the place of %s, which is where weightFields has it", tensor.Name)
			}
			place, named = own, true
		}
		switch {
		case named && at != place:
			t.Errorf("%s is read into %q, want %q", tensor.Name, at, place)
		case !named && at == "":
			t.Errorf("%s is not read, and the case does not name it unread", tensor.Name)
		case !named:
			t.Errorf("%s is read into %q, a place neither the case's lands names nor weightFields, where a draft's tensor is named for a block in the case's drafts", tensor.Name, at)
		}
	}
	for _, name := range slices.Concat(slices.Sorted(maps.Keys(c.lands)), c.unread) {
		if !held[name] {
			t.Errorf("the case names %s, which its file does not hold", name)
		}
	}
	for block := range c.drafts {
		if !slices.ContainsFunc(c.tensors, func(tensor gguf.TensorInfo) bool { return strings.HasPrefix(tensor.Name, block+".") }) {
			t.Errorf("the case drafts %s, of which its file holds no tensor", block)
		}
	}
	for name, entries := range catalogue {
		if !held[name] {
			t.Errorf("the catalogue holds %q in %s, which the file does not hold", name, entries[0].field)
		}
	}
	for _, name := range c.refuses {
		if !held[name] {
			t.Fatalf("the case refuses a file without %s, which its file does not hold", name)
		}
		if _, err := readFixtureWeights(&gguf.File{Tensors: withoutTensors(c.tensors, name)}, c.spec); err == nil {
			t.Errorf("a file without %s was read, want it refused", name)
		}
	}
}

// catalogued is one field of a catalogue and the tensor it holds.
type catalogued struct {
	field  string
	tensor gguf.TensorInfo
}

// catalogueFound is what a walk of a catalogue found beside its tensors: how many it holds, the true flags in it, and
// what is set and holds no tensor.
type catalogueFound struct {
	tensors        int
	flagged, empty []string
}

// catalogueTensors lists into the fields of a catalogue that hold each tensor name, in field order. A tensor without a
// name is set and empty where anything of it is set, a struct behind a pointer or in a list where it holds no tensor,
// the layers excepted, which a family may leave bare.
func catalogueTensors(value reflect.Value, path string, into map[string][]catalogued) (found catalogueFound) {
	bare := func(inner catalogueFound) bool { return inner.tensors == 0 && len(inner.empty) == 0 }
	switch value.Kind() {
	case reflect.Bool:
		if value.Bool() {
			found.flagged = []string{path}
		}
	case reflect.Pointer:
		if value.IsNil() {
			return found
		}
		if found = catalogueTensors(value.Elem(), path, into); bare(found) {
			found.empty = []string{path}
		}
	case reflect.Struct:
		if tensor, ok := value.Interface().(gguf.TensorInfo); ok {
			switch {
			case tensor.Name != "":
				into[tensor.Name] = append(into[tensor.Name], catalogued{field: path, tensor: tensor})
				found.tensors = 1
			case !value.IsZero():
				found.empty = []string{path}
			}
			return found
		}
		for index := range value.NumField() {
			if field := value.Type().Field(index); field.IsExported() {
				inner := catalogueTensors(value.Field(index), strings.TrimPrefix(path+"."+field.Name, "."), into)
				found = catalogueFound{found.tensors + inner.tensors, append(found.flagged, inner.flagged...), append(found.empty, inner.empty...)}
			}
		}
	case reflect.Slice, reflect.Array:
		for index := range value.Len() {
			element := fmt.Sprintf("%s[%d]", path, index)
			inner := catalogueTensors(value.Index(index), element, into)
			if bare(inner) && value.Index(index).Kind() == reflect.Struct && path != "Layers" {
				inner.empty = []string{element}
			}
			found = catalogueFound{found.tensors + inner.tensors, append(found.flagged, inner.flagged...), append(found.empty, inner.empty...)}
		}
	}
	return found
}

// denseWeightSpec is the one-block dense spec several families' cases share but for the width of the feed-forward.
func denseWeightSpec(architecture string, feedForward uint32) Spec {
	return Spec{CommonSpec: CommonSpec{Architecture: architecture, BlockCount: 1, EmbeddingLength: 8,
		FeedForwardLength: feedForward, VocabularySize: 32},
		AttentionSpec: AttentionSpec{HeadCount: 2, HeadCountKV: 1, KeyLength: 4, ValueLength: 4}}
}
