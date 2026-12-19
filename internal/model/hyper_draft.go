package model

import (
	"errors"
	"fmt"
	"reflect"

	"overgo/internal/gguf"
	"overgo/internal/tensor"
)

// hyperDraftArchitecture names a draft file that attaches a multi-token-prediction layer to a hyper-connection trunk: Qwen3.8-Flash-Next's mtp.* block, in its checkpoint's tensor names.
const hyperDraftArchitecture = "qwen4exp-mtp"

// HyperDraftVocabulary names a draft file's vocabulary subset: the token ids, int32s, whose rows of the trunk's head
// the draft's head reads (Strata's rt/draft_vocab.bin); a file without it reads the whole head.
const HyperDraftVocabulary = "mtp.draft_vocab"

// DescribesHyperDraft reports whether a GGUF file declares a draft layer for a hyper-connection trunk.
func DescribesHyperDraft(file *gguf.File) bool {
	value, ok := file.MetadataValue("general.architecture")
	return ok && value.Data == hyperDraftArchitecture
}

// HyperDraftWeights holds an attached or embedded hyper-connection draft layer.
//   - Layer has the shape of one of the trunk's attention layers: gated attention, both hyper-connection mixes, and routed experts in one gate-and-up bank
//   - the layer's input fuses the next token's embedding (EmbeddingNorm, EmbeddingProjection) with the trunk's residual streams (HiddenNorm over all streams at once, then HiddenProjection on each)
//   - Mixer mixes the layer's streams for the trunk's head
//   - an embedded layer stores both projections in EmbeddingProjection, embedding first, with the unit offset folded into its norms. An attached layer stores separate projections and needs the unit offset added.
type HyperDraftWeights struct {
	Layer                                 LayerWeights
	EmbeddingNorm, HiddenNorm             gguf.TensorInfo
	EmbeddingProjection, HiddenProjection gguf.TensorInfo
	MixerNorm, MixerDown, MixerUp         gguf.TensorInfo
}

// BindHyperDraftWeights binds a draft file's tensors to the trunk the spec describes, checking each shape against the trunk's.
func BindHyperDraftWeights(file *gguf.File, spec Spec) (HyperDraftWeights, error) {
	if value, ok := file.MetadataValue("general.architecture"); !ok || value.Data != hyperDraftArchitecture {
		return HyperDraftWeights{}, fmt.Errorf("draft file is not a %s file", hyperDraftArchitecture)
	}
	if spec.HyperConnectionCount < tensor.PairedExtent || spec.HyperConnectionRank == 0 || spec.ExpertCount == 0 {
		return HyperDraftWeights{}, fmt.Errorf("a %s draft needs a hyper-connection trunk with routed experts", hyperDraftArchitecture)
	}
	catalog, err := newWeightCatalog(file)
	if err != nil {
		return HyperDraftWeights{}, err
	}
	width, head := uint64(spec.EmbeddingLength), uint64(spec.KeyLength)
	streams, rank := uint64(spec.HyperConnectionCount), uint64(spec.HyperConnectionRank)
	wide := width * streams
	heads, keyHeads := uint64(spec.HeadCount), uint64(spec.HeadCountKV)
	experts, expert, shared := uint64(spec.ExpertCount), uint64(spec.ExpertFeedForward), uint64(spec.SharedExpertFF)
	var draft HyperDraftWeights
	layer := &draft.Layer
	if err := bindTensorProgram(catalog, "mtp.", []tensorBinding{
		requiredTensor("pre_fc_norm_embedding.weight", &draft.EmbeddingNorm, width),
		requiredTensor("pre_fc_norm_hidden.weight", &draft.HiddenNorm, wide),
		requiredTensor("fc_embedding.weight", &draft.EmbeddingProjection, width, width),
		requiredTensor("fc_hidden.weight", &draft.HiddenProjection, width, width),
		requiredTensor("hyper_connection_mixer.hc_norm.weight", &draft.MixerNorm, wide),
		requiredTensor("hyper_connection_mixer.input_mix_weight_down.weight", &draft.MixerDown, wide, rank),
		requiredTensor("hyper_connection_mixer.input_mix_weight_up.weight", &draft.MixerUp, rank, wide),
	}); err != nil {
		return HyperDraftWeights{}, err
	}
	if err := bindTensorProgram(catalog, "mtp.layers.0.", []tensorBinding{
		requiredTensorPointer("self_attn.q_proj.weight", &layer.AttentionQ, width, tensor.PairedExtent*heads*head),
		requiredTensorPointer("self_attn.k_proj.weight", &layer.AttentionK, width, keyHeads*head),
		requiredTensorPointer("self_attn.v_proj.weight", &layer.AttentionV, width, keyHeads*uint64(spec.ValueLength)),
		requiredTensorPointer("self_attn.o_proj.weight", &layer.AttentionOutput, heads*uint64(spec.ValueLength), width),
		requiredTensorPointer("self_attn.q_norm.weight", &layer.AttentionQNorm, head),
		requiredTensorPointer("self_attn.k_norm.weight", &layer.AttentionKNorm, head),
		requiredTensorPointer("attn_hyper_connection.hc_norm.weight", &layer.HyperAttentionNorm, wide),
		requiredTensorPointer("attn_hyper_connection.input_mix_weight_down.weight", &layer.HyperAttentionDown, wide, rank),
		requiredTensorPointer("attn_hyper_connection.input_mix_weight_up.weight", &layer.HyperAttentionUp, rank, wide),
		requiredTensorPointer("attn_hyper_connection.block_inject_weight.weight", &layer.HyperAttentionInject, wide, streams),
		requiredTensorPointer("mlp_hyper_connection.hc_norm.weight", &layer.HyperFeedForwardNorm, wide),
		requiredTensorPointer("mlp_hyper_connection.input_mix_weight_down.weight", &layer.HyperFeedForwardDown, wide, rank),
		requiredTensorPointer("mlp_hyper_connection.input_mix_weight_up.weight", &layer.HyperFeedForwardUp, rank, wide),
		requiredTensorPointer("mlp_hyper_connection.block_inject_weight.weight", &layer.HyperFeedForwardInject, wide, streams),
		requiredTensorPointer("mlp.gate.weight", &layer.FeedForwardRouter, width, experts),
		requiredTensorPointer("mlp.experts.gate_up_proj", &layer.FeedForwardGateUpExperts, width, tensor.PairedExtent*expert, experts),
		requiredTensorPointer("mlp.experts.down_proj", &layer.FeedForwardDownExperts, expert, width, experts),
		requiredTensorPointerShapes("mlp.shared_expert_gate.weight", &layer.FeedForwardSharedRouter, []uint64{width}, []uint64{width, tensor.SingletonExtent}),
		requiredTensorPointer("mlp.shared_expert.gate_proj.weight", &layer.FeedForwardSharedGate, width, shared),
		requiredTensorPointer("mlp.shared_expert.up_proj.weight", &layer.FeedForwardSharedUp, width, shared),
		requiredTensorPointer("mlp.shared_expert.down_proj.weight", &layer.FeedForwardSharedDown, shared, width),
	}); err != nil {
		return HyperDraftWeights{}, err
	}
	return draft, nil
}

// EmbeddedHyperDraft binds a trunk's own draft block without adding it
// to ordinary inference or opening a separate file.
func (p ModelPlan) EmbeddedHyperDraft(trunk *gguf.File) (HyperDraftWeights, error) {
	catalog, err := newWeightCatalog(trunk)
	if err != nil {
		return HyperDraftWeights{}, err
	}
	return bindEmbeddedHyperDraft(catalog, p.spec)
}

// Tensors lists every tensor the draft layer reads.
func (w *HyperDraftWeights) Tensors() []gguf.TensorInfo {
	var result []gguf.TensorInfo
	collectTensorInfos(reflect.ValueOf(*w), make(map[string]struct{}), &result)
	return result
}

// HyperDraftProgram is the program of an attached hyper-connection draft layer: the trunk's last attention layer at index BlockCount, attending densely over the draft's own keys.
//   - its head mix is the trunk's last layer's alone, so the layer leaves its streams unmixed.
func (p ModelPlan) HyperDraftProgram() (CompiledLayerProgram, error) {
	if p.spec.HyperConnectionCount < tensor.PairedExtent {
		return CompiledLayerProgram{}, errors.New("model plan has no hyper-connection trunk to draft for")
	}
	block, err := lastHyperAttention(uint32(len(p.layers)), func(i uint32) bool { return p.layers[i].Recurrent })
	if err != nil {
		return CompiledLayerProgram{}, err
	}
	plan := p.layers[block]
	plan.Layer, plan.AttentionGraph.BlockSize = p.spec.BlockCount, 0
	return CompiledLayerProgram{spec: p.spec, plan: plan}, nil
}

// lastHyperAttention selects the same trunk geometry for binding and
// execution. Draft blocks have no entry in the trunk's sparse schedule.
func lastHyperAttention(count uint32, recurrent func(uint32) bool) (uint32, error) {
	for count > 0 {
		count--
		if !recurrent(count) {
			return count, nil
		}
	}
	return 0, errors.New("model plan has no attention layer to draft with")
}

// BuildHyperDraftInput fuses each cell's next token's embedding, [embedding, cells], with the trunk's residual streams, [embedding*streams, cells], into the draft layer's streams, [embedding, streams, cells].
// A nil hidden projection means the embedding projection holds both
// inputs in each row, with the embedding first.
func BuildHyperDraftInput(
	builder *tensor.Builder,
	spec Spec,
	embedding, streams, embeddingNorm, hiddenNorm, embeddingProjection, hiddenProjection *tensor.Tensor,
) (*tensor.Tensor, error) {
	if err := (graphWeights{embedding, streams, embeddingNorm, hiddenNorm, embeddingProjection}).validate("hyper-connection draft input"); err != nil {
		return nil, err
	}
	width, count, tokens := uint64(spec.EmbeddingLength), uint64(spec.HyperConnectionCount), embedding.Shape.Dims[embedding.Shape.Rank-tensor.SingletonExtent]
	token := builder.WeightedRMSNorm(embedding, embeddingNorm, spec.RMSNormEpsilon)
	normalized := builder.WeightedRMSNorm(builder.Reshape(streams, width*count, tokens), hiddenNorm, spec.RMSNormEpsilon)
	residual := builder.Reshape(normalized, width, count*tokens)
	if hiddenProjection == nil {
		repeated := builder.Reshape(repeatHyperStreams(builder, token, spec.HyperConnectionCount), width, count*tokens)
		joint := builder.Concat(repeated, residual, 0)
		output := builder.Reshape(builder.MulMat(embeddingProjection, joint), width, count, tokens)
		return output, builder.Err()
	}
	fused := builder.MulMat(embeddingProjection, token)
	hidden := builder.MulMat(hiddenProjection, residual)
	output := builder.Add(builder.Reshape(hidden, width, count, tokens), repeatHyperStreams(builder, fused, spec.HyperConnectionCount))
	return output, builder.Err()
}

// BuildHyperDraftHeadInput mixes the draft layer's streams, [embedding, streams, 1], into the trunk head's input, [embedding, 1].
func BuildHyperDraftHeadInput(builder *tensor.Builder, spec Spec, streams, norm, down, up *tensor.Tensor) (*tensor.Tensor, error) {
	mixed, _, err := buildGatedHyperMix(builder, streams, norm, down, up, nil, spec)
	return mixed, err
}
