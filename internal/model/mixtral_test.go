package model

import (
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
)

func TestMixtralMetadataCatalogAndGraph(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama",
		".block_count", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 4,
		".expert_used_count", 2,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".vocab_size", 32,
	)}
	spec := testcheck.Must(ReadSpec(file))(t)
	if spec.ExpertFeedForward != 12 || spec.ExpertCount != 4 || spec.ExpertUsedCount != 2 {
		t.Fatalf("unexpected Mixtral spec: %+v", spec)
	}
	file.Tensors = tensorInfos(
		"token_embd.weight", 8, 32, "output_norm.weight", 8,
		"blk.0.attn_norm.weight", 8, "blk.0.attn_q.weight", 8, 8,
		"blk.0.attn_k.weight", 8, 4, "blk.0.attn_v.weight", 8, 4,
		"blk.0.attn_output.weight", 8, 8, "blk.0.ffn_norm.weight", 8,
		"blk.0.ffn_gate_inp.weight", 8, 4, "blk.0.ffn_gate_exps.weight", 8, 12, 4,
		"blk.0.ffn_up_exps.weight", 8, 12, 4, "blk.0.ffn_down_exps.weight", 12, 8, 4,
	)
	weights := testcheck.Must(readFixtureWeights(file, spec))(t)
	if weights.Layers[0].FeedForwardRouter == nil {
		t.Fatal("Mixtral expert catalog was not loaded")
	}
	b := tensor.NewBuilder()
	input := floatInput(b, "input", 8, 2)
	graphWeights := denseBlockInputs(b, spec)
	graphWeights.FeedForwardGate = nil
	graphWeights.FeedForwardUp = nil
	graphWeights.FeedForwardDown = nil
	graphWeights.FeedForwardRouter = floatInput(b, "router", 8, 4)
	graphWeights.FeedForwardGateExperts = floatInput(b, "gate_exps", 8, 12, 4)
	graphWeights.FeedForwardUpExperts = floatInput(b, "up_exps", 8, 12, 4)
	graphWeights.FeedForwardDownExperts = floatInput(b, "down_exps", 12, 8, 4)
	output := testcheck.Must(buildFixtureDenseBlock(b, input, spec, graphWeights, []uint32{0, 1}))(t)
	nodes, _ := tensor.Topological(output)
	for _, node := range nodes {
		if node.Op == tensor.OpMoE && node.Attrs.(tensor.MoEAttributes).NormalizeTopKProb {
			return
		}
	}
	t.Fatal("Mixtral graph lacks normalized routed experts")
}

func TestMixtralRejectsInvalidExpertMetadata(t *testing.T) {
	file := &gguf.File{Metadata: archMetadata("llama",
		".block_count", 1,
		".context_length", 4096,
		".embedding_length", 8,
		".feed_forward_length", 12,
		".expert_count", 2,
		".expert_used_count", 3,
		".attention.head_count", 2,
		".attention.head_count_kv", 1,
		".rope.freq_base", float32(10000),
		".attention.layer_norm_rms_epsilon", 1e-6,
		".vocab_size", 32,
	)}
	if _, err := ReadSpec(file); err == nil {
		t.Fatal("invalid Mixtral expert metadata was accepted")
	}
}
