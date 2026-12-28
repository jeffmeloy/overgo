package gguftest

import (
	"fmt"

	"overgo/internal/gguf"
)

// LoopFixture models an input DeltaProduct, a three-layer loop with all
// three operators and a feed-forward output layer.
func LoopFixture() *gguf.File {
	file := &gguf.File{Metadata: Entries("dory2",
		".block_count", 5, ".context_length", 16, ".embedding_length", 4, ".vocab_size", 8,
		".feed_forward_length", 6, ".attention.head_count", 2, ".attention.head_count_kv", 1,
		".attention.key_length", 2, ".attention.value_length", 2, ".attention.layer_norm_rms_epsilon", 1e-5,
		".ssm.conv_kernel", 3, ".ssm.inner_size", 4, ".ssm.state_size", 2,
		".ssm.time_step_rank", 4, ".ssm.group_count", 2, ".ssm.householder_count", 3,
		".input_layer_count", 1, ".recurrent_layer_count", 3, ".output_layer_count", 1,
		".num_loops", 4, ".layer_pattern", "M-*M-", ".recurrent_kv_cache_mode", "per_loop",
		".loop_conditioning.hidden_size", 2, ".loop_conditioning.max_loops", 4,
		".loop_adapter_rank", 1, ".loop_input_mixing", true,
	)}
	add := func(name string, dims ...uint64) {
		info, err := gguf.NewTensorInfo(name, gguf.DTypeF32, dims)
		if err != nil {
			panic(err)
		}
		file.Tensors = append(file.Tensors, info)
	}
	add("token_embd.weight", 4, 8)
	add("output_norm.weight", 4)
	add("state_alpha.weight", 4)
	add("loop_entry_norm.weight", 4)
	linear := func(name string, in, out uint64) {
		add(name+".weight", in, out)
		add(name+".bias", out)
	}
	linear("loop_cond_up", 4, 2)
	linear("loop_cond_down", 2, 2)
	linear("state_update", 4, 4)
	for _, name := range []string{"loop_entry_gamma", "loop_entry_beta", "loop_input_mix", "loop_exit_gate"} {
		linear(name, 2, 4)
	}
	for i, kind := range "M-*M-" {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_norm.weight", 4)
		if i > 0 {
			for _, name := range []string{"loop_gamma", "loop_beta", "loop_gate"} {
				linear(p+name, 2, 4)
			}
			linear(p+"loop_adapter_gate", 2, 1)
			add(p+"loop_adapter_down.weight", 4, 1)
			add(p+"loop_adapter_up.weight", 1, 4)
		}
		switch kind {
		case 'M':
			add(p+"attn_q.weight", 4, 4)
			add(p+"attn_k.weight", 4, 12)
			add(p+"attn_v.weight", 4, 12)
			add(p+"attn_gate.weight", 4, 4)
			add(p+"ssm_alpha.weight", 4, 4)
			add(p+"ssm_beta.weight", 4, 12)
			add(p+"ssm_conv1d.weight", 3, 28)
			add(p+"ssm_dt.bias", 4)
			add(p+"ssm_a", 4)
			add(p+"ssm_norm.weight", 4)
			add(p+"ssm_out.weight", 4, 4)
		case '*':
			add(p+"attn_q.weight", 4, 4)
			add(p+"attn_k.weight", 4, 2)
			add(p+"attn_v.weight", 4, 2)
			add(p+"attn_output.weight", 4, 4)
		case '-':
			add(p+"ffn_up.weight", 4, 6)
			add(p+"ffn_down.weight", 6, 4)
		}
	}
	return file
}
