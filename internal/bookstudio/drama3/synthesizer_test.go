package drama3

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"

	"overgo/internal/gguf"
)

func TestSynthesizerEndToEndWithDualCodebookFeedback(t *testing.T) {
	dir := t.TempDir()
	mmPath := filepath.Join(dir, "mmproj-synth-mini.gguf")

	dim, ffn, vocab := uint64(4), uint64(8), uint64(16)
	var tensors []gguf.TensorData
	tensors = append(tensors, f32Tensor("a.gen.code.head.weight", []uint64{dim, vocab, 9}, 0.04))
	for l := 0; l < 13; l++ {
		p := fmt.Sprintf("a.gen.code.blk.%d.", l)
		tensors = append(tensors,
			f32Tensor(p+"embd.weight", []uint64{dim, vocab}, 0.02),
			f32Tensor(p+"enorm.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"hnorm.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"eh_proj.weight", []uint64{2 * dim, dim}, 0.03),
			f32Tensor(p+"ln1.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"attn_q.weight", []uint64{dim, 4}, 0.02),
			f32Tensor(p+"attn_gate.weight", []uint64{dim, 4}, 0.1),
			f32Tensor(p+"attn_k.weight", []uint64{dim, 2}, 0.02),
			f32Tensor(p+"attn_v.weight", []uint64{dim, 2}, 0.02),
			f32Tensor(p+"attn_q_norm.weight", []uint64{2}, 0.0),
			f32Tensor(p+"attn_k_norm.weight", []uint64{2}, 0.0),
			f32Tensor(p+"attn_out.weight", []uint64{4, dim}, 0.02),
			f32Tensor(p+"ln2.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"ffn_gate.weight", []uint64{dim, ffn}, 0.02),
			f32Tensor(p+"ffn_up.weight", []uint64{dim, ffn}, 0.02),
			f32Tensor(p+"ffn_down.weight", []uint64{ffn, dim}, 0.02),
			f32Tensor(p+"out_norm.weight", []uint64{dim}, 0.0),
		)
	}
	vDim := uint64(4)
	tensors = append(tensors,
		f32Tensor("a.gen.wav.quant.first.codebook.weight", []uint64{vDim, vocab}, 0.08),
		f32Tensor("a.gen.wav.quant.rest.codebook.weight", []uint64{vDim, vocab, 9}, 0.04),
		f32Tensor("a.gen.wav.dac.entry.weight", []uint64{3, vDim, 4}, 0.05),
		f32Tensor("a.gen.wav.dac.entry.bias", []uint64{4}, 0.0),
		f32Tensor("a.gen.wav.dac.blk.0.snake.alpha", []uint64{4}, 0.0),
		f32Tensor("a.gen.wav.dac.blk.0.snake.beta", []uint64{4}, 0.0),
		f32Tensor("a.gen.wav.dac.blk.0.conv.weight", []uint64{4, 2, 4}, 0.05),
		f32Tensor("a.gen.wav.dac.blk.0.conv.bias", []uint64{2}, 0.0),
		f32Tensor("a.gen.wav.dac.post_snake.alpha", []uint64{2}, 0.0),
		f32Tensor("a.gen.wav.dac.post_snake.beta", []uint64{2}, 0.0),
		f32Tensor("a.gen.wav.dac.post_conv.weight", []uint64{3, 2, 1}, 0.05),
		f32Tensor("a.gen.wav.dac.post_conv.bias", []uint64{1}, 0.0),
	)
	if err := gguf.WriteFileExclusive(mmPath, []gguf.Metadata{
		{Key: "general.architecture", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "clip"}},
		{Key: "clip.gen.audio.projector_type", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "drama3_gen"}},
		{Key: "clip.gen.audio.block_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(13)}},
		{Key: "clip.gen.audio.attention.head_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(2)}},
		{Key: "clip.gen.audio.attention.head_count_kv", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(1)}},
		{Key: "clip.gen.audio.feed_forward_length", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(ffn)}},
	}, tensors, gguf.WriteOptions{}); err != nil {
		t.Fatalf("WriteFileExclusive: %v", err)
	}

	synth := NewSynthesizer(mmPath, ProsodyBackboneDriver{})
	res, err := synth.SynthesizeTurns(context.Background(), []SpeakerTurn{
		{SpeakerSlot: 0, SpeakerName: "Mr. White", Direction: "tense", Text: "Hark at the wind!"},
		{SpeakerSlot: 1, SpeakerName: "Sergeant-Major Morris", Direction: "whispering", Text: "Better let it burn."},
	}, 3)
	if err != nil {
		t.Fatalf("SynthesizeTurns: %v", err)
	}
	if res.Frames != 3 || res.SampleRate != SampleRateHz || len(res.WAVBytes) <= 44 {
		t.Fatalf("unexpected synthesis result: frames=%d sr=%d wav=%d", res.Frames, res.SampleRate, len(res.WAVBytes))
	}
	if got := ParseSemanticTokenIDs([]int{100, SemanticTokenStart + 7, SemanticTokenStart + 42, 248046, SemanticTokenStart + 99}); len(got) != 2 || got[0] != 7 || got[1] != 42 {
		t.Fatalf("ParseSemanticTokenIDs = %v, want [7 42]", got)
	}
}
