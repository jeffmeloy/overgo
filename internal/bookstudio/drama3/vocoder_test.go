package drama3

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/gguf"
)

func f32Tensor(name string, dims []uint64, val float32) gguf.TensorData {
	n := uint64(1)
	for _, d := range dims {
		n *= d
	}
	buf := make([]byte, n*4)
	bits := math.Float32bits(val)
	for i := uint64(0); i < n; i++ {
		binary.LittleEndian.PutUint32(buf[i*4:], bits)
	}
	return gguf.TensorData{
		Name:  name,
		Shape: dims,
		Type:  gguf.DTypeF32,
		Data:  bytes.NewReader(buf),
	}
}

// TestLoadMMProjAndSynthesizeEndToEnd builds a miniature synthetic Drama 3 mmproj GGUF
// matching the exact tensor naming & dimensions of LattifAI/Drama-3-GGUF (13-layer Codebook-MTP
// + 10-codebook RVQ + LayerScale pre-transformer + 2x2 ConvNeXt upsampler + 4-stage 8x8x4x2 DAC),
// loads it via Overgo's native gguf + quant packages, steps 2 audio frames through the causal MTP
// decoder, decodes to 44.1 kHz PCM (exact 2048 samples/frame!), and encodes a valid RIFF WAV.
func TestLoadMMProjAndSynthesizeEndToEnd(t *testing.T) {
	dir := t.TempDir()
	mmPath := filepath.Join(dir, "mmproj-drama3-mini.gguf")

	dim := uint64(4)
	ffn := uint64(8)
	vocab := uint64(8)
	headDim := uint64(2)
	qDim := uint64(4)  // 2 heads * 2
	kvDim := uint64(2) // 1 kv head * 2

	var tensors []gguf.TensorData
	// Codebook-MTP: 13 layers (4 shared + 9 acoustic codebook heads)
	tensors = append(tensors, f32Tensor("a.gen.code.head.weight", []uint64{dim, vocab, 9}, 0.05))
	for l := 0; l < 13; l++ {
		p := fmt.Sprintf("a.gen.code.blk.%d.", l)
		tensors = append(tensors,
			f32Tensor(p+"embd.weight", []uint64{dim, vocab}, 0.02),
			f32Tensor(p+"enorm.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"hnorm.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"eh_proj.weight", []uint64{2 * dim, dim}, 0.03),
			f32Tensor(p+"ln1.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"attn_q.weight", []uint64{dim, qDim}, 0.02),
			f32Tensor(p+"attn_gate.weight", []uint64{dim, qDim}, 0.1),
			f32Tensor(p+"attn_k.weight", []uint64{dim, kvDim}, 0.02),
			f32Tensor(p+"attn_v.weight", []uint64{dim, kvDim}, 0.02),
			f32Tensor(p+"attn_q_norm.weight", []uint64{headDim}, 0.0),
			f32Tensor(p+"attn_k_norm.weight", []uint64{headDim}, 0.0),
			f32Tensor(p+"attn_out.weight", []uint64{qDim, dim}, 0.02),
			f32Tensor(p+"ln2.weight", []uint64{dim}, 0.0),
			f32Tensor(p+"ffn_gate.weight", []uint64{dim, ffn}, 0.02),
			f32Tensor(p+"ffn_up.weight", []uint64{dim, ffn}, 0.02),
			f32Tensor(p+"ffn_down.weight", []uint64{ffn, dim}, 0.02),
			f32Tensor(p+"out_norm.weight", []uint64{dim}, 0.0),
		)
	}

	// ModifiedDAC Vocoder (dim=4 -> entry=8 -> stages 8->4->2->2->2 with strides 8,8,4,2 and 2x2 up = 2048x!)
	vDim := uint64(4)
	vFFN := uint64(8)
	tensors = append(tensors,
		f32Tensor("a.gen.wav.quant.first.codebook.weight", []uint64{vDim, vocab}, 0.1),
		f32Tensor("a.gen.wav.quant.rest.codebook.weight", []uint64{vDim, vocab, 9}, 0.05),
	)
	// 1 pre-transformer block
	tp := "a.gen.wav.tfm.blk.0."
	tensors = append(tensors,
		f32Tensor(tp+"ln1.weight", []uint64{vDim}, 1.0),
		f32Tensor(tp+"ls1.weight", []uint64{vDim}, 0.5),
		f32Tensor(tp+"attn_q.weight", []uint64{vDim, vDim}, 0.05),
		f32Tensor(tp+"attn_k.weight", []uint64{vDim, vDim}, 0.05),
		f32Tensor(tp+"attn_v.weight", []uint64{vDim, vDim}, 0.05),
		f32Tensor(tp+"attn_out.weight", []uint64{vDim, vDim}, 0.05),
		f32Tensor(tp+"ln2.weight", []uint64{vDim}, 1.0),
		f32Tensor(tp+"ls2.weight", []uint64{vDim}, 0.5),
		f32Tensor(tp+"ffn_gate.weight", []uint64{vDim, vFFN}, 0.05),
		f32Tensor(tp+"ffn_up.weight", []uint64{vDim, vFFN}, 0.05),
		f32Tensor(tp+"ffn_down.weight", []uint64{vFFN, vDim}, 0.05),
	)
	// 2x ConvNeXt upsamplers (stride 2 each => 4x)
	for i := 0; i < 2; i++ {
		up := fmt.Sprintf("a.gen.wav.up.blk.%d.", i)
		tensors = append(tensors,
			f32Tensor(up+"conv.weight", []uint64{2, vDim, vDim}, 0.1),
			f32Tensor(up+"conv.bias", []uint64{vDim}, 0.0),
			f32Tensor(up+"dwconv.weight", []uint64{3, 1, vDim}, 0.1),
			f32Tensor(up+"dwconv.bias", []uint64{vDim}, 0.0),
			f32Tensor(up+"norm.weight", []uint64{vDim}, 1.0),
			f32Tensor(up+"norm.bias", []uint64{vDim}, 0.0),
			f32Tensor(up+"pw1.weight", []uint64{vDim, vFFN}, 0.05),
			f32Tensor(up+"pw1.bias", []uint64{vFFN}, 0.0),
			f32Tensor(up+"pw2.weight", []uint64{vFFN, vDim}, 0.05),
			f32Tensor(up+"pw2.bias", []uint64{vDim}, 0.0),
			f32Tensor(up+"gamma", []uint64{vDim}, 0.5),
		)
	}
	// Entry + 4 DAC stages (kernels 16, 16, 8, 4 -> strides 8, 8, 4, 2 => 512x; total 4*512 = 2048 samples/frame!)
	tensors = append(tensors,
		f32Tensor("a.gen.wav.dac.entry.weight", []uint64{3, vDim, 8}, 0.05),
		f32Tensor("a.gen.wav.dac.entry.bias", []uint64{8}, 0.0),
	)
	stageSpecs := []struct {
		inCh, outCh, kernel uint64
	}{
		{8, 4, 16},
		{4, 2, 16},
		{2, 2, 8},
		{2, 2, 4},
	}
	for i, ss := range stageSpecs {
		sp := fmt.Sprintf("a.gen.wav.dac.blk.%d.", i)
		tensors = append(tensors,
			f32Tensor(sp+"snake.alpha", []uint64{ss.inCh}, 0.0),
			f32Tensor(sp+"snake.beta", []uint64{ss.inCh}, 0.0),
			f32Tensor(sp+"conv.weight", []uint64{ss.kernel, ss.outCh, ss.inCh}, 0.05),
			f32Tensor(sp+"conv.bias", []uint64{ss.outCh}, 0.0),
			// 1 ResUnit per stage for fast test
			f32Tensor(sp+"res.0.act1.alpha", []uint64{ss.outCh}, 0.0),
			f32Tensor(sp+"res.0.act1.beta", []uint64{ss.outCh}, 0.0),
			f32Tensor(sp+"res.0.conv1.weight", []uint64{3, ss.outCh, ss.outCh}, 0.03),
			f32Tensor(sp+"res.0.conv1.bias", []uint64{ss.outCh}, 0.0),
			f32Tensor(sp+"res.0.act2.alpha", []uint64{ss.outCh}, 0.0),
			f32Tensor(sp+"res.0.act2.beta", []uint64{ss.outCh}, 0.0),
			f32Tensor(sp+"res.0.conv2.weight", []uint64{1, ss.outCh, ss.outCh}, 0.03),
			f32Tensor(sp+"res.0.conv2.bias", []uint64{ss.outCh}, 0.0),
		)
	}
	tensors = append(tensors,
		f32Tensor("a.gen.wav.dac.post_snake.alpha", []uint64{2}, 0.0),
		f32Tensor("a.gen.wav.dac.post_snake.beta", []uint64{2}, 0.0),
		f32Tensor("a.gen.wav.dac.post_conv.weight", []uint64{3, 2, 1}, 0.05),
		f32Tensor("a.gen.wav.dac.post_conv.bias", []uint64{1}, 0.0),
	)

	err := gguf.WriteFileExclusive(mmPath, []gguf.Metadata{
		{Key: "general.architecture", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "clip"}},
		{Key: "clip.gen.audio.projector_type", Value: gguf.Value{Type: gguf.ValueTypeString, Data: "drama3_gen"}},
		{Key: "clip.gen.audio.block_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(13)}},
		{Key: "clip.gen.audio.attention.head_count", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(2)}},
		{Key: "clip.gen.audio.attention.head_count_kv", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(1)}},
		{Key: "clip.gen.audio.feed_forward_length", Value: gguf.Value{Type: gguf.ValueTypeUint32, Data: uint32(ffn)}},
	}, tensors, gguf.WriteOptions{})
	if err != nil {
		t.Fatalf("WriteFileExclusive: %v", err)
	}

	bundle, err := LoadMMProj(mmPath, true, true)
	if err != nil {
		t.Fatalf("LoadMMProj: %v", err)
	}
	if len(bundle.CodebookMTP.Blocks) != 13 || len(bundle.Vocoder.Stages) != 4 {
		t.Fatalf("unexpected bundle sizes: mtp=%d stages=%d", len(bundle.CodebookMTP.Blocks), len(bundle.Vocoder.Stages))
	}

	// Step 2 audio frames through the causal Codebook-MTP tower
	state := bundle.CodebookMTP.NewState()
	c1, err := state.Step([]float32{0.5, -0.2, 0.3, 0.1}, 3)
	if err != nil {
		t.Fatalf("Step 1: %v", err)
	}
	c2, err := state.Step([]float32{-0.1, 0.4, -0.2, 0.6}, 5)
	if err != nil {
		t.Fatalf("Step 2: %v", err)
	}
	if c1[0] != 3 || c2[0] != 5 {
		t.Fatalf("semantic codes corrupted: c1=%v c2=%v", c1, c2)
	}

	// Decode 2 frames -> exact 4096 samples (2 * 2048 samples/frame @ 44.1 kHz!)
	pcm, err := bundle.Vocoder.DecodeFramesToPCM([][NumCodebooks]int{c1, c2})
	if err != nil {
		t.Fatalf("DecodeFramesToPCM: %v", err)
	}
	if len(pcm) != 4096 {
		t.Fatalf("len(pcm)=%d, want 4096 (2 * 2048 samples/frame)", len(pcm))
	}
	for i, s := range pcm {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) || s < -1 || s > 1 {
			t.Fatalf("pcm[%d]=%v out of [-1, 1]", i, s)
		}
	}
	wav := EncodeMonoWAV(pcm, SampleRateHz)
	if len(wav) != 44+4096*2 || string(wav[:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		t.Fatalf("invalid WAV header/len: len=%d", len(wav))
	}
}
