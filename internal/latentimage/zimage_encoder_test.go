package latentimage

import (
	"bytes"
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/safetensors"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestZImageConditioning checks the wrapper and tap from conditioner.hpp at 532d2c15c4.
func TestZImageConditioning(t *testing.T) {
	c := zImageConditioning("a ((red:1.2)) [cat]")
	if c.width != 2560 || c.rows != 0 || !c.parseSpecial || c.ropeBase != 1e6 || !slices.Equal(c.blocks, []int{35}) {
		t.Fatalf("unexpected Z-Image conditioning %+v", c)
	}
	want := []weightedSpan{
		{"<|im_start|>user\n", 1},
		{"a ", 1}, {"red", float32(1.2) * float32(1.1)}, {" ", 1}, {"cat", 1 / float32(1.1)},
		{"<|im_end|>\n<|im_start|>assistant\n", 1},
	}
	if !slices.Equal(c.parts, want) {
		t.Fatalf("got %v, want %v", c.parts, want)
	}
	if empty := zImageConditioning(""); !slices.Equal(empty.parts, []weightedSpan{want[0], want[len(want)-1]}) {
		t.Fatalf("empty prompt changed the chat template %v", empty.parts)
	}
}

func TestZImagePromptAttention(t *testing.T) {
	for prompt, want := range map[string][]weightedSpan{
		"(unnecessary)(parens)": {{"unnecessaryparens", 1.1}},
		"an (unclosed":          {{"an ", 1}, {"unclosed", 1.1}},
		"cat: black BREAK blue": {{"cat: black ", 1}, {"BREAK", -1}, {" blue", 1}},
		"cat (x:1.2.3)":         {{"cat ", 1}, {"x:1.2.3", 1.1}},
		"cat (x:-.7)":           {{"cat ", 1}, {"x", -0.7}},
		"\\(literal)":           {{"(literal)", 1}},
	} {
		if got := zImageSpans(prompt); !slices.Equal(got, want) {
			t.Errorf("%q got %v, want %v", prompt, got, want)
		}
	}
}

func TestZImageScalesEachTokenAndRestoresTheGlobalMean(t *testing.T) {
	hidden := []float32{2, 4, -1, 3}
	testcheck.NoError(t, weightQwen3Rows(hidden, []float32{1, 2}, 2))
	if !slices.Equal(hidden, []float32{1.6, 3.2, -1.6, 4.8}) {
		t.Fatalf("weighted residuals %v", hidden)
	}
	// apply_token_weights skips rescaling when the weighted mean is zero.
	hidden = []float32{1, 2}
	testcheck.NoError(t, weightQwen3Rows(hidden, []float32{2, -1}, 1))
	if !slices.Equal(hidden, []float32{2, -2}) {
		t.Fatalf("zero mean residuals %v", hidden)
	}
}

// Exercise the actual tokenizer and residual graph with the tiny dense
// GGUF plus the per-head query and key norms used by Qwen3.
func TestZImagePromptGraph(t *testing.T) {
	file := testcheck.Must(gguf.Open(testutil.QuantizedEmbeddingGGUF(t, 1)))(t)
	defer file.Close()
	spec := testcheck.Must(model.ReadSpec(file))(t)
	weights := testcheck.Must(model.ReadWeights(file, spec))(t)
	c := qwen3Conditioning{parts: []weightedSpan{{"a", 1}, {"b", 2}}}
	ids, bias, scales, err := c.tokenize(file, int(spec.ContextLength))
	testcheck.NoError(t, err)
	if !slices.Equal(ids, []int32{4, 5}) || bias != nil || !slices.Equal(scales, []float32{1, 2}) {
		t.Fatalf("ids %v bias %v scales %v", ids, bias, scales)
	}
	layer := &weights.Layers[0]
	q, k := *layer.AttentionNorm, *layer.AttentionNorm
	q.Name, k.Name = "q_norm", "k_norm"
	q.Shape[0], k.Shape[0] = uint64(spec.KeyLength), uint64(spec.KeyLength)
	layer.AttentionQNorm, layer.AttentionKNorm = &q, &k
	embed := testcheck.Must(model.LoadHostRows(t.Context(), file, weights.TokenEmbedding, []uint32{4, 5}))(t)
	program := testcheck.Must(qwen3EncoderGraph(spec, weights, embed, bias, []int{1}))(t)
	if program.output.Shape != embed.Shape {
		t.Fatalf("residual shape %v", program.output.Shape)
	}
}

// TestZImageMixedWeights checks the native FP8 row scales and NVFP4's
// high-first nibbles across both dimensions of a cuBLAS scale tile.
func TestZImageMixedWeights(t *testing.T) {
	w := zImageTextWeights{&safetensors.Source{Tensors: map[string]safetensors.Tensor{}}}
	add := func(name, storage string, data []byte, shape ...uint64) {
		w.Tensors[name] = testcheck.Must(safetensors.NewTensor(name, storage, shape, bytes.NewReader(data), 0, int64(len(data))))(t)
	}
	var buf weightBuffer
	read := func(name string, storage dtype.Type, dims ...uint64) []byte {
		return testcheck.Must(w.read(&buf, &tensor.Tensor{Name: name, Type: storage, Shape: tensor.MustShape(dims...)}))(t)
	}
	add("norm.weight", "BF16", []byte{0, 0xbf}, 1)
	if got := math.Float32frombits(binary.LittleEndian.Uint32(read("norm.weight", dtype.F32, 1))); got != -.5 {
		t.Fatalf("BF16 norm = %g", got)
	}
	half := []byte{0, 0, 0, 0x3f}
	add("q.weight", "F8_E4M3", []byte{0x38, 0xc0, 0x01, 0x7e}, 2, 2)
	add("q.weight_scale", "F32", half)
	fp8 := read("q.weight", dtype.F8E4M3, 2, 2)
	for i, want := range []float32{.5, -1, 1.0 / 1024, 224} {
		scale := math.Float32frombits(binary.LittleEndian.Uint32(fp8[4+4*(i/2):]))
		if got := dtype.F8E4M3ToFloat32(fp8[i]) * scale; got != want {
			t.Fatalf("FP8 weight %d = %g, want %g", i, got, want)
		}
	}
	const rows, cols = 256, 128
	record := []byte(`{"format":"nvfp4"}`)
	add("k.comfy_quant", "U8", record, uint64(len(record)))
	add("k.weight", "U8", bytes.Repeat([]byte{0x7b}, rows*cols/2), rows, cols/2)
	add("k.weight_scale_2", "F32", binary.LittleEndian.AppendUint32(nil, math.Float32bits(.5019))) // rounds to .5 in BF16
	scales := make([]byte, rows*cols/16)
	scales[0], scales[4], scales[16], scales[512], scales[1024] = 0x38, 0x40, 0x48, 0x50, 0x58
	add("k.weight_scale", "F8_E4M3", scales, rows, cols/16)
	bf16 := read("k.weight", dtype.BF16, cols, rows)
	for i, want := range map[int]float32{0: 3, 1: -.75, 16: 0, 32 * cols: 6, cols: 12, 64: 24, 128 * cols: 48} {
		if got := dtype.BF16ToFloat32(binary.LittleEndian.Uint16(bf16[2*i:])); got != want {
			t.Fatalf("NVFP4 weight %d = %g, want %g", i, got, want)
		}
	}
}
