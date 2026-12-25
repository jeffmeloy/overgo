package latentimage

import (
	"image"
	"image/color"
	"math"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	tokens "overgo/internal/tokenizer"
)

func TestH3QwenPictureTokens(t *testing.T) {
	vocab := testcheck.Must(tokens.Load(&gguf.File{Metadata: []gguf.Metadata{
		gguf.StringMetadata("tokenizer.ggml.model", "gpt2"),
		gguf.StringMetadata("tokenizer.ggml.pre", "qwen2"),
		gguf.ArrayMetadata("tokenizer.ggml.tokens", gguf.ValueTypeString, []string{"P", "i", "c", "t", "u", "r", "e", "Ġ", "1", "2", ":", "a", "<", ">", "A", "d", "o"}),
		gguf.ArrayMetadata("tokenizer.ggml.merges", gguf.ValueTypeString, []string{}),
	}}))(t)
	empty := testcheck.Must(h3QwenTokens(vocab, "", nil, h3Presentation{}))(t)
	if !slices.Equal(empty.IDs, []int32{151643}) || !slices.Equal(empty.Tags, []int32{1}) {
		t.Fatal(empty)
	}
	plain := testcheck.Must(h3QwenTokens(vocab, "a", nil, h3Presentation{}))(t)
	if !slices.Equal(plain.IDs, []int32{11}) || !slices.Equal(plain.Tags, []int32{1}) {
		t.Fatal(plain)
	}
	p := testcheck.Must(h3QwenTokens(vocab, "a", []image.Image{
		image.NewRGBA(image.Rect(0, 0, 96, 64)), image.NewRGBA(image.Rect(0, 0, 64, 96)),
	}, h3Presentation{}))(t)
	if !slices.Equal(p.images, []h3QwenSpan{{12, 2, 3}, {31, 3, 2}}) || len(p.IDs) != 39 || p.IDs[8] != 8 || p.IDs[27] != 9 || p.IDs[38] != 11 {
		t.Fatal(p.IDs, p.images)
	}
	for i := range p.IDs {
		want := int32(1)
		if i >= 11 && i <= 18 || i >= 30 && i <= 37 {
			want = 0
		}
		if p.Tags[i] != want {
			t.Fatalf("row %d tag %d", i, p.Tags[i])
		}
		if i == 11 || i == 30 {
			if !slices.Equal(p.IDs[i:i+8], []int32{151652, 151655, 151655, 151655, 151655, 151655, 151655, 151653}) {
				t.Fatal(p.IDs)
			}
		}
	}
	for row, want := range map[int][4]uint32{17: {12, 13, 14, 12}, 18: {15, 15, 15, 15}, 36: {28, 30, 29, 28}, 38: {32, 32, 32, 32}} {
		for axis, v := range want {
			if p.Positions[axis][row] != v {
				t.Fatalf("axis %d row %d got %d want %d", axis, row, p.Positions[axis][row], v)
			}
		}
	}
	// Follow MiniMaxH3Tokenizer with the fixture vocabulary. Segments are separate,
	// so the trailing blank on each label remains a token.
	pic := image.NewRGBA(image.Rect(0, 0, 96, 64))
	ref := testcheck.Must(h3QwenTokens(vocab, "a", []image.Image{pic}, h3Presentation{ref2va: true, audio: 2}))(t)
	want := []int32{12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 13, 10, 7, 151652, 151655, 151655, 151655, 151655, 151655, 151655, 151653,
		12, 14, 4, 15, 1, 16, 7, 8, 13, 10, 7, 12, 14, 4, 15, 1, 16, 7, 9, 13, 10, 7, 11}
	if !slices.Equal(ref.IDs, want) || !slices.Equal(ref.Positions[0], ref.Positions[3]) || ref.Positions[0][21] != 18 {
		t.Fatal(ref)
	}
	for i, tag := range ref.Tags {
		if (tag == 0) != (i >= 13 && i <= 20) {
			t.Fatalf("Ref2VA row %d tag %d", i, tag)
		}
	}
	key := testcheck.Must(h3QwenTokens(vocab, "a", []image.Image{pic}, h3Presentation{keyframes: true}))(t)
	if !slices.Equal(key.IDs[:21], ref.IDs[:21]) || key.Positions[3][21] != 0 {
		t.Fatal(key)
	}
	for size, want := range map[image.Point]image.Point{
		image.Pt(1920, 1080): image.Pt(960, 544), image.Pt(80, 112): image.Pt(64, 128), image.Pt(16, 128): image.Pt(32, 128),
	} {
		if w, h := h3MatchSize(size, 960, 544); image.Pt(w, h) != want {
			t.Fatalf("match %v: %dx%d, want %v", size, w, h, want)
		}
	}
}

func TestH3QwenVisionPatches(t *testing.T) {
	pic := image.NewNRGBA(image.Rect(5, 8, 101, 72))
	pic.SetNRGBA(5+16, 8, color.NRGBA{R: 255, G: 128, A: 255})
	table := make([]float32, 48*48*h3VisionWidth)
	table[0], table[len(table)-1] = 2, 3
	patches, pos, err := h3ImageVision.patches(pic, h3QwenSpan{width: 3, height: 2}, table)
	testcheck.NoError(t, err)
	if pos[0] != 2 || pos[len(pos)-1] != 3 || patches[0] != -1 || patches[1536] != 1 || patches[1536+256] != 1 || patches[1536+512] != float32(128)/255*2-1 || patches[1536+1024] != -1 {
		t.Fatal("patch order, temporal duplication, RGB channels or position endpoints changed")
	}
	b := tensor.NewBuilder()
	in := b.Input("x", dtype.F32, tensor.MustShape(72, 16, 1))
	out := h3VisionRoPE(b, in, []uint32{1}, []uint32{2})
	data := make([]float32, h3VisionWidth)
	data[0], data[18] = 1, 1
	result := testcheck.Must(reference.Execute([]*tensor.Tensor{out}, map[*tensor.Tensor]reference.Value{in: {Shape: in.Shape, Data: data}}))(t)
	for i, want := range map[int]float64{0: math.Cos(1), 18: math.Cos(2), 36: math.Sin(1), 54: math.Sin(2)} {
		if result[out].Data[i] != float32(want) {
			t.Fatal(result[out].Data[:72])
		}
	}
}

func TestH3QwenKeyframeGraph(t *testing.T) {
	g := testcheck.Must(h3VideoVision.graph(h3QwenSpan{height: 24, width: 42}, nil))(t)
	testcheck.Must(graphruntime.CompileResidentProgram("FL2VA vision", nil, g.outputs))(t)
	if len(g.weights) != 314 || g.weights.Node("model.visual.blocks.23.attn.qkv.weight").Shape != tensor.MustShape(1024, 3072) {
		t.Fatal("expected the 24-layer 4B vision tower")
	}
	for _, out := range g.outputs {
		if out.Shape != tensor.MustShape(2560, 24*42) {
			t.Fatal(out.Shape)
		}
	}
}

func TestH3QwenGraphs(t *testing.T) {
	vision := testcheck.Must(h3ImageVision.graph(h3QwenSpan{height: 32, width: 48}, nil))(t)
	testcheck.Must(graphruntime.CompileResidentProgram("H3 vision", nil, vision.outputs))(t)
	for _, out := range vision.outputs {
		if out.Shape != tensor.MustShape(5120, 32*48) {
			t.Fatal(out.Shape)
		}
	}
	p := H3QwenPrompt{IDs: []int32{1, 2}}
	for i := range p.Positions {
		p.Positions[i] = []uint32{0, 1}
	}
	layer := testcheck.Must(p.layer(49, nil))(t)
	testcheck.Must(graphruntime.CompileResidentProgram("H3 decoder", []*tensor.Tensor{layer.input}, []*tensor.Tensor{layer.output}))(t)
	if layer.output.Op != tensor.OpAdd || layer.output.Shape != tensor.MustShape(5120, 2) {
		t.Fatal(layer.output)
	}
	for _, residual := range []*tensor.Tensor{layer.output, layer.output.Inputs[0]} {
		projection := residual.Inputs[1]
		if projection.Op != tensor.OpMulMat || projection.Inputs[1].Op != tensor.OpMultiply {
			t.Fatal("missing AWQ input scale")
		}
		scale := projection.Inputs[1].Inputs[1]
		if scale.Shape.Dims[0] != projection.Inputs[0].Shape.Dims[0] || !slices.Contains([]string{"model.layers.49.self_attn.o_proj.pre_quant_scale", "model.layers.49.mlp.down_proj.pre_quant_scale"}, scale.Name) {
			t.Fatal(scale)
		}
	}
}
