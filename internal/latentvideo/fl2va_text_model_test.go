//go:build modeltest

package latentvideo

import (
	"image"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

func TestFL2VATextCheckpoint(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := roots.References("minimax-h3", "74f340a66930dc5c", "text_encoders", "p-h3-image_text_encoder_int8_convrot.safetensors")
	source := testcheck.Must(safetensors.OpenFile(path))(t)
	defer func() { testcheck.NoError(t, source.Close()) }()
	frame := image.NewNRGBA(image.Rect(0, 0, 64, 64))
	p := testcheck.Must(latentimage.H3KeyframeTokens(roots.References("Qwen3-VL-Embedding-2B"), "Hello world", []image.Image{frame, frame}))(t)
	// 532d2c15 Qwen2Tokenizer::encode, expanding each image pad to a 2x2 grid.
	want := []int32{21604, 3826, 220, 16, 26818, 220, 151652, 151655, 151655, 151655, 151655, 151653,
		21604, 3826, 220, 17, 26818, 220, 151652, 151655, 151655, 151655, 151655, 151653, 9707, 1879}
	if !slices.Equal(p.IDs, want) || len(p.Tags) != len(want) {
		t.Fatal(p.IDs, p.Tags)
	}
	for i, tag := range p.Tags {
		vision := i >= 6 && i < 12 || i >= 18 && i < 24
		if (tag == 0) != vision || p.Positions[3][i] != 0 {
			t.Fatalf("row %d has tag %d or incorrect fourth position", i, tag)
		}
	}
	if p.Positions[0][22] != 17 || p.Positions[1][22] != 18 || p.Positions[2][22] != 18 || p.Positions[0][24] != 20 {
		t.Fatal(p.Positions)
	}
	data := testcheck.Must(fl2vaEmbedding(source, p))(t)
	// ggml_ext_get_rows_i8 in core/ggml_extend.cpp at the same pin, token 9707.
	for i, want := range map[int]float32{0: -0.0315008499, 1: -0.00628529349, 2: 0.00182236079, 3: 0.00256618578, 255: -0.064526543, 256: 0.0132028358, 1024: -0.0296041034, 2559: -0.0012273076} {
		if got := data[24*fl2vaHidden+i]; got != want || data[7*fl2vaHidden+i] != 0 {
			t.Fatalf("embedding column %d got %g want %g", i, got, want)
		}
	}
	stream := fl2vaTextStream{source: source}
	first := 0
	for _, end := range fl2vaTapEnds {
		g := testcheck.Must(fl2vaTextTap(p, first, end, data, [3][]float32{}))(t)
		for _, node := range g.weights {
			got := source.Tensors[node.Name]
			shape := node.Shape.Slice()
			slices.Reverse(shape)
			if !slices.Equal(shape, got.Shape) {
				t.Fatalf("%s expected %v got %v", node.Name, shape, got.Shape)
			}
		}
		first = end
	}
	g := testcheck.Must(fl2vaTextTap(p, 0, 1, data, [3][]float32{}))(t)
	for _, node := range g.weights {
		testcheck.Must(stream.payload(node))(t)
	}
	connector := testcheck.Must(fl2vaConnector(uint64(len(p.IDs)), fl2vaHidden, fl2vaConnected))(t)
	for _, node := range connector.weights {
		shape := node.Shape.Slice()
		slices.Reverse(shape)
		got := source.Tensors[node.Name]
		if !slices.Equal(got.Shape, shape) || got.DType != "F32" {
			t.Fatalf("wrong connector weight %s", node.Name)
		}
	}
}
