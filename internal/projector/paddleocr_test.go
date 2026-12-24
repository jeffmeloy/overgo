package projector

import (
	"image"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

func TestPaddleOCRRunnerTinyFixture(t *testing.T) {
	path := writeTinyPaddleOCR(t, tinyPaddleOCRTensors())
	runner := testcheck.Must(openImageProjectorAs[*paddleOCRRunner](path, OpenOptions{}))(t)
	defer runner.Close()
	input := image.NewRGBA(image.Rect(0, 0, 4, 4))
	output := testcheck.Must(runner.EncodeImage(t.Context(), input, rasterPatchOptions{
		MinPixels: fixtureSmallPixelBudget, MaxPixels: fixtureSmallPixelBudget,
	}))(t)
	if !output.Embeddings.Shape.Equal(mustShape(6, 1)) {
		t.Fatalf("output shape = %v", output.Embeddings.Shape)
	}
	want := []float32{1, 2, 3, 4, 5, 6}
	if !slices.Equal(output.Embeddings.Data, want) {
		t.Fatalf("output = %v, want %v", output.Embeddings.Data, want)
	}
	if output.GridH != 2 || output.GridW != 2 || output.MergeSize != fixtureSpatialMerge {
		t.Fatalf("output grid = %d,%d merge=%d", output.GridH, output.GridW, output.MergeSize)
	}
}

func TestOpenImageProjectorDispatchesPaddleOCR(t *testing.T) {
	requireOpensAs[*paddleOCRRunner](t, writeTinyPaddleOCR(t, tinyPaddleOCRTensors()))
}

func TestPaddleOCRMultipleImagePromptAndPositions(t *testing.T) {
	runner := testcheck.Must(openImageProjectorAs[*paddleOCRRunner](writeTinyPaddleOCR(t, tinyPaddleOCRTensors()), OpenOptions{}))(t)
	defer runner.Close()
	first := image.NewRGBA(image.Rect(0, 0, 4, 4))
	second := image.NewRGBA(image.Rect(0, 0, 8, 4))
	prompt := testcheck.Must(testSession(t, runner).BuildImagesPrompt(
		t.Context(), imagePromptTokenizer{marker: paddleOCRImagePad, token: 9001}, []image.Image{first, second},
		[]string{"OCR:", " and ", "Table Recognition:"}, modelapi.PromptOptions{},
	))(t)
	if prompt.EmbeddingWidth != 6 || len(prompt.Embeddings) != 18 {
		t.Fatalf("embedding contract = width %d values %d", prompt.EmbeddingWidth, len(prompt.Embeddings))
	}
	if len(prompt.EmbeddingTokenIndices) != 3 {
		t.Fatalf("embedding indices = %v", prompt.EmbeddingTokenIndices)
	}
	for axis := range prompt.MultiAxisPositions {
		if len(prompt.MultiAxisPositions[axis]) != len(prompt.TokenIDs) {
			t.Fatalf("axis %d positions = %d, tokens = %d", axis, len(prompt.MultiAxisPositions[axis]), len(prompt.TokenIDs))
		}
	}
	secondStart := int(prompt.EmbeddingTokenIndices[1])
	base := prompt.MultiAxisPositions[0][secondStart]
	if got := []uint32{
		prompt.MultiAxisPositions[0][secondStart] - base,
		prompt.MultiAxisPositions[1][secondStart] - base,
		prompt.MultiAxisPositions[2][secondStart] - base,
		prompt.MultiAxisPositions[0][secondStart+1] - base,
		prompt.MultiAxisPositions[1][secondStart+1] - base,
		prompt.MultiAxisPositions[2][secondStart+1] - base,
	}; !slices.Equal(got, []uint32{0, 0, 0, 0, 0, 1}) {
		t.Fatalf("second image coordinates = %v", got)
	}
}

func TestPaddleOCRCatalogRejectsIncompletePreNorm(t *testing.T) {
	tensors := append(tinyPaddleOCRTensors(), f32Tensor("v.pre_ln.weight", []uint64{4}, []float32{1, 1, 1, 1}))
	path := writeTinyPaddleOCR(t, tensors)
	if _, err := openImageProjectorAs[*paddleOCRRunner](path, OpenOptions{}); err == nil || !strings.Contains(err.Error(), "must be paired") {
		t.Fatalf("error = %v", err)
	}
}

func writeTinyPaddleOCR(t *testing.T, tensors []gguf.TensorData) string {
	return writeProjectorFixture(t, "paddleocr-mmproj.gguf", tinyPaddleOCRMetadata(), tensors)
}

func tinyPaddleOCRMetadata() []gguf.Metadata {
	return gguftest.Entries("clip",
		gguftest.Metadata("clip.projector_type", gguf.ValueTypeString, paddleOCRProjectorType),
		".has_vision_encoder", true,
		".vision.image_size", 4,
		".vision.patch_size", 2,
		".vision.embedding_length", 4,
		".vision.feed_forward_length", 8,
		".vision.projection_dim", 6,
		".vision.block_count", 1,
		".vision.attention.head_count", 1,
		visionMinPixelsKey, uint32(fixtureSmallPixelBudget),
		visionMaxPixelsKey, uint32(fixtureLargePixelBudget),
		visionSpatialMergeKey, uint32(fixtureSpatialMerge),
		gguftest.Metadata(visionRopeFrequencyKey, gguf.ValueTypeFloat32, fixtureRopeFrequency),
		".vision.attention.layer_norm_epsilon", 1e-6,
		visionProjectorNormKey, 1e-5,
		".vision.image_mean", []float32{0, 0, 0},
		".vision.image_std", []float32{1, 1, 1},
	)
}

func tinyPaddleOCRTensors() []gguf.TensorData {
	tensors := []gguf.TensorData{
		f32Tensor("v.patch_embd.weight", []uint64{2, 2, 3, 4}, nil),
		f32Tensor("v.patch_embd.bias", []uint64{4}, nil),
		f32Tensor("v.position_embd.weight", []uint64{4, 4}, nil),
		f32Tensor("mm.input_norm.weight", []uint64{4}, []float32{1, 1, 1, 1}),
		f32Tensor("mm.input_norm.bias", []uint64{4}, nil),
		f32Tensor("mm.1.weight", []uint64{16, 16}, nil),
		f32Tensor("mm.1.bias", []uint64{16}, nil),
		f32Tensor("mm.2.weight", []uint64{16, 6}, nil),
		f32Tensor("mm.2.bias", []uint64{6}, []float32{1, 2, 3, 4, 5, 6}),
	}
	for name, shape := range map[string][]uint64{
		"attn_qkv.weight": {4, 12}, "attn_qkv.bias": {12},
		"attn_out.weight": {4, 4}, "attn_out.bias": {4},
		"ffn_up.weight": {4, 8}, "ffn_up.bias": {8},
		"ffn_down.weight": {8, 4}, "ffn_down.bias": {4},
		"ln1.weight": {4}, "ln1.bias": {4}, "ln2.weight": {4}, "ln2.bias": {4},
	} {
		values := []float32(nil)
		if name == "ln1.weight" || name == "ln2.weight" {
			values = []float32{1, 1, 1, 1}
		}
		tensors = append(tensors, f32Tensor("v.blk.0."+name, shape, values))
	}
	return tensors
}

func nonzeroTinyPaddleOCRTensors() []gguf.TensorData {
	base := tinyPaddleOCRTensors()
	result := make([]gguf.TensorData, len(base))
	for tensorIndex, item := range base {
		elements := uint64(1)
		for _, dimension := range item.Shape {
			elements *= dimension
		}
		values := make([]float32, int(elements))
		isNorm := strings.HasSuffix(item.Name, "ln.weight") || strings.Contains(item.Name, "ln1.weight") ||
			strings.Contains(item.Name, "ln2.weight") || strings.Contains(item.Name, "input_norm.weight")
		for index := range values {
			value := float32((index+tensorIndex*3)%13-6) * 0.0075
			if isNorm {
				value += 1
			}
			values[index] = value
		}
		result[tensorIndex] = f32Tensor(item.Name, item.Shape, values)
	}
	return result
}
