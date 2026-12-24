package projector

import (
	"image"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/gguftest"
	"overgo/internal/testcheck"
)

func TestMiMoVLRunnerTinyFixture(t *testing.T) {
	runner := testcheck.Must(openImageProjectorAs[*miMoVLRunner](writeTinyMiMoVL(t, tinyMiMoVLTensors(false)), OpenOptions{}))(t)
	defer runner.Close()
	output := testcheck.Must(runner.EncodeImage(t.Context(), image.NewRGBA(image.Rect(0, 0, 4, 4))))(t)
	if !output.Embeddings.Shape.Equal(mustShape(4, 4)) || !slices.Equal(output.Embeddings.Data, make([]float32, 16)) {
		t.Fatalf("output = shape %v values %v", output.Embeddings.Shape, output.Embeddings.Data)
	}
	if output.GridH != 4 || output.GridW != 4 || output.MergeSize != fixtureSpatialMerge {
		t.Fatalf("grid=%d,%d merge=%d", output.GridH, output.GridW, output.MergeSize)
	}
}

func TestOpenImageProjectorDispatchesMiMoVL(t *testing.T) {
	requireOpensAs[*miMoVLRunner](t, writeTinyMiMoVL(t, tinyMiMoVLTensors(false)))
}

func TestMiMoVLPromptContract(t *testing.T) {
	runner := testcheck.Must(openImageProjectorAs[*miMoVLRunner](writeTinyMiMoVL(t, tinyMiMoVLTensors(false)), OpenOptions{}))(t)
	defer runner.Close()
	tok := &recordingPromptTokenizer{pad: qwen3VLImagePad}
	prompt := testcheck.Must(testSession(t, runner).BuildImagePrompt(
		t.Context(), tok, image.NewRGBA(image.Rect(0, 0, 4, 4)), "before", "after", false,
	))(t)
	if len(tok.texts) < 2 || !strings.Contains(tok.texts[0], "<|im_start|>system\n"+miMoVLSystemPrompt+"<|im_end|>") ||
		!strings.Contains(tok.texts[0], "<|vision_start|>"+strings.Repeat(qwen3VLImagePad, 4)+"<|vision_end|>") {
		t.Fatalf("prompt text = %q", tok.texts)
	}
	if prompt.EmbeddingWidth != 4 || len(prompt.Embeddings) != 16 || len(prompt.EmbeddingTokenIndices) != 4 ||
		prompt.EmbeddingTokenIndices[0] != uint32(prompt.EmbeddingStart) {
		t.Fatalf("prompt contract = width %d embeddings %d indices %v start %d", prompt.EmbeddingWidth, len(prompt.Embeddings), prompt.EmbeddingTokenIndices, prompt.EmbeddingStart)
	}
	if len(prompt.MultiAxisPositions[0]) != 0 {
		t.Fatalf("unexpected multi-axis positions: %v", prompt.MultiAxisPositions)
	}
}

func TestMiMoVLColumnOrderRoundTrip(t *testing.T) {
	order := columnMajorPatchOrder(2, 3, 2)
	inverse := inversePermutation(order)
	for destination, source := range order {
		if inverse[source] != destination {
			t.Fatalf("inverse[%d]=%d want=%d", source, inverse[source], destination)
		}
	}
}

func writeTinyMiMoVL(t *testing.T, tensors []gguf.TensorData) string {
	return writeProjectorFixture(t, "mimovl-mmproj.gguf", tinyMiMoVLMetadata(), tensors)
}

func tinyMiMoVLMetadata() []gguf.Metadata {
	return gguftest.Entries("clip",
		gguftest.Metadata("clip.projector_type", gguf.ValueTypeString, mimoVLProjectorType),
		".has_vision_encoder", true,
		".use_silu", true,
		".vision.image_size", 4,
		".vision.patch_size", 1,
		".vision.embedding_length", 8,
		".vision.feed_forward_length", 6,
		".vision.projection_dim", 4,
		".vision.block_count", 3,
		".vision.attention.head_count", 2,
		".vision.attention.head_count_kv", 1,
		visionSpatialMergeKey, uint32(fixtureSpatialMerge),
		gguftest.Metadata(visionRopeFrequencyKey, gguf.ValueTypeFloat32, fixtureRopeFrequency),
		".vision.window_size", 1,
		visionMinPixelsKey, uint32(fixtureSmallPixelBudget),
		visionMaxPixelsKey, uint32(fixtureSmallPixelBudget),
		".vision.attention.layer_norm_epsilon", 1e-6,
		visionProjectorNormKey, 1e-6,
		".vision.image_mean", []float32{0, 0, 0},
		".vision.image_std", []float32{1, 1, 1},
		".vision.wa_pattern_mode", []int32{0, 1, -1},
	)
}

func tinyMiMoVLTensors(patterned bool) []gguf.TensorData {
	tensors := []gguf.TensorData{
		f32Tensor("v.patch_embd.weight", []uint64{1, 1, 3, 8}, nil),
		f32Tensor("v.patch_embd.weight.1", []uint64{1, 1, 3, 8}, nil),
		f32Tensor("v.post_ln.weight", []uint64{8}, slices.Repeat([]float32{1}, 8)),
		f32Tensor("v.post_ln.bias", []uint64{8}, nil),
		f32Tensor("mm.0.weight", []uint64{32, 7}, nil),
		f32Tensor("mm.0.bias", []uint64{7}, nil),
		f32Tensor("mm.2.weight", []uint64{7, 4}, nil),
		f32Tensor("mm.2.bias", []uint64{4}, nil),
	}
	for layer, mode := range []int{0, 1, -1} {
		prefix := "v.blk." + string(rune('0'+layer)) + "."
		for name, shape := range map[string][]uint64{
			"attn_qkv.weight": {8, 16}, "attn_qkv.bias": {16},
			"attn_out.weight": {8, 8}, "attn_out.bias": {8},
			"ffn_up.weight": {8, 6}, "ffn_up.bias": {6},
			"ffn_gate.weight": {8, 6}, "ffn_gate.bias": {6},
			"ffn_down.weight": {6, 8}, "ffn_down.bias": {8},
			"ln1.weight": {8}, "ln1.bias": {8}, "ln2.weight": {8}, "ln2.bias": {8},
		} {
			values := []float32(nil)
			if name == "ln1.weight" || name == "ln2.weight" {
				values = slices.Repeat([]float32{1}, 8)
			}
			tensors = append(tensors, f32Tensor(prefix+name, shape, values))
		}
		if mode != -1 {
			tensors = append(tensors, f32Tensor(prefix+"attn_sinks", []uint64{2}, nil))
		}
	}
	if !patterned {
		return tensors
	}
	output := make([]gguf.TensorData, len(tensors))
	for tensorIndex, item := range tensors {
		elements := uint64(1)
		for _, dimension := range item.Shape {
			elements *= dimension
		}
		values := make([]float32, int(elements))
		isNorm := item.Name == "v.post_ln.weight" ||
			strings.HasSuffix(item.Name, "ln1.weight") || strings.HasSuffix(item.Name, "ln2.weight")
		for index := range values {
			values[index] = float32((index+tensorIndex*7)%19-9) * 0.006
			if isNorm {
				values[index] += 1
			}
		}
		output[tensorIndex] = f32Tensor(item.Name, item.Shape, values)
	}
	return output
}
