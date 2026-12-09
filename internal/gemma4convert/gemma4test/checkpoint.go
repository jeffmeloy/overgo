// Package gemma4test writes the synthetic Gemma 4 checkpoint tests read a model and its projector from: a published
// directory of the embedder layout gemma-4-12B-it has, its BF16 weights drawn from a fixed seed.
package gemma4test

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// checkpointConfig is a Gemma 4 checkpoint of the embedder layout gemma-4-12B-it has (no vision_config
// num_hidden_layers), at a size a test reads: hidden 8, a patch of 2 pooled by 2, 16 positions, audio embedding 4.
const checkpointConfig = `{
  "model_type": "gemma4_unified",
  "text_config": {"hidden_size": 8, "intermediate_size": 8, "num_hidden_layers": 1, "layer_types": ["full_attention"],
    "num_attention_heads": 1, "head_dim": 8, "global_head_dim": 8, "num_key_value_heads": 1, "vocab_size": 4,
    "max_position_embeddings": 16, "rms_norm_eps": 1e-6,
    "rope_parameters": {"full_attention": {"rope_type": "proportional", "rope_theta": 1000000, "partial_rotary_factor": 0.25},
      "sliding_attention": {"rope_type": "default", "rope_theta": 10000}}},
  "vision_config": {"mm_embed_dim": 8, "mm_posemb_size": 16, "patch_size": 2, "pooling_kernel_size": 2, "rms_norm_eps": 1e-6},
  "audio_config": {"audio_embed_dim": 4, "rms_norm_eps": 1e-6}
}`

// checkpointProcessor is the checkpoint's processor configuration: the token budgets and sample rate the
// projector's metadata states.
const checkpointProcessor = `{"feature_extractor": {"sampling_rate": 16000},
  "image_processor": {"max_soft_tokens": 4}, "video_processor": {"max_soft_tokens": 4}}`

// checkpointShapes are the checkpoint's projector tensors, by the names gemma-4-12B-it's published checkpoint gives
// them, in the checkpoint's own row-major shapes.
var checkpointShapes = map[string][]uint64{
	"model.vision_embedder.patch_dense.weight":       {8, 48},
	"model.vision_embedder.patch_dense.bias":         {8},
	"model.vision_embedder.patch_ln1.weight":         {48},
	"model.vision_embedder.patch_ln1.bias":           {48},
	"model.vision_embedder.patch_ln2.weight":         {8},
	"model.vision_embedder.patch_ln2.bias":           {8},
	"model.vision_embedder.pos_embedding":            {16, 2, 8},
	"model.vision_embedder.pos_norm.weight":          {8},
	"model.vision_embedder.pos_norm.bias":            {8},
	"model.embed_vision.embedding_projection.weight": {8, 8},
	"model.embed_audio.embedding_projection.weight":  {8, 4},
}

// PublishedCheckpoint writes the checkpoint as Hugging Face publishes one, in a directory of the test's own, and
// returns the directory.
func PublishedCheckpoint(t testing.TB) string {
	t.Helper()
	directory := filepath.Join(t.TempDir(), "gemma-4-fixture")
	testcheck.NoError(t, os.MkdirAll(directory, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte(checkpointConfig), 0o644))
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "processor_config.json"), []byte(checkpointProcessor), 0o644))
	writeBF16Safetensors(t, filepath.Join(directory, "model.safetensors"), checkpointShapes)
	return directory
}

// writeBF16Safetensors writes a safetensors file of BF16 tensors of the shapes given, their values drawn from a fixed
// seed in [-1, 1).
func writeBF16Safetensors(t testing.TB, path string, shapes map[string][]uint64) {
	t.Helper()
	const bf16Bytes = 2
	names := make([]string, 0, len(shapes))
	for name := range shapes {
		names = append(names, name)
	}
	slices.Sort(names)
	source := rand.New(rand.NewPCG(uint64(len(names)), bf16Bytes))
	header := map[string]any{}
	var data []byte
	for _, name := range names {
		count := uint64(1)
		for _, extent := range shapes[name] {
			count *= extent
		}
		start := len(data)
		for range count {
			bits := math.Float32bits(source.Float32()*2 - 1)
			data = binary.LittleEndian.AppendUint16(data, uint16(bits>>16))
		}
		header[name] = map[string]any{"dtype": "BF16", "shape": shapes[name], "data_offsets": []int{start, len(data)}}
	}
	encoded := testcheck.Must(json.Marshal(header))(t)
	file := binary.LittleEndian.AppendUint64(nil, uint64(len(encoded)))
	testcheck.NoError(t, os.WriteFile(path, append(append(file, encoded...), data...), 0o644))
}
