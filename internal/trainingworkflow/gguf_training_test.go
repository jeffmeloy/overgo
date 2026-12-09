package trainingworkflow

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
)

const (
	ggufFixtureEmbedding = 8
	ggufFixtureFFN       = 16
	ggufFixtureHeads     = 2
	ggufFixtureKVHeads   = 1
	ggufFixtureHeadWidth = ggufFixtureEmbedding / ggufFixtureHeads * ggufFixtureKVHeads
	ggufFixtureVocab     = 8
	ggufFixtureContext   = 32
)

// writeTrainingGGUF writes one hermetic dense qwen2 model: an
// unpermuted-RoPE conversion layout with an embedded SPM tokenizer, the
// same representation a converted checkpoint carries.
func writeTrainingGGUF(t *testing.T) string {
	t.Helper()
	return writeTrainingGGUFTo(t, t.TempDir())
}

// writeTrainingGGUFTo writes the hermetic dense qwen2 GGUF fixture inside directory.
func writeTrainingGGUFTo(t *testing.T, directory string) string {
	t.Helper()
	metadata := []gguf.Metadata{
		testutil.GGUFScalar("general.architecture", gguf.ValueTypeString, "qwen2"),
		testutil.GGUFScalar("general.name", gguf.ValueTypeString, "gguf-training-fixture"),
		testutil.GGUFScalar("qwen2.block_count", gguf.ValueTypeUint32, uint32(1)),
		testutil.GGUFScalar("qwen2.context_length", gguf.ValueTypeUint32, uint32(ggufFixtureContext)),
		testutil.GGUFScalar("qwen2.embedding_length", gguf.ValueTypeUint32, uint32(ggufFixtureEmbedding)),
		testutil.GGUFScalar("qwen2.feed_forward_length", gguf.ValueTypeUint32, uint32(ggufFixtureFFN)),
		testutil.GGUFScalar("qwen2.attention.head_count", gguf.ValueTypeUint32, uint32(ggufFixtureHeads)),
		testutil.GGUFScalar("qwen2.attention.head_count_kv", gguf.ValueTypeUint32, uint32(ggufFixtureKVHeads)),
		testutil.GGUFScalar("qwen2.rope.freq_base", gguf.ValueTypeFloat32, float32(10_000)),
		testutil.GGUFScalar("qwen2.attention.layer_norm_rms_epsilon", gguf.ValueTypeFloat32, float32(1e-5)),
		testutil.GGUFScalar("tokenizer.ggml.model", gguf.ValueTypeString, "llama"),
		testutil.GGUFArray("tokenizer.ggml.tokens", gguf.ValueTypeString,
			[]string{"<unk>", "<s>", "</s>", "▁", "a", "b", "c", "d"}),
		testutil.GGUFArray("tokenizer.ggml.scores", gguf.ValueTypeFloat32, make([]float32, ggufFixtureVocab)),
		testutil.GGUFArray("tokenizer.ggml.token_type", gguf.ValueTypeInt32,
			[]int32{2, 3, 3, 1, 1, 1, 1, 1}),
		testutil.GGUFScalar("tokenizer.ggml.bos_token_id", gguf.ValueTypeUint32, uint32(1)),
		testutil.GGUFScalar("tokenizer.ggml.eos_token_id", gguf.ValueTypeUint32, uint32(2)),
	}
	tensors := []gguf.TensorData{
		testutil.GGUFTensorF32("token_embd.weight", []uint64{ggufFixtureEmbedding, ggufFixtureVocab}, 1),
		testutil.GGUFTensorF32("output_norm.weight", []uint64{ggufFixtureEmbedding}, 2),
		testutil.GGUFTensorF32("output.weight", []uint64{ggufFixtureEmbedding, ggufFixtureVocab}, 3),
		testutil.GGUFTensorF32("blk.0.attn_norm.weight", []uint64{ggufFixtureEmbedding}, 4),
		testutil.GGUFTensorF32("blk.0.attn_q.weight", []uint64{ggufFixtureEmbedding, ggufFixtureEmbedding}, 5),
		testutil.GGUFTensorF32("blk.0.attn_k.weight", []uint64{ggufFixtureEmbedding, ggufFixtureHeadWidth}, 6),
		testutil.GGUFTensorF32("blk.0.attn_v.weight", []uint64{ggufFixtureEmbedding, ggufFixtureHeadWidth}, 7),
		testutil.GGUFTensorF32("blk.0.attn_output.weight", []uint64{ggufFixtureEmbedding, ggufFixtureEmbedding}, 8),
		testutil.GGUFTensorF32("blk.0.ffn_norm.weight", []uint64{ggufFixtureEmbedding}, 9),
		testutil.GGUFTensorF32("blk.0.ffn_gate.weight", []uint64{ggufFixtureEmbedding, ggufFixtureFFN}, 10),
		testutil.GGUFTensorF32("blk.0.ffn_up.weight", []uint64{ggufFixtureEmbedding, ggufFixtureFFN}, 11),
		testutil.GGUFTensorF32("blk.0.ffn_down.weight", []uint64{ggufFixtureFFN, ggufFixtureEmbedding}, 12),
	}
	path := filepath.Join(directory, "training-fixture.gguf")
	file, err := os.Create(path)
	testcheck.NoError(t, err)
	if err = gguf.Write(file, metadata, tensors, gguf.WriteOptions{}); err != nil {
		_ = file.Close()
		t.Fatal(err)
	}
	testcheck.NoError(t, file.Close())
	return path
}

// stageFile copies a fixture file into destDir and returns the staged path.
func stageFile(t *testing.T, source, destDir string) string {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(destDir, 0o700))
	dest := filepath.Join(destDir, filepath.Base(source))
	data := testcheck.Must(os.ReadFile(source))(t)
	testcheck.NoError(t, os.WriteFile(dest, data, 0o600))
	return dest
}

// stageDir copies a fixture directory tree into destDir and returns destDir.
func stageDir(t *testing.T, source, destDir string) string {
	t.Helper()
	testcheck.NoError(t, os.MkdirAll(destDir, 0o700))
	testcheck.NoError(t, os.CopyFS(destDir, os.DirFS(source)))
	return destDir
}

// TestTrainingLoadsGGUFWeights pins GGUF training parity: a GGUF model
// file trains through exactly the same workflow as a safetensors
// directory — the recipe bootstraps against the file's own identity,
// tensors dequantize to the trainable catalog through the conversion
// name table, the tokenizer loads from GGUF metadata, one bounded step
// produces a finite loss, and the checkpoint records the GGUF model as
// its lineage parent.
func TestTrainingLoadsGGUFWeights(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	modelPath := writeTrainingGGUFTo(t, roots.Models)
	datasetPath := filepath.Join(roots.Datasets, "dataset.txt")
	corpus := bytes.Repeat([]byte("a b c d "), 64)
	testcheck.NoError(t, os.WriteFile(datasetPath, corpus, 0o600))
	ctx := t.Context()
	// The trained model registers against the store's architecture profiles.
	if _, err := modelrecipetest.PublishArchitectureProfileCatalog(ctx, store); err != nil {
		t.Fatal(err)
	}
	recipeID := testcheck.Must(BootstrapTokenRecipe(ctx, store, modelPath, datasetPath))(t)
	result := testcheck.Must(Execute(ctx, Request{
		Repository: store, Recipe: recipeID, Observations: store,
		ModelDirectory: modelPath, DatasetPath: datasetPath,
		OutputDirectory: filepath.Join(roots.Checkpoints, "out"),
		Steps:           1, MaximumSequence: 16, Host: true,
	}))(t)
	if len(result.Losses) == 0 || math.IsNaN(result.Losses[0]) || math.IsInf(result.Losses[0], 0) {
		t.Fatalf("gguf training losses = %v", result.Losses)
	}
	expected := testcheck.Must(identifyModel(modelPath))(t)
	if result.Checkpoint.Model != expected {
		t.Fatalf("checkpoint model = %s, want the GGUF file identity %s", result.Checkpoint.Model, expected)
	}
	if !result.Observation.Valid() {
		t.Fatal("gguf training recorded no session observation")
	}
	// A run over a GGUF publishes the trained model in the GGUF's layout and
	// resumes from it with its resume sidecar exactly as an uninterrupted
	// run continues.
	verifyWorkflowResume(t, filepath.Join(roots.Checkpoints, "resume"), Request{
		Repository: store, Recipe: recipeID, Observations: store,
		ModelDirectory: modelPath, DatasetPath: datasetPath, MaximumSequence: 16, Host: true,
	})
	verifyWorkflowResume(t, filepath.Join(roots.Checkpoints, "legacy-resume"), Request{
		Repository: store, Recipe: recipeID,
		ModelDirectory: modelPath, DatasetPath: datasetPath, MaximumSequence: 16, Host: true,
	}, legacySingleGGUFCheckpoint)
}

// legacySingleGGUFCheckpoint reproduces the previously published single-file
// v2 layout. The shared resume comparison then checks its actual next update,
// optimizer, stream and RNG against uninterrupted training.
func legacySingleGGUFCheckpoint(t *testing.T, directory string, checkpoint trainingprogram.Checkpoint) trainingprogram.Checkpoint {
	t.Helper()
	model := testcheck.Must(gguf.Open(filepath.Join(directory, trainingprogram.CheckpointModel)))(t)
	var weights bytes.Buffer
	testcheck.NoError(t, model.WriteTo(&weights, gguf.WriteOptions{}))
	testcheck.NoError(t, model.Close())
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "model.gguf"), weights.Bytes(), 0o644))
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, weights.Bytes()))(t)
	resumePath := filepath.Join(directory, "resume.json")
	resume := testcheck.Must(os.ReadFile(resumePath))(t)
	resume = bytes.ReplaceAll(resume, []byte(checkpoint.Weights.String()), []byte(id.String()))
	resumeID := testcheck.Must(artifact.IdentifyBytes(artifact.KindCheckpoint, resume))(t)
	testcheck.NoError(t, os.WriteFile(resumePath, resume, 0o644))
	documentPath := filepath.Join(directory, trainingprogram.CheckpointFilename)
	document := testcheck.Must(os.ReadFile(documentPath))(t)
	document = bytes.Replace(document, []byte(`"version":3`), []byte(`"version":2`), 1)
	document = bytes.ReplaceAll(document, []byte(checkpoint.Weights.String()), []byte(id.String()))
	document = bytes.ReplaceAll(document, []byte(checkpoint.Resume.String()), []byte(resumeID.String()))
	testcheck.NoError(t, os.WriteFile(documentPath, document, 0o644))
	for _, name := range []string{trainingprogram.CheckpointModel, trainingprogram.CheckpointFrozenShard} {
		testcheck.NoError(t, os.Remove(filepath.Join(directory, name)))
	}
	legacy := testcheck.Must(trainingprogram.LoadCheckpoint(directory))(t)
	return legacy
}
