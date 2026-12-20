package inference

import (
	"bytes"
	"encoding/binary"
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestMeanPoolNormalized(t *testing.T) {
	hidden := testcheck.Must(reference.NewValue(
		tensor.MustShape(3, 2),
		[]float32{1, 2, 3, 3, 2, 1},
	))(t)
	vectors := testcheck.Must(poolEmbeddings(hidden, modelapi.EmbeddingOptions{Pooling: modelapi.EmbeddingPoolingMean, Normalize: 2}))(t)
	embedding := vectors[0]
	want := float32(1 / math.Sqrt(3))
	for index, value := range embedding {
		if difference := math.Abs(float64(value - want)); difference > 1e-6 {
			t.Fatalf("embedding[%d] = %v, want %v", index, value, want)
		}
	}
}

func TestEmbedTokensRejectsEmptyAndOutOfRangeInput(t *testing.T) {
	runner := &Runner{preparedModel: preparedModel{vocab: &tokenizer.Vocab{
		Tokens: []tokenizer.Token{{Text: "zero"}},
	}}}
	if _, _, err := runner.EmbedTokens(nil, []tokenizer.TokenID{}); err == nil ||
		!strings.Contains(err.Error(), "empty") {
		t.Fatalf("empty error = %v", err)
	}
	if _, _, err := runner.EmbedTokens(nil, []tokenizer.TokenID{1}); err == nil ||
		!strings.Contains(err.Error(), "out-of-range") {
		t.Fatalf("out-of-range error = %v", err)
	}
}

func TestEmbeddingPoolsProjectedRows(t *testing.T) {
	r := openPromptCacheHostRunner(t)
	ctx := t.Context()
	ids := []tokenizer.TokenID{1, 4, 5}
	row := make([]float32, r.spec.EmbeddingLength)
	row[0] = 1
	inputs := modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{{TokenIndex: 1, Embedding: row}}}
	hidden, _, err := forwardProjected(t, r, ids, inputs)
	testcheck.NoError(t, err)
	for _, mode := range []modelapi.EmbeddingPooling{modelapi.EmbeddingPoolingMean, modelapi.EmbeddingPoolingLast, modelapi.EmbeddingPoolingNone} {
		options := modelapi.EmbeddingOptions{Pooling: mode, Normalize: 2}
		plain := testcheck.Must(r.EmbedTokensAdvanced(ctx, ids, options))(t)
		want := testcheck.Must(poolEmbeddings(hidden, options))(t)
		got := testcheck.Must(r.EmbedTokensWithProjectedInputs(ctx, ids, &inputs, options))(t)
		if got.Tokens != len(ids) || !slices.EqualFunc(got.Vectors, want, slices.Equal[[]float32]) ||
			slices.EqualFunc(got.Vectors, plain.Vectors, slices.Equal[[]float32]) {
			t.Fatalf("%s pooled %+v, want %v distinct from text %v", mode, got, want, plain.Vectors)
		}
	}
	inputs.EmbeddingOverrides[0].Embedding = row[:1]
	if _, err := r.EmbedTokensWithProjectedInputs(ctx, ids, &inputs, historicalEmbedding); err == nil || !strings.Contains(err.Error(), "width") {
		t.Fatalf("invalid projection error = %v", err)
	}
}

func TestMeanPoolNormalizedPreservesUpstreamZero(t *testing.T) {
	hidden, _ := reference.NewValue(tensor.MustShape(2, 1), []float32{0, 0})
	vectors := testcheck.Must(poolEmbeddings(hidden, modelapi.EmbeddingOptions{Pooling: modelapi.EmbeddingPoolingMean, Normalize: 2}))(t)
	got := vectors[0]
	if len(got) != 2 || got[0] != 0 || got[1] != 0 {
		t.Fatalf("zero embedding = %v", got)
	}
}

func TestEmbeddingPoolingAndNormalizationModes(t *testing.T) {
	hidden := testcheck.Must(reference.NewValue(
		tensor.MustShape(2, 2),
		[]float32{3, 4, -6, 8},
	))(t)
	none := testcheck.Must(poolEmbeddings(hidden, modelapi.EmbeddingOptions{
		Pooling:   modelapi.EmbeddingPoolingNone,
		Normalize: 2,
	}))(t)
	if len(none) != 2 ||
		none[0][0] != 3 ||
		none[0][1] != 4 ||
		none[1][0] != -6 ||
		none[1][1] != 8 {
		t.Fatalf("none pooling = %v", none)
	}
	last := testcheck.Must(poolEmbeddings(hidden, modelapi.EmbeddingOptions{
		Pooling:   modelapi.EmbeddingPoolingLast,
		Normalize: 2,
	}))(t)
	if last[0][0] != (-0.6) ||
		last[0][1] != 0.8 {
		t.Fatalf("last L2 = %v", last)
	}
	// Normalizing the mean would also accept the sum. Keep the magnitude of both columns.
	raw := testcheck.Must(poolEmbeddings(hidden, modelapi.EmbeddingOptions{
		Pooling: modelapi.EmbeddingPoolingMean, Normalize: -1,
	}))(t)
	if len(raw) != 1 || !slices.Equal(raw[0], []float32{-1.5, 6}) {
		t.Fatalf("raw mean of [3,4] and [-6,8] = %v, want [[-1.5,6]]", raw)
	}
	maxAbsolute := []float32{-2, 4}
	normalizeEmbedding(maxAbsolute, 0)
	if maxAbsolute[1] != 32760 {
		t.Fatalf("max-absolute normalization = %v", maxAbsolute)
	}
	l1 := []float32{-2, 4}
	normalizeEmbedding(l1, 1)
	if l1[0] != (-1.0/3) ||
		l1[1] != (2.0/3) {
		t.Fatalf("L1 normalization = %v", l1)
	}
}

func TestProjectEmbeddingVectorsHostAppliesDenseChain(t *testing.T) {
	var dense2, dense3 bytes.Buffer
	testcheck.NoError(t, binary.Write(&dense2, binary.LittleEndian, []float32{1, 0, 0, 1, 1, 1}))
	testcheck.NoError(t, binary.Write(&dense3, binary.LittleEndian, []float32{1, 1, 0, 0, 0, 1}))
	var encoded bytes.Buffer
	testcheck.NoError(t, gguf.Write(
		&encoded,
		nil,
		[]gguf.TensorData{
			{Name: "dense_2.weight", Shape: []uint64{2, 3}, Type: gguf.DTypeF32, Data: bytes.NewReader(dense2.Bytes())},
			{Name: "dense_3.weight", Shape: []uint64{3, 2}, Type: gguf.DTypeF32, Data: bytes.NewReader(dense3.Bytes())},
		},
		gguf.WriteOptions{},
	))
	reader := bytes.NewReader(encoded.Bytes())
	file := testcheck.Must(gguf.Parse(reader, uint64(encoded.Len()), gguf.DefaultOptions()))(t)
	dense2Info, ok := file.Tensor("dense_2.weight")
	if !ok {
		t.Fatal("dense-2 projection tensor is missing")
	}
	dense3Info, ok := file.Tensor("dense_3.weight")
	if !ok {
		t.Fatal("dense-3 projection tensor is missing")
	}
	runner := &Runner{preparedModel: preparedModel{file: file, weights: model.Weights{Dense2Output: &dense2Info, Dense3Output: &dense3Info}}}
	got := testcheck.Must(heldForTest(runner).projectEmbeddingVectors(t.Context(), [][]float32{{2, 3}, {-1, 4}}))(t)
	want := [][]float32{{5, 5}, {3, 3}}
	for vector := range want {
		for index := range want[vector] {
			if got[vector][index] != want[vector][index] {
				t.Fatalf("projection = %v, want %v", got, want)
			}
		}
	}
}
