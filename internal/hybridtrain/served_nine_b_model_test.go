//go:build modeltest

package hybridtrain

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/hostmath"
	"overgo/internal/inference"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
)

// TestTheHybridReferenceIsTheServedNineB holds the host reference, loaded from Qwen3.5-9B's file with every attention
// layer's output gate, to the runner serving that file on the card. A prompt opens with two placeholders whose
// embeddings are replaced by other tokens' rows, as a composite's bridge replaces them. At the last position the
// reference's logits over the served greedy token and ids spread through the vocabulary lead with the served token, and
// replacing the placed rows with others moves the reference state.
func TestTheHybridReferenceIsTheServedNineB(t *testing.T) {
	// Serial: holds the 9B on the card and its F32 layers on the host.
	const placeholder, probes = "<|image_pad|>", 512
	path := modeltest.Directory(t, "Qwen3.5-9B-Q8_0.gguf")
	roots := testcheck.Must(dataroot.Resolve())(t)
	ctx := t.Context()
	runner := testcheck.Must(modelcli.OpenRunner(ctx, roots.Store, path, inference.OpenOptions{}))(t)
	defer runner.Close()
	prompt := placeholder + placeholder + "Describe this image in detail. The video shows a woman walking a dog along a beach at sunset, the waves rolling in behind them while gulls circle overhead and"
	ids := testcheck.Must(runner.TokenizeText(prompt, false, true))(t)
	tokens := make([]uint32, len(ids))
	for index, id := range ids {
		tokens[index] = uint32(id)
	}
	file := testcheck.Must(gguf.Open(path))(t)
	defer file.Close()
	spec := testcheck.Must(model.ReadSpec(file))(t)
	weights := testcheck.Must(model.ReadWeights(file, spec))(t)
	hidden := int(spec.EmbeddingLength)
	placedIDs := [][]uint32{{9729, 5440}, {11336, 13044}}
	placedRows := make([][]float32, len(placedIDs))
	servedTokens := make([]uint32, len(placedIDs))
	for index, pair := range placedIDs {
		rows := testcheck.Must(model.LoadHostRows(ctx, file, weights.TokenEmbedding, pair))(t).Data
		placedRows[index] = rows
		inputs := modelapi.ProjectedInputs{EmbeddingOverrides: []modelapi.EmbeddingOverride{
			{TokenIndex: 0, Embedding: rows[:hidden]}, {TokenIndex: 1, Embedding: rows[hidden:]},
		}}
		generated, _, err := runner.Generate(ctx, "", modelapi.GenerateOptions{
			PromptTokenIDs: ids, ProjectedInputs: &inputs, MaxNewTokens: 1,
		})
		testcheck.NoError(t, err)
		if len(generated) != len(ids)+1 {
			t.Fatalf("placed rows %d: generated %d tokens, want %d", index, len(generated), len(ids)+1)
		}
		servedTokens[index] = uint32(generated[len(generated)-1])
	}
	probed := make([]uint32, 0, probes+len(servedTokens))
	probed = append(probed, servedTokens...)
	for index := range probes {
		probed = append(probed, uint32(index*int(spec.VocabularySize)/probes))
	}
	head := testcheck.Must(model.LoadHostRows(ctx, file, *weights.Output, probed))(t).Data
	runner.Close()

	frozen := testcheck.Must(LoadFrozenLanguageModel(ctx, path, len(tokens)))(t)
	defer frozen.Close()
	// The reference's vocabulary is the prompt's own tokens, each its own row.
	local := make([]int, len(tokens))
	for index := range local {
		local[index] = index
	}
	reference := &languageModel{
		Geometry: frozen.Geometry, Vocab: len(tokens), Layers: frozen.Layers, FinalNorm: frozen.FinalNorm,
		Embedding: testcheck.Must(frozen.TokenRows(ctx, tokens))(t),
	}
	states := make([][]float32, len(placedRows))
	for index, rows := range placedRows {
		pass := testcheck.Must(reference.forward(local, []int{0, 1}, rows))(t)
		states[index] = make([]float32, hidden)
		hostmath.RMSNormInto(states[index], pass.out[len(pass.out)-hidden:], reference.FinalNorm, 1, hidden, frozen.Geometry.Eps)
	}
	norm := func(values []float32) float64 {
		var sum float64
		for _, value := range values {
			sum += float64(value) * float64(value)
		}
		return math.Sqrt(sum)
	}
	gap := func(left, right []float32) []float32 {
		difference := make([]float32, len(left))
		for index := range left {
			difference[index] = left[index] - right[index]
		}
		return difference
	}
	for index := range placedRows {
		got := hostmath.Linear2(states[index], head, 1, hidden, len(probed))
		ownLead := probed[slices.Index(got, slices.Max(got))]
		t.Logf("placed rows %d: reference leads with id %d, served greedy id %d", index, ownLead, servedTokens[index])
		if ownLead != servedTokens[index] {
			t.Errorf("placed rows %d: reference leads with id %d where served leads with %d", index, ownLead, servedTokens[index])
		}
	}
	referenceMove := norm(gap(states[1], states[0]))
	if referenceMove == 0 {
		t.Errorf("other placed rows did not move the reference state")
	}
}
