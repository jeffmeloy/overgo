//go:build modeltest

package hybridtrain

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"slices"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/hostmath"
	"overgo/internal/inference"
	"overgo/internal/mediatest"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/modeltest"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
)

// TestTheHybridReferenceIsTheServedNineB holds the host reference, loaded from Qwen3.5-9B's file with every attention
// layer's output gate, to the runner serving that file on the card. A prompt opens with two placeholders whose
// embeddings are replaced by other tokens' rows, as a composite's bridge replaces them. At the last position the
// reference's logits over the served greedy token and ids spread through the vocabulary lead with the served token, and
// replacing the placed rows with others moves the reference state. The served tokens are held to their exact pin on
// the card's numeric environment, recorded where the reference leads with them; the 9B is served over a store of the
// test's own in which it is activated from its own file, where it had been served over the live store's activation
// (store-pins/reasons-first).
func TestTheHybridReferenceIsTheServedNineB(t *testing.T) {
	// Serial: holds the 9B on the card and its F32 layers on the host.
	const placeholder, probes = "<|image_pad|>", 512
	path := modeltest.Directory(t, "Qwen3.5-9B-Q8_0.gguf")
	ctx := t.Context()
	roots, store := activated.Root(t)
	activated.Inference(t, store, path, "", "")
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
	leads := make([]uint32, len(placedRows))
	for index := range placedRows {
		got := hostmath.Linear2(states[index], head, 1, hidden, len(probed))
		leads[index] = probed[slices.Index(got, slices.Max(got))]
		t.Logf("placed rows %d: reference leads with id %d, served greedy id %d", index, leads[index], servedTokens[index])
		if leads[index] != servedTokens[index] {
			t.Errorf("placed rows %d: reference leads with id %d where served leads with %d", index, leads[index], servedTokens[index])
		}
	}
	referenceMove := norm(gap(states[1], states[0]))
	if referenceMove == 0 {
		t.Errorf("other placed rows did not move the reference state")
	}
	var served []byte
	for _, token := range servedTokens {
		served = binary.LittleEndian.AppendUint32(served, token)
	}
	digest := sha256.Sum256(served)
	mediatest.HoldExactPin(t, "docs/verification/exact-pins/hybridtrain.json", "hybridtrain/"+t.Name(), hex.EncodeToString(digest[:]), mediatest.NumericalInputs{}, func() mediatest.Parity {
		return mediatest.Parity{Reference: "the host hybrid reference loaded from the same file: its logits at the last position over the served token and 512 ids through the vocabulary",
			Gap: fmt.Sprintf("reference leads with %v, served greedy %v; other placed rows moved the reference state by %g", leads, servedTokens, referenceMove), Holds: !t.Failed()}
	})
}
