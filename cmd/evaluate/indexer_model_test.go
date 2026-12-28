//go:build modeltest

package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/model"
	"overgo/internal/modelrecipe"
	"overgo/internal/modeltest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestIndexerSelectionAgainstDenseAttention is a paired mechanism check on the
// installed Q8_0 trunk. Freeze the eight distinct WikiText-2 training articles,
// their order and both prefixes before scoring. Each article is one family.
// The first prefix fits two thirds of its keys, the second half plus a common
// incomplete tail. Intervene throughout every sparse layer on the full prefix.
// The displaced query is one budget earlier, scored on the current candidates.
// The primary comparison is lower KL(dense || arm) against recency. The
// displaced query, top-1 agreement and mass are diagnostics. For mass, use
// the final query and all keys of the dense run as a common reference for
// the blocks actually selected by each arm. This does not test answer quality.
func TestIndexerSelectionAgainstDenseAttention(t *testing.T) {
	// Serial. Every arm and article reads the same resident weights.
	const name = "Qwen4-35B-A3B"
	roots := testcheck.Must(dataroot.Resolve())(t)
	articles := []int{13, 15, 18, 21, 23, 26, 31, 32}
	// Keep individual scores with the grouped result for go test -artifacts.
	report := testcheck.Must(os.Create(filepath.Join(t.ArtifactDir(), "indexer-comparison.txt")))(t)
	defer func() { testcheck.NoError(t, report.Close()) }()
	logf := func(format string, args ...any) {
		line := fmt.Sprintf(format, args...)
		t.Log(line)
		_, err := fmt.Fprintln(report, line)
		testcheck.NoError(t, err)
	}
	logf("Primary comparison is lower KL than recency. Independent article sign design before scoring %+v. The grouped test uses both lengths per article.", evaluation.SignPower(len(articles)))
	documents := make([]string, len(articles))
	digest := sha256.New()
	for i, article := range articles {
		data := testcheck.Must(os.ReadFile(roots.Dataset("wikitext2_train_articles", fmt.Sprintf("%05d.txt", article))))(t)
		digest.Write(data)
		documents[i] = string(data)
	}
	if fmt.Sprintf("%x", digest.Sum(nil)) != "3a284493aa372077d9f771cfc18bbcb18db64daeb48da4888ab59dc9edb93dcb" {
		t.Fatal("WikiText-2 article panel changed")
	}
	files := testcheck.Must(model.OpenPinnedRecipe(name, modeltest.Directory(t, name)))(t).Paths()
	loaded := testcheck.Must(servingtest.ResolveActiveGGUFWithPolicy(t, files[0], recipe.PlacementHybrid, modelrecipe.DecodeSessionCapacity, recipe.ResidencyHybridNative))(t)
	r := testcheck.Must(inference.OpenWithProgram(t.Context(), &loaded, inference.OpenOptions{HoldExperts: true}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	device := testcheck.Must(r.DeviceUUID(t.Context()))(t)
	budget := int(r.Spec().IndexerTopK)
	lengths := []int{budget + budget/2, 2*budget + 1}
	prefixes := make([][]tokenizer.TokenID, len(documents))
	for i, text := range documents {
		prefixes[i] = testcheck.Must(r.TokenizeText(text, true, false))(t)
		if budget <= 0 || len(prefixes[i]) <= lengths[1] {
			t.Fatalf("article %d has %d tokens for budget %d", articles[i], len(prefixes[i]), budget)
		}
	}
	logf("%s %s device=%s plain KV full causal prompts budget=%d lengths=%v articles=%v exclusions=none", name, r.ModelID(), device, budget, lengths, articles)
	var panel indexerPanel
	for i, tokens := range prefixes {
		for _, n := range lengths {
			var dense []float32
			var rows []indexerRow
			var probabilities [][]float64
			var scores [indexerArms]indexerScore
			for arm := range indexerArms {
				reading := indexerReplay{arm: arm, budget: budget, tokens: n}
				values := testcheck.Must(r.ReplayBlockAttention(t.Context(), tokens[:n], reading.build))(t)
				logits := values[reading.logits].Data
				if arm == denseArm {
					dense, rows = logits, reading.rows
					for _, row := range rows {
						if panel.pairs == 0 {
							logf("layer=%d block size=%d blocks kept=%d plus causal tail", row.layer, row.block, budget/row.block)
						}
						probabilities = append(probabilities, testcheck.Must(row.probabilities(values, n))(t))
					}
				}
				var delta inference.LossyDelta
				testcheck.NoError(t, delta.Observe(artifact.ID{}, tokens[n:n+1], int(r.Spec().VocabularySize), dense, logits))
				if len(rows) != len(reading.rows) {
					t.Fatal("sparse layers changed across arms")
				}
				var mass float64
				for j, row := range reading.rows {
					if row.layer != rows[j].layer || row.block != rows[j].block {
						t.Fatal("block geometry changed")
					}
					mass += testcheck.Must(row.mass(probabilities[j], values[row.indices].Data, budget, arm))(t) / float64(len(rows))
				}
				scores[arm] = indexerScore{kl: delta.MeanKL, agreed: delta.Agreed, mass: mass}
				logf("article=%d tokens=%d arm=%s layers=%d mean dense mass=%g KL(dense||arm) nats=%g top-1 agreement=%d/1", articles[i], n, indexerNames[arm], len(rows), mass, delta.MeanKL, delta.Agreed)
			}
			panel.observe(articles[i], scores)
		}
	}
	panel.report(logf)
}
