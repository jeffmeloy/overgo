package main

import (
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestSmokeOracleRejectsFalseGreen(t *testing.T) {
	t.Parallel()
	c := evaluation.GeneratedAnswerCase{Name: "addition", Prompt: "2 + 2?", MaxTokens: 16, Answers: []string{"4"}}
	good := evaluation.ExactResult{Name: c.Name, PromptTokens: 4, GeneratedTokens: 1, Text: "4"}
	testcheck.NoError(t, acceptSmokeAnswer(c, good))
	for _, text := range []string{"", c.Prompt, "Paris", "4 4 4", "{broken", "5"} {
		bad := good
		bad.Text = text
		if acceptSmokeAnswer(c, bad) == nil {
			t.Fatalf("accepted %q", text)
		}
	}
	good.GeneratedTokens = 0
	if acceptSmokeAnswer(c, good) == nil {
		t.Fatal("accepted prompt-only record")
	}
}

func TestSmokeDeclarationDenominator(t *testing.T) {
	t.Parallel()
	model, _ := artifact.IdentifyBytes(artifact.KindModel, []byte("model"))
	recipe, _ := artifact.IdentifyBytes(artifact.KindRecipe, []byte("recipe"))
	oracle := smokeOracle{Model: model, Recipe: recipe, Domain: "text", Chat: true, Claim: "arithmetic", Generation: &evaluation.GeneratedAnswerCase{Name: "addition", Prompt: "2+2?", MaxTokens: 16, Answers: []string{"4"}}}
	entries := []discovery.Entry{{Model: model, Recipe: recipe, Present: true}}
	if _, err := bindSmokeOracles([]smokeOracle{oracle}, entries); err != nil {
		t.Fatal(err)
	}
	if _, err := bindSmokeOracles(nil, entries); err == nil {
		t.Fatal("accepted omitted case")
	}
	if _, err := bindSmokeOracles([]smokeOracle{oracle, oracle}, append(slices.Clone(entries), entries[0])); err == nil {
		t.Fatal("accepted duplicate")
	}
	for _, mutate := range []func(*discovery.Entry){func(e *discovery.Entry) { e.Stale = "changed" }, func(e *discovery.Entry) { e.Present = false }, func(e *discovery.Entry) { e.Recipe = artifact.ID{} }} {
		changed := slices.Clone(entries)
		mutate(&changed[0])
		if _, err := bindSmokeOracles([]smokeOracle{oracle}, changed); err == nil {
			t.Fatal("accepted stale or missing activation")
		}
	}
}

func TestSmokeNativeReferenceRejectsWrongScoring(t *testing.T) {
	t.Parallel()
	reference := smokeReferenceCase{Text: "native", IDs: []tokenizer.TokenID{1, 2, 3}, LogProbabilities: []float64{-1, -2}}
	good := inference.PerplexityResult{TokenCount: 3, EvaluatedTokens: 2, Scores: []inference.TokenScore{{Position: 1, TokenID: 2, NegativeLogLik: 1}, {Position: 2, TokenID: 3, NegativeLogLik: 2}}}
	testcheck.NoError(t, acceptSmokeScores(reference, good))
	for _, mutate := range []func(*inference.PerplexityResult){func(r *inference.PerplexityResult) { r.Scores = r.Scores[:1] }, func(r *inference.PerplexityResult) { r.Scores[1].TokenID = 4 }, func(r *inference.PerplexityResult) { r.Scores[1].NegativeLogLik = 0 }, func(r *inference.PerplexityResult) { r.Scores[1].NegativeLogLik = 1 }} {
		bad := good
		bad.Scores = slices.Clone(good.Scores)
		mutate(&bad)
		if acceptSmokeScores(reference, bad) == nil {
			t.Fatal("accepted failed scoring outcome")
		}
	}
}

func TestSmokePublishesCompleteBoundRecord(t *testing.T) {
	t.Parallel()
	model, _ := artifact.IdentifyBytes(artifact.KindModel, []byte("model"))
	recipe, _ := artifact.IdentifyBytes(artifact.KindRecipe, []byte("recipe"))
	path := filepath.Join(t.TempDir(), "store")
	store := testcheck.Must(overgodb.Create(path))(t)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "smoke-test-inputs", Artifacts: []artifact.Descriptor{{ID: model}, {ID: recipe}}}))(t)
	testcheck.NoError(t, store.Close())
	oracle := smokeOracle{Model: model, Recipe: recipe, Domain: "text", Chat: true, Claim: "addition", Generation: &evaluation.GeneratedAnswerCase{Name: "addition", Prompt: "2+2?", MaxTokens: 16, Answers: []string{"4"}}}
	observation := smokeObservation{Claim: oracle.Claim, Generation: &evaluation.ExactResult{Name: "addition", PromptTokens: 4, GeneratedTokens: 1, Text: "4"}}
	entry := discovery.Entry{Model: model, Recipe: recipe, Present: true}
	testcheck.NoError(t, recordSmokeTransaction(t.Context(), path, entry, oracle, observation, nil, time.Second, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"))
}
