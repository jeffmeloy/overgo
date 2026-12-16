//go:build cudatest

package inference

import (
	"math"
	"slices"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

func TestPromptCacheReuseAfterDecodeTokens(t *testing.T) {
	assertPromptCacheAfterDecode(t, openHermeticScoringRunner(t), false)
}

func TestPromptCacheRetainsDecodedTokensDevice(t *testing.T) {
	assertDecodedTokensContinue(t, openHermeticScoringRunner(t))
}

// TestRegenerationReusesTheLastTurn switches from host logits to a device
// selection. The exact prompt cache has no selection for the second run.
func TestRegenerationReusesTheLastTurn(t *testing.T) {
	runner := testcheck.Must(openF32FixtureRunner(t, writeHermeticQwen35GGUFLast(t, chatMLStart), OpenOptions{}))(t)
	t.Cleanup(func() { testcheck.NoError(t, runner.Close()) })
	runner.promptBoundaryTokens = 0
	prompt := []tokenizer.TokenID{1, 4, 5, 7, 6, 4}
	generate := func(tokens []tokenizer.TokenID, reuse bool, want int) []tokenizer.TokenID {
		t.Helper()
		var measured modelapi.PromptEvaluation
		ids, _, err := runner.Generate(t.Context(), "", modelapi.GenerateOptions{
			PromptTokenIDs: tokens, MaxNewTokens: 4, DeviceGreedy: true, ContinueAfterEOG: true,
			CachePrompt: reuse, Sampler: testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t),
			OnPromptEvaluated: func(value modelapi.PromptEvaluation) { measured = value },
		})
		testcheck.NoError(t, err)
		if measured.Cached != want {
			t.Fatalf("cached %d tokens for %v, want %d", measured.Cached, tokens, want)
		}
		return ids
	}
	cold := generate(prompt, false, 0)
	generatePromptCacheFixture(t, runner, prompt, true, false, 0)
	if warm := generate(prompt, true, 3); !slices.Equal(warm, cold) {
		t.Fatalf("regenerated %v, cold %v", warm, cold)
	}
	// Reversing the transition requires the full logits. A matching
	// selection alone cannot satisfy a request that reads the row.
	sampled := generatePromptCacheFixture(t, runner, prompt, false, false, 0)
	replayed := generatePromptCacheFixture(t, runner, prompt, true, false, 0)
	if replayed.evaluation.Cached != 3 || !slices.Equal(replayed.ids, sampled.ids) {
		t.Fatalf("logits after greedy decode: cached %d, got %v, cold %v", replayed.evaluation.Cached, replayed.ids, sampled.ids)
	}
	clearPromptCaches(t, runner)
	generatePromptCacheFixture(t, runner, prompt, true, true, 0)
	if warm := generate(prompt, true, 3); !slices.Equal(warm, cold) {
		t.Fatalf("after cancellation got %v, cold %v", warm, cold)
	}
	clearPromptCaches(t, runner)
	generate(prompt, true, 0)
	limited := generatePromptCacheFixture(t, runner, prompt, true, false, 4)
	if limited.evaluation.Cached != 0 || !slices.Equal(limited.ids, sampled.ids) {
		t.Fatalf("below minimum: cached %d, got %v, cold %v", limited.evaluation.Cached, limited.ids, sampled.ids)
	}
	runner.promptCacheCapacity = 2
	branch := []tokenizer.TokenID{1, 4, 5, 7, 5, 6}
	want := generate(branch, false, 0)
	if got := generate(branch, true, 0); !slices.Equal(got, want) {
		t.Fatalf("branched %v, cold %v", got, want)
	}
	clearPromptCaches(t, runner)
	// Keep both independent entries at the prompt, before decoding.
	// Only the shorter entry can supply the missing selection by replay.
	generatePromptCacheFixture(t, runner, prompt[:3], true, true, 0)
	generatePromptCacheFixture(t, runner, prompt, true, true, 0)
	if got := generate(prompt, true, 3); !slices.Equal(got, cold) {
		t.Fatalf("independent replay %v, cold %v", got, cold)
	}
}

// TestRecurrentPromptCacheReadsOnFromItsTurn: a hybrid's prompt entry keeps the cache before its last turn, its decode
// appends beside the entry in place, and a follow-up that keeps the turns before it reads on from there to a cold
// read's tokens.
func TestRecurrentPromptCacheReadsOnFromItsTurn(t *testing.T) {
	runner := testcheck.Must(openF32FixtureRunner(t, writeHermeticQwen35GGUFLast(t, chatMLStart), OpenOptions{}))(t)
	defer runner.Close()
	// Token 7 opens a turn: the prompt's history is 1 4 5 and the follow-up keeps it and that turn's opening token.
	prompt, followUp := []tokenizer.TokenID{1, 4, 5, 7, 6, 4}, []tokenizer.TokenID{1, 4, 5, 7, 5, 6, 7, 4}
	// A history shorter than promptBoundaryTokens is read whole: its turn read apart costs more than reading it again.
	generatePromptCacheFixture(t, runner, prompt, true, false, 0)
	for _, boundary := range heldForTest(runner).promptCaches[0].Boundaries {
		if boundary.Tokens < uint32(len(prompt)) {
			t.Fatalf("a three-token history kept a boundary after %d tokens", boundary.Tokens)
		}
	}
	clearPromptCaches(t, runner)
	runner.promptBoundaryTokens = 0
	cold := generatePromptCacheFixture(t, runner, followUp, false, false, 0)
	generatePromptCacheFixture(t, runner, prompt, true, false, 0)
	entry := heldForTest(runner).promptCaches[0]
	if len(entry.Boundaries) == 0 || entry.Boundaries[0].Tokens != 3 {
		t.Fatalf("the decoded entry keeps boundaries %v, want one after 3 tokens", entry.Boundaries)
	}
	for _, boundary := range entry.Boundaries {
		if boundary.storage != entry.Device.storage {
			t.Fatal("the decode copied the cache beside the prompt's entry")
		}
	}
	warm := generatePromptCacheFixture(t, runner, followUp, true, false, 0)
	if warm.evaluation.Cached != 3 || !slices.Equal(cold.ids, warm.ids) {
		t.Fatalf("follow-up read %+v to %v, cold %v", warm.evaluation, warm.ids, cold.ids)
	}
	for token := range cold.logits {
		for index, want := range cold.logits[token] {
			if delta := math.Abs(float64(warm.logits[token][index] - want)); math.IsNaN(delta) || delta > 2e-4 {
				t.Fatalf("token=%d logit=%d delta=%g", token, index, delta)
			}
		}
	}
}
