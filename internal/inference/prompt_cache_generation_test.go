package inference

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

func TestPromptCacheReuseAfterDecodeTokensHost(t *testing.T) {
	var missing *Runner
	if missing.SupportsPromptCache() || new(Runner).SupportsPromptCache() {
		t.Fatal("uninitialized runner advertises prompt reuse")
	}
	runner := openPromptCacheHostRunner(t)
	if !runner.SupportsPromptCache() {
		t.Fatal("prepared runner does not advertise prompt reuse")
	}
	assertPromptCacheAfterDecode(t, runner, true)
}

// TestPromptCacheRetainsDecodedTokens: a greedy run stopped after three
// tokens returns them, and continuing from them forwards only the pending
// token and produces the tokens of the uninterrupted run.
func TestPromptCacheRetainsDecodedTokens(t *testing.T) {
	assertDecodedTokensContinue(t, openPromptCacheHostRunner(t))
}

// TestCacheResumesFromItsStateAndShiftsPastTheContext: a cache saved after one token and loaded again reads on to the
// full forward's last row exactly; a shift dropping its first token keeps its position, and a token appended after it
// lands at the next one; and a generation past the context is refused unless it shifts, keeping the tokens asked.
func TestCacheResumesFromItsStateAndShiftsPastTheContext(t *testing.T) {
	runner := openPromptCacheHostRunner(t)
	ctx := t.Context()
	full := testcheck.Must(runner.Forward(ctx, []tokenizer.TokenID{1, 4}))(t)
	_, cache, err := runner.ForwardCached(ctx, []tokenizer.TokenID{1}, nil)
	testcheck.NoError(t, err)
	cache = testcheck.Must(runner.LoadCache(testcheck.Must(runner.SaveCache(cache))(t)))(t)
	incremental, cache, err := runner.ForwardCached(ctx, []tokenizer.TokenID{4}, cache)
	testcheck.NoError(t, err)
	if width := int(full.Shape.Dims[0]); cache.Tokens != 2 || !slices.Equal(incremental.Data, full.Data[len(full.Data)-width:]) {
		t.Fatalf("the loaded cache read on to %v over %d tokens, the full forward's last row is %v",
			incremental.Data, cache.Tokens, full.Data[len(full.Data)-width:])
	}
	shifted := testcheck.Must(runner.RemoveCacheRange(cache, 0, 1))(t)
	shifted = testcheck.Must(runner.LoadCache(testcheck.Must(runner.SaveCache(shifted))(t)))(t)
	if shifted.Tokens != 1 || shifted.Position != 2 {
		t.Fatalf("shifted cache count/position = %d/%d, want 1/2", shifted.Tokens, shifted.Position)
	}
	_, shifted, err = runner.ForwardCached(ctx, []tokenizer.TokenID{5}, shifted)
	testcheck.NoError(t, err)
	if shifted.Tokens != 2 || shifted.Position != 3 {
		t.Fatalf("appended shifted cache count/position = %d/%d, want 2/3", shifted.Tokens, shifted.Position)
	}
	// Six tokens after one past a context of two, or of five keeping the first token.
	for _, context := range []uint32{2, 5} {
		bounded := testcheck.Must(openFixtureRunnerWithResidency(t, testutil.HermeticLlamaGGUF(t, context), OpenOptions{}, recipe.ResidencyHostReference))(t)
		t.Cleanup(func() { _ = bounded.Close() })
		for _, shift := range []bool{false, true} {
			sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
			ids, _, err := bounded.Generate(ctx, "", modelapi.GenerateOptions{
				PromptTokenIDs: []tokenizer.TokenID{1}, MaxNewTokens: 6, ContinueAfterEOG: true, Sampler: sampler,
				ContextShift: shift, KeepTokens: 1,
			})
			if shift && (err != nil || len(ids) != 7) || !shift && err == nil {
				t.Fatalf("context=%d shift=%t generated %v, error %v", context, shift, ids, err)
			}
		}
	}
}

func assertDecodedTokensContinue(t *testing.T, runner *Runner) {
	t.Helper()
	prompt := []tokenizer.TokenID{1, 4, 5}
	const stopAfter, total = 3, 6
	generate := func(ids []tokenizer.TokenID, tokens int, cached bool, stop int) ([]tokenizer.TokenID, modelapi.PromptEvaluation, error) {
		t.Helper()
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		sampler := testcheck.Must(sampling.New(sampling.Config{}))(t)
		var evaluation modelapi.PromptEvaluation
		delivered := 0
		result, _, err := runner.Generate(ctx, "", modelapi.GenerateOptions{
			PromptTokenIDs: ids, MaxNewTokens: tokens, ContinueAfterEOG: true, CachePrompt: cached, Sampler: sampler,
			OnPromptEvaluated: func(value modelapi.PromptEvaluation) { evaluation = value },
			OnToken: func(modelapi.TokenEvent) error {
				if delivered++; delivered == stop {
					cancel(context.Canceled)
					return context.Cause(ctx)
				}
				return nil
			},
		})
		return result, evaluation, err
	}
	clearPromptCaches(t, runner)
	reference, _, err := generate(prompt, total, false, 0)
	if err != nil || len(reference) != len(prompt)+total {
		t.Fatalf("reference=%v err=%v", reference, err)
	}
	stopped, _, err := generate(prompt, total, true, stopAfter)
	if !errors.Is(err, context.Canceled) || !slices.Equal(stopped, reference[:len(prompt)+stopAfter]) {
		t.Fatalf("stopped=%v err=%v, want the first %d tokens of %v", stopped, err, stopAfter, reference)
	}
	continued, evaluation, err := generate(stopped, total-stopAfter, true, 0)
	if err != nil || !slices.Equal(continued, reference) {
		t.Fatalf("continued=%v err=%v, want %v", continued, err, reference)
	}
	if evaluation.Tokens != len(stopped) || evaluation.Cached != len(stopped)-1 {
		t.Fatalf("the continuation re-evaluated its context: %+v of %d tokens", evaluation, len(stopped))
	}
}

func openPromptCacheHostRunner(t *testing.T) *Runner {
	t.Helper()
	path := testutil.HermeticLlamaGGUF(t, 16)
	runner := testcheck.Must(openFixtureRunnerWithResidency(t, path, OpenOptions{}, recipe.ResidencyHostReference))(t)
	t.Cleanup(func() { _ = runner.Close() })
	return runner
}

type promptCacheGeneration struct {
	ids        []tokenizer.TokenID
	logits     [][]float32
	evaluation modelapi.PromptEvaluation
}

func generatePromptCacheFixture(t *testing.T, runner *Runner, prompt []tokenizer.TokenID, cached, cancel bool, minimum int) promptCacheGeneration {
	t.Helper()
	ctx, stop := context.WithCancelCause(t.Context())
	defer stop(nil)
	sampler, err := sampling.New(sampling.Config{})
	testcheck.NoError(t, err)
	var result promptCacheGeneration
	result.ids, _, err = runner.Generate(ctx, "", modelapi.GenerateOptions{
		PromptTokenIDs: prompt, MaxNewTokens: 4, ContinueAfterEOG: true,
		CachePrompt: cached, MinCacheReuse: minimum, Sampler: sampler,
		OnPromptEvaluated: func(value modelapi.PromptEvaluation) { result.evaluation = value },
		OnToken: func(event modelapi.TokenEvent) error {
			result.logits = append(result.logits, slices.Clone(event.Logits))
			if cancel {
				stop(context.Canceled)
				return context.Cause(ctx)
			}
			return nil
		},
	})
	if cancel {
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel error=%v", err)
		}
	} else if err != nil {
		t.Fatal(err)
	}
	return result
}

// promptReuseCase is a request read after the prompt [1 4 5] was cached and decoded (the fixture decodes token 2 after
// it): reads[capacity-1][stopped] is the tokens it reads from the cache, for a prompt cache of one or two entries and a
// warm-up that decoded all its tokens or stopped at its first. A decoded entry keeps only its last hidden row, so a
// request ending inside it reads its last token again; a prompt's entry keeps every row. The device path keeps
// several entries apart and trims a shared one only alone, so it reads these counts where device is set.
type promptReuseCase struct {
	next    []tokenizer.TokenID
	minimum int
	reads   [2][2]int
	device  bool
}

var promptReuseCases = []promptReuseCase{
	{next: []tokenizer.TokenID{1, 4, 5}, reads: [2][2]int{{2, 3}, {3, 3}}, device: true},
	{next: []tokenizer.TokenID{1, 4, 5, 6}, reads: [2][2]int{{3, 3}, {3, 3}}},
	{next: []tokenizer.TokenID{1, 4, 7}, reads: [2][2]int{{2, 2}, {2, 2}}},
	{next: []tokenizer.TokenID{1, 4}, reads: [2][2]int{{1, 1}, {2, 1}}},
	// Into the decoded tokens: the entry the decode kept, not the prompt's.
	{next: []tokenizer.TokenID{1, 4, 5, 2, 2}, reads: [2][2]int{{4, 3}, {4, 3}}},
	{next: []tokenizer.TokenID{1, 4, 5, 2, 7}, reads: [2][2]int{{4, 3}, {4, 3}}},
	// A request asking for more common tokens than any entry holds reads its prompt whole.
	{next: []tokenizer.TokenID{1, 4, 7}, minimum: 3},
}

// assertPromptCacheAfterDecode: a request read after the prompt was cached generates the tokens and logits of its cold
// read, reading from the cache the tokens promptReuseCases names (on the host, every case's; on the device, those
// marked), and the cache holds no more entries than its capacity.
func assertPromptCacheAfterDecode(t *testing.T, runner *Runner, host bool) {
	t.Helper()
	prompt := []tokenizer.TokenID{1, 4, 5}
	for _, capacity := range []int{1, 2} {
		runner.promptCacheCapacity = capacity
		for _, reuse := range promptReuseCases {
			next := reuse.next
			for stopped, cancelled := range []bool{false, true} {
				clearPromptCaches(t, runner)
				cold := generatePromptCacheFixture(t, runner, next, false, false, 0)
				generatePromptCacheFixture(t, runner, prompt, true, cancelled, 0)
				warm := generatePromptCacheFixture(t, runner, next, true, false, reuse.minimum)
				if !slices.Equal(cold.ids, warm.ids) {
					t.Fatalf("capacity=%d prompt=%v cancel=%t cold=%v reused=%v", capacity, next, cancelled, cold.ids, warm.ids)
				}
				if warm.evaluation.Tokens != len(next) || cold.evaluation.Cached != 0 {
					t.Fatalf("accounting cold=%+v warm=%+v", cold.evaluation, warm.evaluation)
				}
				if want := reuse.reads[capacity-1][stopped]; (host || reuse.device) && warm.evaluation.Cached != want {
					t.Fatalf("capacity=%d prompt=%v minimum=%d cancel=%t read %d tokens from the cache, want %d",
						capacity, next, reuse.minimum, cancelled, warm.evaluation.Cached, want)
				}
				if len(warm.logits) != 4 || len(cold.logits) != 4 {
					t.Fatal("incomplete token/logit comparison")
				}
				for token := range cold.logits {
					if len(cold.logits[token]) == 0 || len(warm.logits[token]) != len(cold.logits[token]) {
						t.Fatal("missing logits")
					}
					for index, want := range cold.logits[token] {
						// Same execution backend, independently cold prefill. The
						// existing hermetic device parity contract allows 2e-4.
						if delta := math.Abs(float64(warm.logits[token][index] - want)); math.IsNaN(delta) || delta > 2e-4 {
							t.Fatalf("prompt=%v token=%d logit=%d delta=%g", next, token, index, delta)
						}
					}
				}
				if len(heldForTest(runner).promptCaches) > capacity {
					t.Fatal("cache exceeded capacity")
				}
			}
		}
	}
	clearPromptCaches(t, runner)
	if len(heldForTest(runner).promptCaches) != 0 {
		t.Fatal("cache survived explicit clear")
	}
}

// clearPromptCaches releases every prompt cache an open runner retains.
//   - a cache whose release fails returns to the pool, so Close releases it
func clearPromptCaches(t *testing.T, runner *Runner) {
	t.Helper()
	held := testcheck.Must(runner.lockOpen())(t)
	caches := held.detachPromptCaches()
	runner.mu.Unlock()
	failed, err := releasePromptCaches(t.Context(), caches)
	if err != nil {
		runner.mu.Lock()
		held.promptCaches = append(held.promptCaches, failed...)
		runner.mu.Unlock()
		t.Fatal(err)
	}
}
