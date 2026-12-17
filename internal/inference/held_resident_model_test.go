//go:build modeltest

package inference

import (
	"math"
	"slices"
	"testing"
	"time"

	"overgo/internal/dataroot"
	"overgo/internal/modelapi"
	"overgo/internal/recipe"
	"overgo/internal/sampling"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestHeldResidentReplay checks that two different continuations of a live
// prefix keep one placement through the first decode and repeat every logit.
func TestHeldResidentReplay(t *testing.T) {
	r := openHeldFlashNext(t)
	replayResidentBranches(t, r, false)
	replayFlashNextPrompt(t, r)
	replayFirstWindowFeedback(t, r)
}

// TestFlashNextAdaptiveReadsMatchResidentThroughNextDecode keeps the forced
// resident replay as both controls for the two streamed continuation orders.
func TestFlashNextAdaptiveReadsMatchResidentThroughNextDecode(t *testing.T) {
	replayResidentBranches(t, openHeldFlashNext(t), true)
}

func openHeldFlashNext(t *testing.T) *Runner {
	t.Helper()
	roots := testcheck.Must(dataroot.Resolve())(t)
	model := roots.ResolveModelPath(strataRoundModel)
	requireFlashNext(t, model)
	r := testcheck.Must(openFixtureRunnerWithResidency(t, model, OpenOptions{HoldExperts: true}, recipe.ResidencyHybridNative))(t)
	t.Cleanup(func() { testcheck.NoError(t, r.Close()) })
	return r
}

func replayResidentBranches(t *testing.T, r *Runner, compareStream bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	h := heldForTest(r)
	ctx := t.Context()
	const capacity = 8192
	// Just past three worst-case selections including the next decode.
	pages := uint32(tensor.QSASelectionPages(int64(tensor.QSASelectionWidth(capacity))))
	prefix := make([]tokenizer.TokenID, 3*pages*tensor.QSABlockCells+1)
	for i := range prefix {
		prefix[i] = tokenizer.TokenID(3 + (i*7+i/5)%int(r.spec.VocabularySize-3))
	}
	if compareStream {
		h.qsaStreamed, h.qsaStreamedContext = true, capacity
	}
	expected := h.qsaSequenceCapacity(uint32(len(prefix)))
	output := testcheck.Must(compileDeviceOutputPlan(deviceOutputLogits, 0, r.spec.VocabularySize))(t)
	var placed []bool
	read := func(turn int, stream, reverse bool) [][]float32 {
		t.Helper()
		_, err := releasePromptCaches(ctx, h.detachPromptCaches())
		testcheck.NoError(t, err)
		if compareStream {
			h.qsaRing = capacity
			if stream {
				h.qsaRing = (3*pages - 1) * tensor.QSABlockCells
			}
		}
		testcheck.Must(h.worker.ResetPeakBytes())(t)
		checkPlacement := func(row int) {
			t.Helper()
			now := strataPlacement(r)
			if !slices.Contains(now, true) {
				t.Fatal("no device experts to hold")
			}
			if placed == nil {
				placed = now
			} else if !slices.Equal(placed, now) {
				t.Errorf("placement changed after the first prompt at turn %d read %d", turn, row)
			}
		}
		defer func() {
			testcheck.NoError(t, h.releaseQSAStage(ctx))
			testcheck.NoError(t, h.freeQSASession(ctx))
		}()
		var logits [][]float32
		step := func(tokens []tokenizer.TokenID, past *deviceKVCache) *deviceKVCache {
			t.Helper()
			plan := output
			if len(tokens) > 1 {
				plan = h.promptReadPlan(plan, len(tokens))
			}
			start := time.Now()
			next := testcheck.Must(h.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{Tokens: tokens, Past: past}}, plan))(t)[0]
			elapsed := time.Since(start)
			memory := testcheck.Must(h.worker.MemoryStats())(t)
			metrics := testcheck.Must(h.cuda.Metrics(ctx))(t)
			t.Logf("turn %d stream %t rows %d time to logits %s peak-device-memory %d live %d experts %d pool %d idle %d graphs %d", turn, stream, len(tokens), elapsed, memory.PeakBytes, memory.CurrentBytes, memory.ExpertBytes, metrics.PoolTotalBytes, metrics.PoolRetainedBytes, metrics.GraphCaptures)
			if past != nil && past.storage != next.storage {
				t.Errorf("copied the live prefix at turn %d read %d", turn, len(logits)+1)
			}
			if len(next.Logits) != int(h.spec.VocabularySize) {
				t.Fatalf("got %d logits, want %d", len(next.Logits), h.spec.VocabularySize)
			}
			logits = append(logits, slices.Clone(next.Logits))
			checkPlacement(len(logits))
			return next
		}
		base := step(prefix, nil)
		defer func() { testcheck.NoError(t, base.Release(ctx)) }()
		if base.storage.qsa == nil || base.storage.qsa.capacity != expected || (base.storage.qsa.slots != 0) != stream ||
			(h.qsaStage != nil) != stream || compareStream && h.qsaSession != base.storage.qsa {
			t.Fatalf("expected %d cells, streamed %t", expected, stream)
		}
		suffixes := [][]tokenizer.TokenID{{53, 37}, {97, 61, 67}}
		if reverse {
			slices.Reverse(suffixes)
		}
		for _, suffix := range suffixes {
			testcheck.NoError(t, h.releaseQSAStage(ctx))
			chunk := step(suffix, base)
			if (h.qsaStage != nil) != (stream && len(suffix) == 3) {
				t.Fatalf("unexpected staging for %d rows, streamed %t", len(suffix), stream)
			}
			next := step([]tokenizer.TokenID{41}, chunk)
			testcheck.NoError(t, next.Release(ctx))
			testcheck.NoError(t, chunk.Release(ctx))
		}
		if reverse {
			logits[1], logits[2], logits[3], logits[4] = logits[3], logits[4], logits[1], logits[2]
		}
		return logits
	}
	cold := read(0, false, false)
	match := func(turn int, warm [][]float32) {
		t.Helper()
		for row := range cold {
			count := 0
			var largest float64
			for token, x := range cold[row] {
				y := warm[row][token]
				if math.Float32bits(x) != math.Float32bits(y) || math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
					count++
					largest = max(largest, math.Abs(float64(x)-float64(y)))
				}
			}
			if count != 0 {
				t.Errorf("turn %d read %d: %d/%d different logits, max absolute delta %g", turn, row, count, len(cold[row]), largest)
			}
		}
	}
	if compareStream {
		match(1, read(1, true, false))
		match(2, read(2, true, true))
	}
	match(3, read(3, false, false))
}

func flashNextTurn(t *testing.T, r *Runner) []tokenizer.TokenID {
	t.Helper()
	start, ok := r.vocab.ID(chatMLStart)
	if !ok {
		t.Fatal("missing chat boundary")
	}
	history := make([]tokenizer.TokenID, promptBoundaryTokens)
	for i := range history {
		history[i] = tokenizer.TokenID(3 + i%37)
	}
	return append(history, start, 53, 37, 97, 61, 67)
}

// replayFlashNextPrompt checks regeneration on the same resident runner as
// the branch comparison. A logits request leaves no greedy selection.
func replayFlashNextPrompt(t *testing.T, r *Runner) {
	t.Helper()
	prompt := flashNextTurn(t, r)
	run := func(greedy, cache bool, want int) (tokenizer.TokenID, []float32) {
		t.Helper()
		var first time.Duration
		var row []float32
		cached := -1
		clock := time.Now()
		ids, _, err := r.Generate(t.Context(), "", modelapi.GenerateOptions{
			PromptTokenIDs: prompt, MaxNewTokens: 1, DeviceGreedy: greedy, CachePrompt: cache,
			Sampler:           testcheck.Must(sampling.New(sampling.Config{Temperature: 0}))(t),
			OnPromptEvaluated: func(e modelapi.PromptEvaluation) { cached = e.Cached },
			OnToken: func(event modelapi.TokenEvent) error {
				first = time.Since(clock)
				row = slices.Clone(event.Logits)
				return nil
			},
		})
		testcheck.NoError(t, err)
		t.Logf("greedy %t, cached %d of %d, first-output %s", greedy, cached, len(prompt), first)
		if cached != want || first == 0 || len(ids) != len(prompt)+1 {
			t.Fatalf("cached %d, want %d, tokens %d, first-output %s", cached, want, len(ids), first)
		}
		return ids[len(prompt)], row
	}
	// A different preceding prompt changes the forecast for the first
	// read. The next read has the same inputs and must keep all its bits.
	cold, full := run(false, false, 0)
	again, second := run(false, false, 0)
	check := func(label string, id tokenizer.TokenID, row, expected []float32) {
		t.Helper()
		if id != cold || len(row) != int(r.spec.VocabularySize) || len(expected) != len(row) {
			t.Fatalf("%s: token %d, want %d, logits %d/%d", label, id, cold, len(row), len(expected))
		}
		for i, x := range row {
			if math.Float32bits(x) != math.Float32bits(expected[i]) || math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatalf("%s: logit %d = %g, want %g", label, i, x, expected[i])
			}
		}
	}
	check("cold repeat", again, second, full)
	// Cache creation splits off the final turn. Compare the same split's
	// logits on replay and the chosen token across both read geometries.
	first, split := run(false, true, 0)
	greedy, _ := run(true, true, promptBoundaryTokens)
	replayed, row := run(false, true, promptBoundaryTokens)
	if first != cold || greedy != cold {
		t.Fatalf("cache creation selected %d, greedy replay %d, uncached %d", first, greedy, cold)
	}
	check("regeneration", replayed, row, split)
}
