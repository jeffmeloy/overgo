//go:build modeltest

package thoughtbank

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/hfbpe"
	"overgo/internal/testcheck"
)

// TestFractalePrefillLeadership holds Fractale's cache-building prefill to the token-by-token reference and the full
// forward, logit for logit, and its cache's next step to theirs, and logs the three walls and the cache's speedup: how
// much faster the cache runs is the scorecard's to measure, not a level a test holds (TestNoTestAssertsACalibratedNumber).
func TestFractalePrefillLeadership(t *testing.T) {
	modelDirectory := fractaleDirectory(t)
	checkpoint := filepath.Join(modelDirectory, "model.pt")
	if _, err := os.Stat(checkpoint); err != nil {
		t.Fatalf("Fractale checkpoint unavailable: %v", err)
	}
	weights, config, err := LoadCheckpoint(checkpoint)
	testcheck.NoError(t, err)
	tokenizer, err := hfbpe.Load(modelDirectory)
	testcheck.NoError(t, err)
	encoded, err := tokenizer.Encode("def fibonacci(n):")
	testcheck.NoError(t, err)
	ids := make([]int32, len(encoded))
	for index, token := range encoded {
		ids[index] = int32(token)
	}
	memory := make([]float32, config.MemSeedSlots*config.MemDim)

	// Each path is run once before it is timed. The three walls below are
	// logged against one another, and a first-touch measurement of one
	// against a warmed measurement of another compares their page faults and
	// allocator state rather than their work.
	if _, _, err := FastWeightBankLMDecodeInit(weights, ids, memory, config.MemSeedSlots); err != nil {
		t.Fatal(err)
	}
	if _, _, err := tokenPrefillReference(weights, ids, memory, config.MemSeedSlots); err != nil {
		t.Fatal(err)
	}
	if _, err := FastWeightBankLMForward(ids, memory, config.MemSeedSlots, weights); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	state, logits, err := FastWeightBankLMDecodeInit(weights, ids, memory, config.MemSeedSlots)
	prefillWall := time.Since(start)
	testcheck.NoError(t, err)
	start = time.Now()
	legacyState, legacyLogits, err := tokenPrefillReference(weights, ids, memory, config.MemSeedSlots)
	legacyWall := time.Since(start)
	testcheck.NoError(t, err)
	start = time.Now()
	full, err := FastWeightBankLMForward(ids, memory, config.MemSeedSlots, weights)
	fullWall := time.Since(start)
	testcheck.NoError(t, err)
	fullLogits := full.Logits[(len(ids)-1)*weights.VocabSize:]
	if delta := max(testcheck.MaxAbsDiff(logits, legacyLogits), testcheck.MaxAbsDiff(logits, fullLogits)); delta != 0 {
		t.Fatalf("prefill max logit delta %.3e", delta)
	}

	next := int32(argmaxLogit(logits))
	cachedNext, err := FastWeightBankLMDecodeStep(state, next)
	testcheck.NoError(t, err)
	legacyNext, err := FastWeightBankLMDecodeStep(legacyState, next)
	testcheck.NoError(t, err)
	continued := append(append([]int32(nil), ids...), next)
	full = testcheck.Must(FastWeightBankLMForward(continued, memory, config.MemSeedSlots, weights))(t)
	fullNext := full.Logits[(len(continued)-1)*weights.VocabSize:]
	continuationDelta := max(testcheck.MaxAbsDiff(cachedNext, legacyNext), testcheck.MaxAbsDiff(cachedNext, fullNext))
	speedup := float64(legacyWall) / float64(prefillWall)
	t.Logf("Fractale matched prefill: prompt=%d full-cache=%s token-cache=%s full-only=%s cache-speedup=%.2fx continuation_delta=%.3e",
		len(ids), prefillWall, legacyWall, fullWall, speedup, continuationDelta)
	if continuationDelta != 0 {
		t.Fatalf("prefilled cache continuation delta %.3e", continuationDelta)
	}
}

func tokenPrefillReference(weights *FastWeightBankLMWeights, ids []int32, memory []float32, slots int) (*FastWeightBankLMDecodeState, []float32, error) {
	state := &FastWeightBankLMDecodeState{
		w: weights, bank: memory, slots: slots,
		layers: make([]*fwbAttnLayerCache, len(weights.Blocks)),
	}
	for layer, block := range weights.Blocks {
		state.layers[layer] = newFwbAttnLayerCache(block.Attn)
	}
	var logits []float32
	for _, id := range ids {
		var err error
		logits, err = state.stepToken(id)
		if err != nil {
			return nil, nil, err
		}
	}
	return state, logits, nil
}

// TestFractaleIncrementalLeadership holds Fractale's incremental decode to the repeated full forward, token for token and
// within 2e-5 a logit, and logs both walls and the speedup, which is the scorecard's to measure
// (TestNoTestAssertsACalibratedNumber).
func TestFractaleIncrementalLeadership(t *testing.T) {
	modelDirectory := fractaleDirectory(t)
	checkpoint := filepath.Join(modelDirectory, "model.pt")
	if _, err := os.Stat(checkpoint); err != nil {
		t.Fatalf("Fractale checkpoint unavailable: %v", err)
	}
	weights, config, err := LoadCheckpoint(checkpoint)
	testcheck.NoError(t, err)
	tokenizer, err := hfbpe.Load(modelDirectory)
	testcheck.NoError(t, err)
	encoded, err := tokenizer.Encode("def fibonacci(n):")
	testcheck.NoError(t, err)
	ids := make([]int32, len(encoded))
	for index, token := range encoded {
		ids[index] = int32(token)
	}
	memory := make([]float32, config.MemSeedSlots*config.MemDim)

	candidatePrefillStart := time.Now()
	state, candidateLogits, err := FastWeightBankLMDecodeInit(weights, ids, memory, config.MemSeedSlots)
	testcheck.NoError(t, err)
	candidatePrefill := time.Since(candidatePrefillStart)
	baselinePrefillStart := time.Now()
	baseline, err := FastWeightBankLMForward(ids, memory, config.MemSeedSlots, weights)
	testcheck.NoError(t, err)
	baselinePrefill := time.Since(baselinePrefillStart)
	baselineLogits := baseline.Logits[(len(ids)-1)*weights.VocabSize:]
	if delta := testcheck.MaxAbsDiff(candidateLogits, baselineLogits); delta > 2e-5 {
		t.Fatalf("prefill max logit delta %.3e", delta)
	}

	const steps = 6
	var candidateWall, baselineWall time.Duration
	var worst float64
	generated := make([]int, 0, steps)
	for range steps {
		next := argmaxLogit(candidateLogits)
		if next != argmaxLogit(baselineLogits) {
			t.Fatalf("argmax differs at generated position %d", len(generated))
		}
		generated = append(generated, next)
		ids = append(ids, int32(next))

		candidateStart := time.Now()
		candidateLogits, err = FastWeightBankLMDecodeStep(state, int32(next))
		candidateWall += time.Since(candidateStart)
		testcheck.NoError(t, err)
		baselineStart := time.Now()
		baseline, err = FastWeightBankLMForward(ids, memory, config.MemSeedSlots, weights)
		baselineWall += time.Since(baselineStart)
		testcheck.NoError(t, err)
		baselineLogits = baseline.Logits[(len(ids)-1)*weights.VocabSize:]
		worst = max(worst, testcheck.MaxAbsDiff(candidateLogits, baselineLogits))
	}
	completion := tokenizer.Decode(generated)
	speedup := float64(baselineWall) / float64(candidateWall)
	t.Logf("Fractale matched decode: prompt=%d steps=%d completion=%q prefill incremental=%s full=%s decode incremental=%s repeated-full=%s speedup=%.2fx max_delta=%.3e",
		len(encoded), steps, completion, candidatePrefill, baselinePrefill, candidateWall, baselineWall, speedup, worst)
	if worst > 2e-5 {
		t.Fatalf("decode max logit delta %.3e exceeds 2e-5", worst)
	}
}
