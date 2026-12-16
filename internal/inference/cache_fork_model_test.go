//go:build modeltest

package inference

import (
	"math"
	"slices"
	"testing"
	"time"

	"overgo/internal/modeltest"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// TestSealedCachePagesPreserveAppendAndDecodeParity exercises a wrapped
// sliding ring and a global prefix together on the served BF16 checkpoint.
func TestSealedCachePagesPreserveAppendAndDecodeParity(t *testing.T) {
	ctx := t.Context()
	r := testcheck.Must(openNativeFixtureRunner(t, modeltest.Directory(t, "gemma-4-12B-it"), OpenOptions{}))(t)
	defer func() { testcheck.NoError(t, r.Close()) }()
	r.mu.Lock()
	defer r.mu.Unlock()
	h := heldForTest(r)
	window, ring := r.cellRingWindow()
	if h.realizedProjections() != FreshProjections || window == 0 || ring == 0 {
		t.Fatal("expected native products and fresh prompt attention with sliding cells")
	}
	// Cross the ring once and leave one writable slot in the last page.
	ids := make([]tokenizer.TokenID, (ring+1)*tensor.CellPageCells-1)
	for i := range ids {
		ids[i] = tokenizer.TokenID(3 + (i*7+i/5)%int(r.spec.VocabularySize-3))
	}
	read := func(tokens []tokenizer.TokenID, past *deviceKVCache) *deviceKVCache {
		t.Helper()
		return testcheck.Must(h.forwardDeviceCachedModeLocked(ctx, deviceOutputLogits, tokens, past, nil))(t)
	}
	testcheck.Must(h.worker.ResetPeakBytes())(t)
	start := time.Now()
	base := read(ids, nil)
	defer func() { testcheck.NoError(t, base.Release(ctx)) }()
	first := time.Since(start)
	cells := base.storage.cells
	if cells == nil || cells.ringPages != ring || !cells.stale(1) || base.staleCells() {
		t.Fatal("expected a wrapped, live cache with its oldest prefix overwritten")
	}
	// Each physical pool is contiguous when the layouts agree, even
	// when the first logical page retained is in the middle of the pool.
	var pools, bytes uint64
	var global, sliding bool
	for layer, holds := range r.cellLayers {
		if holds {
			codes, scales := r.cellLayerBytes(layer)
			pages := uint64(len(ids)+tensor.CellPageCells-1) / tensor.CellPageCells
			if cells.layers[layer].ring {
				sliding = true
				pages = ring
			} else {
				global = true
			}
			pools += 2 * cellPoolHalves
			bytes += pages * tensor.CellPageCells * cellPoolHalves * (codes + scales)
		}
	}
	if !global || !sliding {
		t.Fatal("missing sliding or global layers")
	}
	before := testcheck.Must(h.worker.ExecutionStats())(t)
	start = time.Now()
	fork := testcheck.Must(h.forkAttentionCells(ctx, cells, base.Tokens, cells.capacity))(t)
	elapsed := time.Since(start)
	after := testcheck.Must(h.worker.ExecutionStats())(t)
	copies := after.DeviceToDeviceCopies - before.DeviceToDeviceCopies
	copied := after.DeviceToDeviceBytes - before.DeviceToDeviceBytes
	t.Logf("%d input tokens to logits %s, cache %d bytes, fork %s, %d copies of %d bytes total", len(ids), first, r.attentionCellBytes(cells.capacity), elapsed, copies, copied)
	if copies == 0 || copies > pools || copied != bytes {
		t.Errorf("fork made %d copies of %d bytes, want at most %d contiguous pools and exactly %d bytes", copies, copied, pools, bytes)
	}
	testcheck.NoError(t, fork.release(ctx))

	// Keep the first branch live, forcing the second to fork. Write a
	// different tail, trim it and replay across the same page boundary.
	tail := []tokenizer.TokenID{53, 37}
	one := read(tail, base)
	defer func() { testcheck.NoError(t, one.Release(ctx)) }()
	two := read([]tokenizer.TokenID{97, 61}, base)
	if two.storage == one.storage || two.storage.cells == one.storage.cells || slices.Equal(one.Logits, two.Logits) {
		t.Fatal("expected separate writable tails with different outputs")
	}
	testcheck.NoError(t, trimDeviceCacheSuffix(two, base.Tokens, r.program.Decode.Session, r.cacheType))
	replay := read(tail, two)
	testcheck.NoError(t, two.Release(ctx))
	defer func() { testcheck.NoError(t, replay.Release(ctx)) }()
	match := func(a, b *deviceKVCache) {
		t.Helper()
		if a.Tokens != b.Tokens || len(a.Logits) != int(r.spec.VocabularySize) || len(a.Logits) != len(b.Logits) {
			t.Fatal("incomplete branch outputs")
		}
		for i, x := range a.Logits {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) || math.Float32bits(x) != math.Float32bits(b.Logits[i]) {
				t.Fatalf("at %d tokens, logit %d changed from %g to %g", a.Tokens, i, x, b.Logits[i])
			}
		}
	}
	match(one, replay)
	start = time.Now()
	forced := []tokenizer.TokenID{41}
	next := read(forced, one)
	defer func() { testcheck.NoError(t, next.Release(ctx)) }()
	again := read(forced, replay)
	defer func() { testcheck.NoError(t, again.Release(ctx)) }()
	decode := time.Since(start)
	match(next, again)
	stats := testcheck.Must(h.worker.MemoryStats())(t)
	t.Logf("two forced decodes %s (%.2f tokens/s), peak-device-memory %d", decode, 2/decode.Seconds(), stats.PeakBytes)
}
