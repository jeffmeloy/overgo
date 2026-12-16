//go:build modeltest

package inference

import (
	"crypto/sha256"
	"math"
	"slices"
	"testing"
	"time"

	"overgo/internal/cuda/executor"
	"overgo/internal/tensor"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// flashNextPrefix reads only the complete pages before the final turn.
// Resident cells have an identity page table. Hash each region separately
// to locate the first layer that changes without retaining whole caches.
func flashNextPrefix(t *testing.T, h heldRunner, cells *qsaCells) [][sha256.Size]byte {
	t.Helper()
	const pages = promptBoundaryTokens / tensor.QSABlockCells
	if cells == nil || cells.slots != 0 || pages*tensor.QSABlockCells != promptBoundaryTokens {
		t.Fatal("expected a page-aligned resident prefix")
	}
	var reads []executor.DeviceBytes
	for layer, c := range cells.layers {
		if !h.holdsQSA(layer) {
			continue
		}
		reads = append(reads,
			executor.DeviceBytes{Pointer: c.keyCodes.Pointer, Data: make([]byte, pages*qsaCodePageBytes)},
			executor.DeviceBytes{Pointer: c.valueCodes.Pointer, Data: make([]byte, pages*qsaCodePageBytes)},
			executor.DeviceBytes{Pointer: c.keyScales.Pointer, Data: make([]byte, pages*qsaScalePageBytes)},
			executor.DeviceBytes{Pointer: c.valueScales.Pointer, Data: make([]byte, pages*qsaScalePageBytes)})
	}
	if len(reads) == 0 || len(reads) != h.qsaLayerCount()*qsaHostRegions {
		t.Fatalf("got %d regions for %d QSA layers", len(reads), h.qsaLayerCount())
	}
	testcheck.NoError(t, h.cuda.ReadDeviceBytes(t.Context(), reads))
	digests := make([][sha256.Size]byte, len(reads))
	for i, read := range reads {
		digests[i] = sha256.Sum256(read.Data)
	}
	return digests
}

// TestPrefillEvidenceBindsPromptMaskCacheAndPrecision checks a retained
// recurrent boundary against fresh chunks with the same visible history.
func TestPrefillEvidenceBindsPromptMaskCacheAndPrecision(t *testing.T) {
	r := openHeldFlashNext(t)
	r.mu.Lock()
	defer r.mu.Unlock()
	ctx, h := t.Context(), heldForTest(r)
	output := testcheck.Must(compileDeviceOutputPlan(deviceOutputLogits, 0, r.spec.VocabularySize))(t)
	type reading struct {
		rows   [2][]float32
		prefix [][sha256.Size]byte
	}
	var placement []bool
	var boundary *deviceKVCache
	defer func() { testcheck.NoError(t, boundary.Release(ctx)) }()
	read := func(ids []tokenizer.TokenID, width int, keep bool, past *deviceKVCache) reading {
		t.Helper()
		h.promptChunkTokens = width
		cached := 0
		if past != nil {
			cached = int(past.Tokens)
		}
		testcheck.Must(h.worker.ResetPeakBytes())(t)
		start := time.Now()
		prompt, history, err := h.readDevicePromptLocked(ctx, output, ids, cached, 1, past, nil, keep)
		first := time.Since(start)
		testcheck.NoError(t, err)
		defer func() { testcheck.NoError(t, prompt.Release(ctx)) }()
		if history != nil {
			boundary = history
		}
		if (history != nil) != keep || keep && history.Tokens != promptBoundaryTokens || int(prompt.Tokens) != len(ids) {
			t.Fatalf("incorrect turn boundary for width %d, cached %d, keep %t", width, cached, keep)
		}
		cells := prompt.storage.qsa
		if cells == nil || cells.capacity != h.qsaSequenceCapacity(uint32(len(ids)+1)) {
			t.Fatal("unexpected QSA capacity")
		}
		var got reading
		got.rows[0] = slices.Clone(prompt.Logits)
		start = time.Now()
		next := testcheck.Must(h.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{{Tokens: []tokenizer.TokenID{41}, Past: prompt}}, output))(t)[0]
		elapsed := time.Since(start)
		defer func() { testcheck.NoError(t, next.Release(ctx)) }()
		got.rows[1] = slices.Clone(next.Logits)
		stats := testcheck.Must(h.worker.MemoryStats())(t)
		t.Logf("width %d cached %d keep %t to logits %s (%.1f input tokens/s) forced decode %s peak-device-memory %d", width, cached, keep, first, float64(len(ids)-cached)/first.Seconds(), elapsed, stats.PeakBytes)
		where := strataPlacement(r)
		if placement == nil && slices.Contains(where, true) {
			placement = where
		} else if !slices.Equal(placement, where) {
			t.Fatal("expected one held expert placement")
		}
		got.prefix = flashNextPrefix(t, h, cells)
		return got
	}
	compare := func(label string, a, b reading, exact bool) {
		t.Helper()
		changed, first := 0, -1
		for i, digest := range a.prefix {
			if digest != b.prefix[i] {
				if changed == 0 {
					first = i / qsaHostRegions
				}
				changed++
			}
		}
		t.Logf("%s changed %d/%d prefix regions, first QSA layer index %d", label, changed, len(a.prefix), first)
		if exact && changed != 0 {
			t.Errorf("%s changed cached codes or scales", label)
		}
		for i, x := range a.rows {
			y := b.rows[i]
			if len(x) != int(r.spec.VocabularySize) || len(y) != len(x) {
				t.Fatalf("%s row %d logit counts %d and %d", label, i, len(x), len(y))
			}
			var worst float64
			count := 0
			for j, v := range x {
				delta := math.Abs(float64(v) - float64(y[j]))
				if math.IsNaN(delta) || math.IsInf(delta, 0) {
					t.Fatalf("%s row %d nonfinite logit %d", label, i, j)
				}
				worst = max(worst, delta)
				if math.Float32bits(v) != math.Float32bits(y[j]) {
					count++
				}
			}
			t.Logf("%s row %d changed %d/%d max %g tokens %d vs %d", label, i, count, len(x), worst, slices.Index(x, slices.Max(x)), slices.Index(y, slices.Max(y)))
			if exact && count != 0 {
				t.Errorf("%s changed logits at row %d", label, i)
			}
		}
	}
	ids := flashNextTurn(t, r)
	other := append(slices.Clone(ids[:promptBoundaryTokens+1]), 141, 350, 267, 7, 19)
	whole := read(ids, devicePromptChunkTokens, false, nil)
	split := read(ids, promptBoundaryTokens, false, nil)
	// A different batch can change the arithmetic of a routed expert.
	// Record this separately from a replay of identical reads.
	compare("chunk width", whole, split, false)
	compare("whole repeat", whole, read(ids, devicePromptChunkTokens, false, nil), true)
	alternate := read(other, promptBoundaryTokens, false, nil)
	if !slices.Equal(split.prefix, alternate.prefix) || slices.Equal(split.rows[0], alternate.rows[0]) {
		t.Fatal("the new turn must change the response and preserve the sealed history")
	}
	compare("save history", split, read(ids, devicePromptChunkTokens, true, nil), true)
	compare("new turn", alternate, read(other, devicePromptChunkTokens, false, boundary), true)
	compare("regenerate", split, read(ids, devicePromptChunkTokens, false, boundary), true)
}
