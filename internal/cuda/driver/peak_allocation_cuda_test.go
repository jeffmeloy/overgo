package driver

import (
	"overgo/internal/devicestats"
	"testing"
)

// TestMemoryPeakAllocationNamesCrossing pins the diagnostic
// instrumentation: MemoryStats reports the size of the allocation that
// last raised the peak and the largest live allocation, so a
// peak-over-budget measurement points at one nameable buffer rather
// than a diffuse total. Freeing below the peak leaves the crossing
// size intact; a reset clears it.
func TestMemoryPeakAllocationNamesCrossing(t *testing.T) {
	lib := &Library{}
	lib.accountAllocation(0x1000, 4096, ordinary)  // baseline
	lib.accountAllocation(0x2000, 1<<20, ordinary) // crosses: sets peak at 4096+1MiB
	lib.accountFree(0x1000)                        // drop below the peak
	lib.accountAllocation(0x3000, 512, ordinary)   // stays under the high-water
	stats := lib.MemoryStats()
	if stats.PeakAllocationBytes != 1<<20 {
		t.Fatalf("peak allocation = %d, want the 1MiB buffer that crossed the high-water", stats.PeakAllocationBytes)
	}
	if stats.PeakBytes != 4096+(1<<20) {
		t.Fatalf("peak = %d, want 4096+1MiB set at the crossing", stats.PeakBytes)
	}
	if stats.CurrentBytes != (1<<20)+512 {
		t.Fatalf("current = %d, want 1MiB+512 after the free", stats.CurrentBytes)
	}
	if stats.LargestLiveBytes != 1<<20 {
		t.Fatalf("largest live = %d, want 1MiB", stats.LargestLiveBytes)
	}
	// The peak ledger is the size histogram AT the crossing: the freed
	// 4096 baseline is still in it, and the post-peak 512 allocation is
	// not -- the snapshot is peak-time evidence, not the live view.
	if len(stats.PeakLedger) != 2 ||
		stats.PeakLedger[0] != (devicestats.AllocationSizeClass{Bytes: 1 << 20, Count: 1}) ||
		stats.PeakLedger[1] != (devicestats.AllocationSizeClass{Bytes: 4096, Count: 1}) {
		t.Fatalf("peak ledger = %+v, want the crossing-time histogram largest-first", stats.PeakLedger)
	}
	lib.ResetPeakBytes()
	reset := lib.MemoryStats()
	if reset.PeakAllocationBytes != 0 || reset.PeakBytes != reset.CurrentBytes || len(reset.PeakLedger) != 0 {
		t.Fatalf("reset stats = %+v, want the crossing and its ledger cleared to the live floor", reset)
	}
}

// TestExpertPeakAccounting holds each peak to the live ledger at its own crossing, across frees and phase changes.
func TestExpertPeakAccounting(t *testing.T) {
	lib := &Library{}
	defer lib.forgetAllocations()
	check := func(raw, experts, working uint64) {
		t.Helper()
		stats := lib.MemoryStats()
		if stats.PeakBytes != raw || stats.ExpertBytes != experts || stats.PeakWithoutFillingExperts != working {
			t.Fatalf("ledger %+v, want peak %d, live experts %d, peak without filling slots %d", stats, raw, experts, working)
		}
	}
	lib.accountAllocation(1, 30, fixedExperts)
	lib.accountAllocation(2, 60, ordinary)
	check(90, 30, 0)
	lib.accountFree(2)
	lib.accountAllocation(2, 100, fillingExperts)
	check(130, 130, 90)
	lib.accountFree(2)
	lib.accountAllocation(2, 70, ordinary)
	check(130, 30, 100)
	lib.accountAllocation(3, 20, fillingExperts)
	lib.accountFree(2)
	if ended := lib.ResetPeakBytes(); ended.PeakWithoutFillingExperts != 100 {
		t.Fatalf("lost peak at reset: %+v", ended)
	}
	check(50, 50, 30)
	lib.forgetAllocations()
	check(50, 0, 30)
	lib.ResetPeakBytes()
	lib.accountAllocation(3, 80, ordinary)
	check(80, 0, 0)
}
