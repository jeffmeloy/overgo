package main

import (
	"testing"

	"overgo/internal/devicestats"
)

// TestRetainedBudgetReconciliation exercises the retained-byte budget that
// governs the E4B device guard, without a device. Every named owner is summed
// into the attribution, the budget is the loaded footprint plus those owners
// plus the unsurfaced share, retention within that share is accepted as fully
// attributed, and retention past it -- an untracked context-scaled buffer --
// is rejected. The device test proves the same budget on the real artifact.
func TestRetainedBudgetReconciliation(t *testing.T) {
	memory := devicestats.DeviceMemory{
		Owners: []devicestats.DeviceMemoryOwner{
			{Name: "weights", Bytes: 14 << 30},
			{Name: "activations", Bytes: 7 << 30},
			{Name: "matmul staging", Bytes: 1 << 28},
			{Name: "attention scores", Bytes: 1 << 28},
			{Name: "quantized input staging", Bytes: 1 << 27},
			{Name: "KV cache and buffers", Bytes: 4 << 30},
		},
	}
	owners := attributedOwners(memory)
	wantOwners := uint64(7<<30) + (1 << 28) + (1 << 28) + (1 << 27) + (4 << 30)
	if owners != wantOwners {
		t.Fatalf("attributedOwners=%d want %d", owners, wantOwners)
	}
	const footprint = 14 << 30
	budget := retainedBudget(footprint, memory)
	if want := uint64(footprint) + owners + footprint/reconcileFootprintShare; budget != want {
		t.Fatalf("retainedBudget=%d want %d", budget, want)
	}
	// Fully attributed retention (footprint plus owners, no unaccounted bytes)
	// fits, and the unsurfaced share is headroom above it.
	if within := uint64(footprint) + owners + footprint/reconcileFootprintShare/2; within > budget {
		t.Fatalf("within-share retention %d rejected by budget %d", within, budget)
	}
	// A buffer beyond the unsurfaced share is untracked and must be rejected.
	if beyond := uint64(footprint) + owners + footprint/reconcileFootprintShare + (1 << 30); beyond <= budget {
		t.Fatalf("untracked retention %d accepted by budget %d", beyond, budget)
	}
}

// reconcileFootprintShare bounds the retained device bytes not individually
// surfaced -- graph exec nodes, the loaded module and allocation alignment --
// to this share of the loaded model footprint. An eighth is far tighter than
// any real retention regression (the E4B ladder grew by ~25 GB, roughly 14x a
// 14 GB model's eighth) yet absorbs the small unsurfaced constants.
const reconcileFootprintShare = 8

// attributedOwners sums the executor's retained device memory outside the
// loaded model footprint: arena workspace, cuBLAS matmul and attention-score
// staging, Q8 activation staging, and the buffer pool's total driver residency.
func attributedOwners(m devicestats.DeviceMemory) uint64 {
	var total uint64
	for _, owner := range m.Owners {
		if owner.Name != "weights" {
			total += owner.Bytes
		}
	}
	return total
}

// retainedBudget is the explicit retained-byte budget: the loaded model
// footprint, plus every named executor owner, plus the unsurfaced share. A
// device retention within it is fully attributed.
func retainedBudget(footprint uint64, m devicestats.DeviceMemory) uint64 {
	return footprint + attributedOwners(m) + footprint/reconcileFootprintShare
}
