package graphruntime

import (
	"math"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/testcheck"
)

func TestStreamPlanBoundsEveryStagingSlot(t *testing.T) {
	const count, size = 6, 256
	for _, tc := range []struct{ fit, resident, slots int }{
		{1, 0, 1}, {2, 0, 2}, {5, 3, 2}, {6, 6, 0}, {8, 6, 0},
	} {
		budget := uint64(tc.fit*size + size - 1)
		p := testcheck.Must(DeriveStreamPlan(count, size, budget))(t)
		if p.ResidentBlocks != tc.resident || p.StreamedBlocks != count-tc.resident || p.StagingSlots != tc.slots || p.PeakBytes > budget {
			t.Fatalf("fit %d: %+v", tc.fit, p)
		}
		b := BlockStreamer{Plan: p, base: size}
		for i := range count {
			ptr := b.slot(i)
			if ptr < b.base || uint64(ptr-b.base)+size > p.PeakBytes {
				t.Fatalf("block %d past allocation: %d", i, ptr)
			}
			if i >= tc.resident && ptr < b.base+driver.DevicePtr(tc.resident*size) || i > 0 && tc.slots != 1 && ptr == b.slot(i-1) {
				t.Fatalf("block %d overwrites a live block in %+v", i, p)
			}
		}
	}
	for _, bytes := range []uint64{0, size + 1, math.MaxUint64} {
		if _, err := DeriveStreamPlan(count, bytes, size); err == nil {
			t.Fatalf("admitted %d-byte block into %d", bytes, size)
		}
	}
}
