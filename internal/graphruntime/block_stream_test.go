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

// The 7 GiB stack has 23 fixed layers and two staging slots. All seven
// uploads must stay ordered and have resident work ahead of them.
func TestBlockStreamInterleaving(t *testing.T) {
	const layers = 30
	for fit := 1; fit <= layers; fit++ {
		p := testcheck.Must(DeriveStreamPlan(layers, 256, uint64(fit)*256))(t)
		b := BlockStreamer{Plan: p, interleave: true}
		var resident, streamed int
		previous := -1
		for layer := range layers {
			i := b.index(layer)
			if i < p.ResidentBlocks {
				if i != resident {
					t.Fatalf("fit %d layer %d: resident slot %d, want %d", fit, layer, i, resident)
				}
				resident++
			} else {
				if i != p.ResidentBlocks+streamed || layer-previous < layers/p.StreamedBlocks {
					t.Fatalf("fit %d layer %d: upload slot %d after layer %d", fit, layer, i, previous)
				}
				previous = layer
				streamed++
			}
		}
		if resident != p.ResidentBlocks || streamed != p.StreamedBlocks {
			t.Fatalf("counts %d/%d for %+v", resident, streamed, p)
		}
	}
}
