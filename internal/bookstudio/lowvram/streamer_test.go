package lowvram

import (
	"context"
	"math"
	"sync"
	"testing"
)

type trackedTransfer struct {
	mu           sync.Mutex
	blockBytes   int64
	liveBytes    int64
	peakBytes    int64
	budgetBytes  int64
	residentSet  map[int]bool
	stagedSlots  map[int]int
	prefetchCnt  int
	overBudget   bool
}

func newTrackedTransfer(blockBytes, budgetBytes int64) *trackedTransfer {
	return &trackedTransfer{
		blockBytes:  blockBytes,
		budgetBytes: budgetBytes,
		residentSet: map[int]bool{},
		stagedSlots: map[int]int{},
	}
}

func (tr *trackedTransfer) LoadResident(ctx context.Context, idx int) (int, error) {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	tr.residentSet[idx] = true
	tr.liveBytes += tr.blockBytes
	if tr.liveBytes > tr.peakBytes {
		tr.peakBytes = tr.liveBytes
	}
	if tr.liveBytes > tr.budgetBytes {
		tr.overBudget = true
	}
	return idx, nil
}

func (tr *trackedTransfer) PrefetchStage(ctx context.Context, idx int, slot int) (int, error) {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	tr.prefetchCnt++
	if _, existed := tr.stagedSlots[slot]; !existed {
		tr.liveBytes += tr.blockBytes
	}
	tr.stagedSlots[slot] = idx
	if tr.liveBytes > tr.peakBytes {
		tr.peakBytes = tr.liveBytes
	}
	if tr.liveBytes > tr.budgetBytes {
		tr.overBudget = true
	}
	return idx, nil
}

func (tr *trackedTransfer) ReleaseStage(slot int) {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if _, existed := tr.stagedSlots[slot]; existed {
		delete(tr.stagedSlots, slot)
		tr.liveBytes -= tr.blockBytes
	}
}

func (tr *trackedTransfer) ReleaseAll() {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	tr.residentSet = map[int]bool{}
	tr.stagedSlots = map[int]int{}
	tr.liveBytes = 0
}

func TestBlockStreamerNeverExceedsVRAMBudget(t *testing.T) {
	const totalBlocks = 40
	const blockBytes = int64(300 << 20) // 300 MiB/block => 12 GiB Q4_K 20B DiT

	budgets := []int64{
		4 << 30,  // 8 GB card usable weights budget (~4 GiB)
		8 << 30,  // 16 GB card usable weights budget (~8 GiB)
		16 << 30, // 24 GB L4 usable weights budget (full resident)
	}

	for _, budget := range budgets {
		plan, err := DeriveStreamPlan(totalBlocks, blockBytes, budget)
		if err != nil {
			t.Fatalf("budget=%d: %v", budget, err)
		}
		tr := newTrackedTransfer(blockBytes, budget)
		streamer := NewBlockStreamer[int](plan, tr)

		var visited []int
		if err := streamer.ForEachBlock(context.Background(), func(idx int, blk int) error {
			if idx != blk {
				t.Fatalf("block mismatch: idx=%d blk=%d", idx, blk)
			}
			visited = append(visited, idx)
			return nil
		}); err != nil {
			t.Fatalf("ForEachBlock budget=%d: %v", budget, err)
		}
		streamer.Close()

		if len(visited) != totalBlocks {
			t.Fatalf("visited %d blocks, want %d", len(visited), totalBlocks)
		}
		if tr.overBudget || tr.peakBytes > budget {
			t.Fatalf("exceeded budget %d: peak=%d", budget, tr.peakBytes)
		}
		if tr.liveBytes != 0 {
			t.Fatalf("memory leaked after Close: live=%d", tr.liveBytes)
		}
	}
}

func TestApplyLowRankAddExactMath(t *testing.T) {
	// x = [1, 2], A (rank=2 x in=2) = [[1, 0], [0, 1]], B (out=2 x rank=2) = [[2, 1], [1, 3]], scale = 0.5
	// A*x = [1, 2]; scale*(A*x) = [0.5, 1.0]; B*[0.5, 1.0] = [2.0, 3.5]
	x := []float32{1, 2}
	y := []float32{10, 20}
	err := ApplyLowRankAdd(x, y, []LowRankAdapter{{
		Name: "test-lora", InDim: 2, OutDim: 2, Rank: 2, Scale: 0.5,
		A: []float32{1, 0, 0, 1},
		B: []float32{2, 1, 1, 3},
	}})
	if err != nil {
		t.Fatalf("ApplyLowRankAdd: %v", err)
	}
	if math.Abs(float64(y[0]-12.0)) > 1e-5 || math.Abs(float64(y[1]-23.5)) > 1e-5 {
		t.Fatalf("got y=%v, want [12.0, 23.5]", y)
	}
}

func TestPlanVAETilesCoversFullVolumeAndFeathers(t *testing.T) {
	tiles := PlanVAETiles(1280, 720, 81, 640, 480, 32, 64, 8)
	if len(tiles) < 6 {
		t.Fatalf("expected tiled decomposition for 1280x720x81, got %d tiles", len(tiles))
	}
	// Verify rightmost, bottommost, and last-frame boundaries are covered exactly.
	maxX, maxY, maxT := 0, 0, 0
	for _, tw := range tiles {
		if tw.X+tw.W > maxX {
			maxX = tw.X + tw.W
		}
		if tw.Y+tw.H > maxY {
			maxY = tw.Y + tw.H
		}
		if tw.TStart+tw.TFrames > maxT {
			maxT = tw.TStart + tw.TFrames
		}
	}
	if maxX != 1280 || maxY != 720 || maxT != 81 {
		t.Fatalf("tile coverage=(%d,%d,%d), want (1280,720,81)", maxX, maxY, maxT)
	}
	edgeW := FeatherWeight1D(0, 640, 64, true, false)
	midW := FeatherWeight1D(320, 640, 64, true, true)
	if !(edgeW > 0 && edgeW < midW && midW == 1.0) {
		t.Fatalf("unexpected feather weights: edge=%f mid=%f", edgeW, midW)
	}
}
