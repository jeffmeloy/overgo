package lowvram

import (
	"context"
	"math"
	"sync"
	"testing"
)

type sliceBlockTransfer struct {
	mu     sync.Mutex
	blocks []*QuantizedBlock
	slots  [2]*QuantizedBlock
}

func (s *sliceBlockTransfer) LoadResident(ctx context.Context, idx int) (*QuantizedBlock, error) {
	return s.blocks[idx], nil
}

func (s *sliceBlockTransfer) PrefetchStage(ctx context.Context, idx int, slot int) (*QuantizedBlock, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.slots[slot] = s.blocks[idx]
	return s.blocks[idx], nil
}

func (s *sliceBlockTransfer) ReleaseStage(slot int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.slots[slot] = nil
}

func (s *sliceBlockTransfer) ReleaseAll() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.slots = [2]*QuantizedBlock{}
}

func TestStreamedForwardParityAcrossVRAMBudgets(t *testing.T) {
	const numBlocks = 12
	const dim = 8
	const blockBytes = int64(1 << 30) // 1 GiB/block -> 12 GiB full model

	blocks := make([]*QuantizedBlock, numBlocks)
	for b := 0; b < numBlocks; b++ {
		w := make([]int8, dim*dim)
		sc := make([]float32, dim)
		for r := 0; r < dim; r++ {
			sc[r] = 0.005 * float32(1+(b+r)%3)
			for c := 0; c < dim; c++ {
				w[r*dim+c] = int8(((b*7 + r*5 + c*3) % 15) - 7)
			}
		}
		loraA := make([]float32, 2*dim)
		loraB := make([]float32, dim*2)
		for i := range loraA {
			loraA[i] = 0.02 * float32((i%5)-2)
		}
		for i := range loraB {
			loraB[i] = 0.03 * float32(((i+b)%5)-2)
		}
		blocks[b] = &QuantizedBlock{
			Index: b, Dim: dim, Weights: w, Scales: sc,
			Adapters: []LowRankAdapter{{Name: "h3-lora", InDim: dim, OutDim: dim, Rank: 2, Scale: 0.7, A: loraA, B: loraB}},
		}
	}

	input := []float32{0.5, -0.3, 0.8, 0.1, -0.6, 0.4, 0.2, -0.1}

	runWithBudget := func(budget int64) []float32 {
		plan, err := DeriveStreamPlan(numBlocks, blockBytes, budget)
		if err != nil {
			t.Fatalf("DeriveStreamPlan(%d): %v", budget, err)
		}
		streamer := NewBlockStreamer[*QuantizedBlock](plan, &sliceBlockTransfer{blocks: blocks})
		defer streamer.Close()
		out, err := RunStreamedForward(context.Background(), streamer, input)
		if err != nil {
			t.Fatalf("RunStreamedForward(%d): %v", budget, err)
		}
		return out
	}

	fullResident := runWithBudget(16 << 30)  // 12/12 resident (48 GB tier)
	doubleBuf := runWithBudget(5 << 30)      // 3/12 resident + 2-slot async prefetch (12-16 GB tier)
	singleSlot := runWithBudget(1 << 30)     // 0/12 resident + 1-slot extreme low-VRAM tier

	for _, other := range [][]float32{doubleBuf, singleSlot} {
		for i := range fullResident {
			if fullResident[i] != other[i] {
				t.Fatalf("bit-exact parity mismatch at %d: full=%g streamed=%g", i, fullResident[i], other[i])
			}
		}
	}
}

func TestDecodeTiledVolumeMatchesUntiledExactly(t *testing.T) {
	const W, H, T, C = 32, 24, 10, 3
	// Deterministic smooth analytical volume f(t,y,x,c).
	sample := func(gt, gy, gx, c int) float32 {
		return float32(math.Sin(float64(gx)*0.15)+math.Cos(float64(gy)*0.2)+float64(gt)*0.1) + float32(c)*0.5
	}

	tiles := PlanVAETiles(W, H, T, 16, 12, 5, 4, 2)
	vol, err := DecodeTiledVolume(context.Background(), W, H, T, C, tiles, func(ctx context.Context, tw TileWindow) ([]float32, error) {
		buf := make([]float32, tw.TFrames*tw.H*tw.W*C)
		for lt := 0; lt < tw.TFrames; lt++ {
			for ly := 0; ly < tw.H; ly++ {
				for lx := 0; lx < tw.W; lx++ {
					base := ((lt*tw.H+ly)*tw.W + lx) * C
					for c := 0; c < C; c++ {
						buf[base+c] = sample(tw.TStart+lt, tw.Y+ly, tw.X+lx, c)
					}
				}
			}
		}
		return buf, nil
	})
	if err != nil {
		t.Fatalf("DecodeTiledVolume: %v", err)
	}

	var maxDiff float64
	for gt := 0; gt < T; gt++ {
		for gy := 0; gy < H; gy++ {
			for gx := 0; gx < W; gx++ {
				base := ((gt*H+gy)*W + gx) * C
				for c := 0; c < C; c++ {
					diff := math.Abs(float64(vol[base+c] - sample(gt, gy, gx, c)))
					if diff > maxDiff {
						maxDiff = diff
					}
				}
			}
		}
	}
	if maxDiff > 1e-5 {
		t.Fatalf("tiled VAE seam error too high: maxDiff=%g", maxDiff)
	}
}
