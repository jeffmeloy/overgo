// Package lowvram provides budget-derived GPU memory primitives for running
// large diffusion and language models on 8-24 GB consumer and Colab L4 GPUs:
// double-buffered block streaming, on-the-fly low-rank LoRA evaluation, and
// seam-blended spatial+temporal VAE tiling.
package lowvram

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
)

// BlockTransfer abstracts host<->device block staging (real CUDA pinned copies or test doubles).
type BlockTransfer[B any] interface {
	// LoadResident permanently pins block idx onto the GPU.
	LoadResident(ctx context.Context, idx int) (B, error)
	// PrefetchStage copies block idx into rotating staging slot (0 or 1) asynchronously.
	PrefetchStage(ctx context.Context, idx int, slot int) (B, error)
	// ReleaseStage frees or recycles staging slot after compute finishes on it.
	ReleaseStage(slot int)
	// ReleaseAll frees every resident and staged block at stage teardown.
	ReleaseAll()
}

// StreamPlan records the derived resident vs streamed split for a layer stack.
type StreamPlan struct {
	TotalBlocks    int   `json:"total_blocks"`
	ResidentBlocks int   `json:"resident_blocks"`
	StreamedBlocks int   `json:"streamed_blocks"`
	StagingSlots   int   `json:"staging_slots"`
	BlockBytes     int64 `json:"block_bytes"`
	PeakBytes      int64 `json:"peak_bytes"`
	BudgetBytes    int64 `json:"budget_bytes"`
}

// DeriveStreamPlan computes how many blocks stay permanently resident on device
// and whether 2-slot double-buffered async prefetching is needed to stay inside budgetBytes.
func DeriveStreamPlan(totalBlocks int, blockBytes, budgetBytes int64) (StreamPlan, error) {
	if totalBlocks <= 0 {
		return StreamPlan{}, errors.New("totalBlocks must be > 0")
	}
	if blockBytes <= 0 {
		return StreamPlan{}, errors.New("blockBytes must be > 0")
	}
	if budgetBytes < blockBytes {
		return StreamPlan{}, fmt.Errorf("budget (%d B) smaller than one transformer block (%d B)", budgetBytes, blockBytes)
	}

	fullBytes := int64(totalBlocks) * blockBytes
	if fullBytes <= budgetBytes {
		return StreamPlan{
			TotalBlocks:    totalBlocks,
			ResidentBlocks: totalBlocks,
			StreamedBlocks: 0,
			StagingSlots:   0,
			BlockBytes:     blockBytes,
			PeakBytes:      fullBytes,
			BudgetBytes:    budgetBytes,
		}, nil
	}

	// Double-buffering needs 2 staging slots when at least 2 blocks fit in budget;
	// on extreme low VRAM (only 1 block fits), fall back to 1 synchronous slot.
	slots := 2
	if budgetBytes < 2*blockBytes {
		slots = 1
	}
	resident := int((budgetBytes - int64(slots)*blockBytes) / blockBytes)
	if resident < 0 {
		resident = 0
	}
	if resident >= totalBlocks {
		resident = totalBlocks
		slots = 0
	}
	peak := int64(resident+slots) * blockBytes
	return StreamPlan{
		TotalBlocks:    totalBlocks,
		ResidentBlocks: resident,
		StreamedBlocks: totalBlocks - resident,
		StagingSlots:   slots,
		BlockBytes:     blockBytes,
		PeakBytes:      peak,
		BudgetBytes:    budgetBytes,
	}, nil
}

// BlockStreamer runs forward passes over N transformer blocks strictly within BudgetBytes,
// overlapping PCIe prefetch of block i+1 with GPU compute of block i.
type BlockStreamer[B any] struct {
	plan     StreamPlan
	transfer BlockTransfer[B]

	mu       sync.Mutex
	resident []B
	prepared bool
}

// NewBlockStreamer creates a BlockStreamer for plan using transfer.
func NewBlockStreamer[B any](plan StreamPlan, transfer BlockTransfer[B]) *BlockStreamer[B] {
	return &BlockStreamer[B]{
		plan:     plan,
		transfer: transfer,
	}
}

// Plan returns the immutable StreamPlan.
func (s *BlockStreamer[B]) Plan() StreamPlan { return s.plan }

// Prepare pins the resident prefix onto the device once per stage.
func (s *BlockStreamer[B]) Prepare(ctx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.prepared {
		return nil
	}
	s.resident = make([]B, s.plan.ResidentBlocks)
	for i := 0; i < s.plan.ResidentBlocks; i++ {
		blk, err := s.transfer.LoadResident(ctx, i)
		if err != nil {
			s.transfer.ReleaseAll()
			s.resident = nil
			return fmt.Errorf("load resident block %d: %w", i, err)
		}
		s.resident[i] = blk
	}
	s.prepared = true
	return nil
}

// Close releases all resident and staged blocks so the next pipeline stage gets full VRAM.
func (s *BlockStreamer[B]) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.transfer.ReleaseAll()
	s.resident = nil
	s.prepared = false
}

// ForEachBlock executes compute(idx, block) in strict ascending order 0..TotalBlocks-1,
// prefetching streamed block i+1 concurrently into the alternate staging slot while block i runs.
func (s *BlockStreamer[B]) ForEachBlock(ctx context.Context, compute func(idx int, block B) error) error {
	if err := s.Prepare(ctx); err != nil {
		return err
	}

	// 1. Run resident prefix directly with zero host transfer.
	for i := 0; i < s.plan.ResidentBlocks; i++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := compute(i, s.resident[i]); err != nil {
			return err
		}
	}

	start := s.plan.ResidentBlocks
	if start >= s.plan.TotalBlocks {
		return nil
	}

	// Single-slot synchronous fallback for extreme low-VRAM budgets.
	if s.plan.StagingSlots < 2 {
		for i := start; i < s.plan.TotalBlocks; i++ {
			blk, err := s.transfer.PrefetchStage(ctx, i, 0)
			if err != nil {
				return err
			}
			err = compute(i, blk)
			s.transfer.ReleaseStage(0)
			if err != nil {
				return err
			}
		}
		return nil
	}

	// 2. Double-buffered async prefetch over remaining blocks [start..TotalBlocks-1].
	type fetchResult struct {
		block B
		err   error
	}
	startFetch := func(idx, slot int) <-chan fetchResult {
		ch := make(chan fetchResult, 1)
		go func() {
			blk, err := s.transfer.PrefetchStage(ctx, idx, slot)
			ch <- fetchResult{block: blk, err: err}
		}()
		return ch
	}

	curSlot := 0
	curCh := startFetch(start, curSlot)

	for i := start; i < s.plan.TotalBlocks; i++ {
		res := <-curCh
		if res.err != nil {
			return fmt.Errorf("prefetch block %d: %w", i, res.err)
		}

		// Launch prefetch of i+1 into the OTHER slot while compute(i) executes!
		var nextCh <-chan fetchResult
		nextSlot := 1 - curSlot
		if i+1 < s.plan.TotalBlocks {
			nextCh = startFetch(i+1, nextSlot)
		}

		compErr := compute(i, res.block)
		s.transfer.ReleaseStage(curSlot)
		if compErr != nil {
			if nextCh != nil {
				<-nextCh
				s.transfer.ReleaseStage(nextSlot)
			}
			return compErr
		}
		curSlot = nextSlot
		curCh = nextCh
	}
	return nil
}

// LowRankAdapter holds one compact LoRA pair A (rank x inDim) and B (outDim x rank)
// evaluated directly as y += scale * B * (A * x) without duplicating quantized base weights.
type LowRankAdapter struct {
	Name   string
	InDim  int
	OutDim int
	Rank   int
	Scale  float32 // strength * (alpha / rank)
	A      []float32
	B      []float32
}

// ApplyLowRankAdd computes y += scale * B * (A * x) for one token/vector x (len=InDim) into y (len=OutDim).
// Uses a tiny O(Rank) scratch buffer, keeping VRAM/RAM overhead negligible even with 3 stacked LoRAs.
func ApplyLowRankAdd(x, y []float32, adapters []LowRankAdapter) error {
	for _, ad := range adapters {
		if ad.Rank <= 0 || ad.Scale == 0 {
			continue
		}
		if len(x) != ad.InDim || len(y) != ad.OutDim {
			return fmt.Errorf("lora %q dim mismatch: x=%d (want %d), y=%d (want %d)", ad.Name, len(x), ad.InDim, len(y), ad.OutDim)
		}
		if len(ad.A) != ad.Rank*ad.InDim || len(ad.B) != ad.OutDim*ad.Rank {
			return fmt.Errorf("lora %q matrix size mismatch", ad.Name)
		}
		hidden := make([]float32, ad.Rank)
		for r := 0; r < ad.Rank; r++ {
			row := ad.A[r*ad.InDim : (r+1)*ad.InDim]
			var sum float32
			for i := 0; i < ad.InDim; i++ {
				sum += row[i] * x[i]
			}
			hidden[r] = sum * ad.Scale
		}
		for o := 0; o < ad.OutDim; o++ {
			row := ad.B[o*ad.Rank : (o+1)*ad.Rank]
			var sum float32
			for r := 0; r < ad.Rank; r++ {
				sum += row[r] * hidden[r]
			}
			y[o] += sum
		}
	}
	return nil
}

// TileWindow describes one spatial+temporal VAE decode window with overlap margins.
type TileWindow struct {
	X, Y, W, H       int
	TStart, TFrames  int
	OverlapX         int
	OverlapY         int
	OverlapT         int
}

// PlanVAETiles partitions a (width x height x frames) video tensor into overlapping tiles
// bounded by maxTileW x maxTileH x maxTempFrames so decode activations never OOM on low VRAM.
func PlanVAETiles(width, height, frames, maxTileW, maxTileH, maxTempFrames, overlapXY, overlapT int) []TileWindow {
	if maxTileW <= 0 || maxTileW > width {
		maxTileW = width
	}
	if maxTileH <= 0 || maxTileH > height {
		maxTileH = height
	}
	if maxTempFrames <= 0 || maxTempFrames > frames {
		maxTempFrames = frames
	}
	if overlapXY >= maxTileW/2 {
		overlapXY = maxTileW / 4
	}
	if overlapXY >= maxTileH/2 {
		overlapXY = maxTileH / 4
	}
	if overlapT >= maxTempFrames/2 {
		overlapT = maxTempFrames / 4
	}

	xs := tileStarts(width, maxTileW, overlapXY)
	ys := tileStarts(height, maxTileH, overlapXY)
	ts := tileStarts(frames, maxTempFrames, overlapT)

	out := make([]TileWindow, 0, len(xs)*len(ys)*len(ts))
	for _, t0 := range ts {
		tf := minInt(maxTempFrames, frames-t0)
		for _, y0 := range ys {
			th := minInt(maxTileH, height-y0)
			for _, x0 := range xs {
				tw := minInt(maxTileW, width-x0)
				out = append(out, TileWindow{
					X: x0, Y: y0, W: tw, H: th,
					TStart: t0, TFrames: tf,
					OverlapX: overlapXY, OverlapY: overlapXY, OverlapT: overlapT,
				})
			}
		}
	}
	return out
}

func tileStarts(total, size, overlap int) []int {
	if size >= total {
		return []int{0}
	}
	stride := size - overlap
	if stride < 1 {
		stride = 1
	}
	var starts []int
	for pos := 0; pos < total; pos += stride {
		if pos+size >= total {
			starts = append(starts, total-size)
			break
		}
		starts = append(starts, pos)
	}
	return starts
}

// FeatherWeight1D returns a smooth cosine-feathered blending weight in (0, 1] for coordinate i
// inside a tile of length size with overlap margin on interior edges.
func FeatherWeight1D(i, size, overlap int, hasLeftNeighbor, hasRightNeighbor bool) float32 {
	if overlap <= 0 {
		return 1.0
	}
	w := 1.0
	if hasLeftNeighbor && i < overlap {
		t := float64(i+1) / float64(overlap+1)
		w *= 0.5 * (1.0 - math.Cos(math.Pi*t))
	}
	if hasRightNeighbor && i >= size-overlap {
		dist := size - 1 - i
		t := float64(dist+1) / float64(overlap+1)
		w *= 0.5 * (1.0 - math.Cos(math.Pi*t))
	}
	if w < 1e-4 {
		w = 1e-4
	}
	return float32(w)
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
