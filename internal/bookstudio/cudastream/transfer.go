// Package cudastream binds lowvram.BlockStreamer to real NVIDIA CUDA pinned host
// memory and double-buffered async H2D copy streams via Overgo's internal/cuda/driver.
package cudastream

import (
	"context"
	"fmt"
	"sync"
	"time"

	"overgo/internal/bookstudio/lowvram"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
)

// StagedDeviceBlock is one block residing in GPU VRAM (either permanently pinned
// or staged in rotating double-buffer slot 0/1) ready for computeStream kernels.
type StagedDeviceBlock struct {
	Index    int
	Ptr      driver.DevicePtr
	Bytes    uint64
	Resident bool
	Slot     int
	Ready    driver.Event
}

// BenchResult summarizes one real GPU block-streaming benchmark pass.
type BenchResult struct {
	GPUName         string             `json:"gpu_name"`
	BudgetGB        float64            `json:"budget_gb"`
	Plan            lowvram.StreamPlan `json:"plan"`
	PrepareMS       float64            `json:"prepare_ms"`
	PassMS          float64            `json:"pass_ms"`
	StreamedGB      float64            `json:"streamed_gb"`
	EffectiveH2DGBs float64            `json:"effective_h2d_gbs"`
	PeakDeviceBytes uint64             `json:"peak_device_bytes"`
}

// Transfer implements lowvram.BlockTransfer[StagedDeviceBlock] on a real CUDA device
// using page-locked pinned host memory and a dedicated async copy stream.
type Transfer struct {
	drv           *driver.Library
	computeStream driver.Stream
	copyStream    driver.Stream
	blockBytes    uint64
	hostBlocks    [][]byte // page-locked pinned host slabs

	mu           sync.Mutex
	residentPtrs []driver.DevicePtr
	stagePtrs    [2]driver.DevicePtr
	slotDoneEv   [2]driver.Event
	liveBytes    uint64
	peakBytes    uint64
}

// NewTransfer prepares a dedicated async copyStream and uses the caller's pinned host blocks.
func NewTransfer(drv *driver.Library, computeStream driver.Stream, blockBytes uint64, hostBlocks [][]byte) (*Transfer, error) {
	copyStream, err := drv.StreamCreate(0)
	if err != nil {
		return nil, fmt.Errorf("create cuda copy stream: %w", err)
	}
	return &Transfer{
		drv:           drv,
		computeStream: computeStream,
		copyStream:    copyStream,
		blockBytes:    blockBytes,
		hostBlocks:    hostBlocks,
	}, nil
}

// PeakDeviceBytes returns the highest simultaneous device allocation held by this transfer.
func (t *Transfer) PeakDeviceBytes() uint64 {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.peakBytes
}

func (t *Transfer) LoadResident(ctx context.Context, idx int) (StagedDeviceBlock, error) {
	if err := ctx.Err(); err != nil {
		return StagedDeviceBlock{}, err
	}
	ptr, err := t.drv.MemAlloc(t.blockBytes)
	if err != nil {
		return StagedDeviceBlock{}, fmt.Errorf("MemAlloc resident block %d: %w", idx, err)
	}
	if err := t.drv.MemcpyHtoDAsync(ptr, t.hostBlocks[idx], t.copyStream); err != nil {
		_ = t.drv.MemFree(ptr)
		return StagedDeviceBlock{}, fmt.Errorf("MemcpyHtoDAsync resident block %d: %w", idx, err)
	}
	if err := t.drv.StreamSynchronize(t.copyStream); err != nil {
		_ = t.drv.MemFree(ptr)
		return StagedDeviceBlock{}, err
	}
	t.mu.Lock()
	t.residentPtrs = append(t.residentPtrs, ptr)
	t.liveBytes += t.blockBytes
	if t.liveBytes > t.peakBytes {
		t.peakBytes = t.liveBytes
	}
	t.mu.Unlock()
	return StagedDeviceBlock{Index: idx, Ptr: ptr, Bytes: t.blockBytes, Resident: true, Slot: -1}, nil
}

func (t *Transfer) PrefetchStage(ctx context.Context, idx int, slot int) (StagedDeviceBlock, error) {
	if err := ctx.Err(); err != nil {
		return StagedDeviceBlock{}, err
	}
	t.mu.Lock()
	ptr := t.stagePtrs[slot]
	doneEv := t.slotDoneEv[slot]
	t.slotDoneEv[slot] = 0
	if ptr == 0 {
		var err error
		ptr, err = t.drv.MemAlloc(t.blockBytes)
		if err != nil {
			t.mu.Unlock()
			return StagedDeviceBlock{}, fmt.Errorf("MemAlloc staging slot %d: %w", slot, err)
		}
		t.stagePtrs[slot] = ptr
		t.liveBytes += t.blockBytes
		if t.liveBytes > t.peakBytes {
			t.peakBytes = t.liveBytes
		}
	}
	t.mu.Unlock()

	// Ensure copyStream waits for computeStream to finish reading this slot before overwriting it.
	// WaitEvent consumes and releases doneEv.
	if doneEv != 0 {
		_ = t.drv.WaitEvent(t.copyStream, doneEv)
	}

	if err := t.drv.MemcpyHtoDAsync(ptr, t.hostBlocks[idx], t.copyStream); err != nil {
		return StagedDeviceBlock{}, fmt.Errorf("MemcpyHtoDAsync block %d -> slot %d: %w", idx, slot, err)
	}
	ev, err := t.drv.RecordEvent(t.copyStream)
	if err != nil {
		return StagedDeviceBlock{}, err
	}
	return StagedDeviceBlock{Index: idx, Ptr: ptr, Bytes: t.blockBytes, Resident: false, Slot: slot, Ready: ev}, nil
}

// WaitReady inserts a non-blocking GPU stream dependency so computeStream waits for copyStream's event.
// WaitEvent consumes and releases blk.Ready.
func (t *Transfer) WaitReady(blk StagedDeviceBlock) error {
	if blk.Resident || blk.Ready == 0 {
		return nil
	}
	return t.drv.WaitEvent(t.computeStream, blk.Ready)
}

func (t *Transfer) ReleaseStage(slot int) {
	// Record when computeStream finishes using this staging slot so copyStream won't overwrite it early.
	if ev, err := t.drv.RecordEvent(t.computeStream); err == nil {
		t.mu.Lock()
		if old := t.slotDoneEv[slot]; old != 0 {
			_ = t.drv.ReleaseEvent(old)
		}
		t.slotDoneEv[slot] = ev
		t.mu.Unlock()
	}
}

func (t *Transfer) ReleaseAll() {
	_ = t.drv.StreamSynchronize(t.copyStream)
	_ = t.drv.StreamSynchronize(t.computeStream)
	t.mu.Lock()
	defer t.mu.Unlock()
	for i := range t.slotDoneEv {
		if t.slotDoneEv[i] != 0 {
			_ = t.drv.ReleaseEvent(t.slotDoneEv[i])
			t.slotDoneEv[i] = 0
		}
	}
	for _, ptr := range t.residentPtrs {
		_ = t.drv.MemFree(ptr)
	}
	t.residentPtrs = nil
	for i := range t.stagePtrs {
		if t.stagePtrs[i] != 0 {
			_ = t.drv.MemFree(t.stagePtrs[i])
			t.stagePtrs[i] = 0
		}
	}
	t.liveBytes = 0
	if t.copyStream != 0 {
		_ = t.drv.StreamDestroy(t.copyStream)
		t.copyStream = 0
	}
}

// RunBenchmark measures real CUDA pinned-memory double-buffered block streaming on deviceID
// for totalBlocks x blockMiB under each requested VRAM budget (in GiB).
func RunBenchmark(ctx context.Context, deviceID, totalBlocks int, blockMiB int, budgetsGB []float64) ([]BenchResult, error) {
	worker, err := device.New(deviceID)
	if err != nil {
		return nil, fmt.Errorf("open cuda device %d: %w", deviceID, err)
	}
	defer worker.Close()

	blockBytes := uint64(blockMiB) << 20
	var results []BenchResult

	err = worker.Do(ctx, func(state *device.State) error {
		devName := fmt.Sprintf("cuda:%d", deviceID)
		if info, infoErr := state.Driver.DeviceInfo(deviceID); infoErr == nil && info.Name != "" {
			devName = info.Name
		}
		// Allocate page-locked pinned host slabs once across all budget runs.
		hostBlocks := make([][]byte, 0, totalBlocks)
		defer func() {
			for _, slab := range hostBlocks {
				_ = state.Driver.MemFreeHost(slab)
			}
		}()
		for i := 0; i < totalBlocks; i++ {
			slab, _, err := state.Driver.MemHostAlloc(blockBytes)
			if err != nil {
				return fmt.Errorf("MemHostAlloc block %d (%d MiB): %w", i, blockMiB, err)
			}
			// Touch first and last page so host pages are faulted in before timing.
			slab[0] = byte(i)
			slab[len(slab)-1] = byte(i ^ 0x5a)
			hostBlocks = append(hostBlocks, slab)
		}

		for _, gb := range budgetsGB {
			budgetBytes := int64(gb * float64(1<<30))
			plan, err := lowvram.DeriveStreamPlan(totalBlocks, int64(blockBytes), budgetBytes)
			if err != nil {
				return fmt.Errorf("plan for %.1f GB: %w", gb, err)
			}
			tr, err := NewTransfer(state.Driver, state.Stream, blockBytes, hostBlocks)
			if err != nil {
				return err
			}
			streamer := lowvram.NewBlockStreamer[StagedDeviceBlock](plan, tr)

			t0 := time.Now()
			if err := streamer.Prepare(ctx); err != nil {
				streamer.Close()
				return err
			}
			prepMS := float64(time.Since(t0).Microseconds()) / 1000.0

			t1 := time.Now()
			err = streamer.ForEachBlock(ctx, func(idx int, blk StagedDeviceBlock) error {
				return tr.WaitReady(blk)
			})
			if err == nil {
				err = state.Driver.StreamSynchronize(state.Stream)
			}
			passMS := float64(time.Since(t1).Microseconds()) / 1000.0
			peak := tr.PeakDeviceBytes()
			streamer.Close()
			if err != nil {
				return err
			}

			streamedGB := float64(plan.StreamedBlocks*blockMiB) / 1024.0
			bw := 0.0
			if streamedGB > 0 && passMS > 0 {
				bw = streamedGB / (passMS / 1000.0)
			}
			results = append(results, BenchResult{
				GPUName:         devName,
				BudgetGB:        gb,
				Plan:            plan,
				PrepareMS:       prepMS,
				PassMS:          passMS,
				StreamedGB:      streamedGB,
				EffectiveH2DGBs: bw,
				PeakDeviceBytes: peak,
			})
		}
		return nil
	})
	return results, err
}
