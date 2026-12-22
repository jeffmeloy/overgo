package graphruntime

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
)

// StreamPlan divides the weight budget between resident layers and reusable upload slots.
type StreamPlan struct {
	ResidentBlocks, StreamedBlocks, StagingSlots int
	BlockBytes, PeakBytes                        uint64
}

// DeriveStreamPlan follows BookStudio fafc52e211a9 lowvram/streamer.go.
// One slot suffices for synchronous execution. Two let the next upload run
// beside the current block.
func DeriveStreamPlan(count int, bytes, budget uint64) (StreamPlan, error) {
	if count <= 0 || bytes == 0 || budget < bytes {
		return StreamPlan{}, fmt.Errorf("cannot place %d blocks of %d bytes in %d bytes", count, bytes, budget)
	}
	fit := int(min(uint64(count), budget/bytes))
	slots := 0
	if fit < count {
		slots = min(2, fit)
	}
	return StreamPlan{ResidentBlocks: fit - slots, StreamedBlocks: count - fit + slots, StagingSlots: slots, BlockBytes: bytes, PeakBytes: uint64(fit) * bytes}, nil
}

// BlockStreamer holds a uniform stack of graph inputs for repeated forward passes.
// The caller serializes passes and closes the stack before closing its session.
type BlockStreamer struct {
	Plan       StreamPlan
	session    *ResidentSession
	interleave bool
	base       driver.DevicePtr
	copies     driver.Stream
	host       []byte
	offsets    []uint64
	sizes      []uint64
}

func blockLayout(weights tensor.WeightBindings) ([]uint64, uint64, error) {
	offsets := make([]uint64, len(weights))
	var size uint64
	for i, node := range weights {
		bytes, err := node.Shape.Bytes(node.Type)
		if err != nil {
			return nil, 0, err
		}
		offsets[i] = size
		aligned, ok := checked.Align(bytes, residentAlignment)
		sum, fits := checked.Add64(size, aligned)
		if !ok || !fits {
			return nil, 0, errors.New("streamed block size overflows")
		}
		size = sum
	}
	return offsets, size, nil
}

// NewBlockStreamer packs each block in the graph's weight order. The session
// has already placed fixed weights and scratch. Reserve covers live activations
// and feeds that execution will still allocate. Read lends one weight at a time.
func NewBlockStreamer(ctx context.Context, session *ResidentSession, reserve uint64, weights tensor.WeightBindings, count int, read func(block, weight int) ([]byte, error)) (*BlockStreamer, error) {
	return newBlockStreamer(ctx, session, reserve, weights, count, read, false)
}

// StreamBlocks binds a repeated layer's fixed attribute words once. This
// keeps the synchronous rotary and attention upload off the copy engine
// while the next block's weights arrive on the nonblocking stream.
func (p *ResidentProgram) StreamBlocks(ctx context.Context, session *ResidentSession, reserve uint64, weights tensor.WeightBindings, count int, read func(block, weight int) ([]byte, error)) (*BlockStreamer, error) {
	err := p.Inputs.BindStaticAttributes(func(words []uint32) (driver.DevicePtr, error) {
		data := driver.Bytes(words)
		node := &tensor.Tensor{Type: dtype.I32, Shape: tensor.MustShape(uint64(len(words)))}
		return session.Keep(ctx, "block attributes", fmt.Sprintf("%x", sha256.Sum256(data)), node, func() ([]byte, error) { return data, nil })
	})
	if err != nil {
		return nil, err
	}
	return newBlockStreamer(ctx, session, reserve, weights, count, read, true)
}

func newBlockStreamer(ctx context.Context, session *ResidentSession, reserve uint64, weights tensor.WeightBindings, count int, read func(block, weight int) ([]byte, error), interleave bool) (*BlockStreamer, error) {
	offsets, size, err := blockLayout(weights)
	if err != nil {
		return nil, err
	}
	b := &BlockStreamer{interleave: interleave, session: session, offsets: offsets, sizes: make([]uint64, len(weights))}
	err = session.Do(ctx, func(state *device.State) error {
		lib := state.Driver
		free, total, err := lib.MemInfo()
		if err != nil {
			return err
		}
		// ScheduleDiT (BookStudio fafc52e211a9, lowvram/dit_stream.go)
		// leaves a tenth of the cap for lazy library and graph allocations.
		// Charge actual free memory after fixed bindings and scratch, then
		// the compiled leases still to come, in place of a model estimate.
		free -= min(free, total/10)
		b.Plan, err = DeriveStreamPlan(count, size, free-min(free, reserve))
		if err != nil {
			return err
		}
		b.base, err = lib.MemAlloc(b.Plan.PeakBytes)
		if err != nil {
			return err
		}
		if b.Plan.StreamedBlocks > 0 {
			bytes, ok := checked.Mul64(uint64(b.Plan.StreamedBlocks), size)
			if !ok {
				return errors.New("streamed host storage overflows")
			}
			b.host, _, err = lib.MemHostAlloc(bytes)
			if err != nil {
				return err
			}
			// CU_STREAM_NON_BLOCKING keeps synchronous host feed uploads
			// on the default stream from waiting for the next block too.
			const nonBlocking = 1
			b.copies, err = lib.StreamCreate(nonBlocking)
			if err != nil {
				return err
			}
		}
		for layer := range count {
			i := b.index(layer)
			for j, node := range weights {
				if err := ctx.Err(); err != nil {
					return err
				}
				data, err := read(layer, j)
				if err != nil {
					return fmt.Errorf("read block %d weight %d: %w", layer, j, err)
				}
				want, err := node.Shape.Bytes(node.Type)
				if err != nil {
					return err
				}
				b.sizes[j] = want
				if uint64(len(data)) != want {
					return fmt.Errorf("block %d weight %d has %d bytes, want %d", layer, j, len(data), want)
				}
				if i < b.Plan.ResidentBlocks {
					if err := lib.MemcpyHtoD(b.slot(i)+driver.DevicePtr(offsets[j]), data); err != nil {
						return err
					}
				} else {
					copy(b.payload(i)[offsets[j]:], data)
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, errors.Join(err, b.Close())
	}
	return b, nil
}

// index spreads uploads uniformly across a pass. The first group of
// resident layers covers the first transfer. Storage still packs the
// resident layers first, in execution order within each group.
func (b *BlockStreamer) index(layer int) int {
	p := b.Plan
	if !b.interleave || p.StagingSlots != 2 {
		return layer
	}
	count := p.ResidentBlocks + p.StreamedBlocks
	before := layer * p.StreamedBlocks / count
	if (layer+1)*p.StreamedBlocks/count > before {
		return p.ResidentBlocks + before
	}
	return layer - before
}

func (b *BlockStreamer) slot(i int) driver.DevicePtr {
	if i >= b.Plan.ResidentBlocks {
		i = b.Plan.ResidentBlocks + (i-b.Plan.ResidentBlocks)%b.Plan.StagingSlots
	}
	return b.base + driver.DevicePtr(uint64(i)*b.Plan.BlockBytes)
}

func (b *BlockStreamer) payload(i int) []byte {
	start := uint64(i-b.Plan.ResidentBlocks) * b.Plan.BlockBytes
	return b.host[start : start+b.Plan.BlockBytes]
}

// ForEachBlock passes device pointers in graph input order. Compute must finish
// using them before returning, as ResidentSession.Retain and ExecuteDevice do.
func (b *BlockStreamer) ForEachBlock(ctx context.Context, compute func(int, []driver.DevicePtr) error) error {
	if b == nil || b.session == nil || b.base == 0 {
		return errors.New("block streamer is closed or parked")
	}
	p := b.Plan
	pointers := make([]driver.DevicePtr, len(b.offsets))
	if b.interleave && p.StagingSlots == 2 {
		if err := b.session.Do(ctx, func(state *device.State) error {
			i := p.ResidentBlocks
			return state.Driver.MemcpyHtoDAsync(b.slot(i), b.payload(i), b.copies)
		}); err != nil {
			return err
		}
	}
	for layer := range p.ResidentBlocks + p.StreamedBlocks {
		i := b.index(layer)
		if err := ctx.Err(); err != nil {
			return err
		}
		if i >= p.ResidentBlocks {
			if err := b.session.Do(ctx, func(state *device.State) error {
				lib := state.Driver
				if p.StagingSlots == 1 || !b.interleave && i == p.ResidentBlocks {
					if err := lib.MemcpyHtoDAsync(b.slot(i), b.payload(i), b.copies); err != nil {
						return err
					}
				}
				// Record the dependency before queueing i+1, so compute(i)
				// waits only for its own slot to arrive.
				if err := lib.StreamWait(state.Stream, b.copies); err != nil {
					return err
				}
				if p.StagingSlots == 2 && i+1 < p.ResidentBlocks+p.StreamedBlocks {
					return lib.MemcpyHtoDAsync(b.slot(i+1), b.payload(i+1), b.copies)
				}
				return nil
			}); err != nil {
				return err
			}
		}
		for j, offset := range b.offsets {
			pointers[j] = b.slot(i) + driver.DevicePtr(offset)
		}
		if err := compute(layer, pointers); err != nil {
			return err
		}
	}
	return nil
}

// Park lends the stack's device allocation to a different stage. Keep
// the pinned layers and copy stream until the placement closes.
func (b *BlockStreamer) Park() error {
	if b == nil || b.session == nil || b.base == 0 {
		return nil
	}
	return b.session.Cleanup(func(state *device.State) error {
		if b.copies != 0 {
			if err := state.Driver.StreamSynchronize(b.copies); err != nil {
				return err
			}
		}
		if err := b.session.executor.DropGraphExecs(state); err != nil {
			return err
		}
		if err := state.Driver.MemFree(b.base); err != nil {
			return err
		}
		b.base = 0
		return nil
	})
}

// Resume restores a parked stack from the same immutable host weights.
// A failed upload never leaves a partially restored placement executable.
func (b *BlockStreamer) Resume(ctx context.Context, read func(int, int) []byte) error {
	if b == nil || b.session == nil {
		return errors.New("block streamer is closed")
	}
	if b.base != 0 {
		return nil
	}
	return b.session.Do(ctx, func(state *device.State) (err error) {
		base, err := state.Driver.MemAlloc(b.Plan.PeakBytes)
		if err != nil {
			return err
		}
		defer func() {
			if err != nil {
				err = errors.Join(err, state.Driver.MemFree(base))
			}
		}()
		for layer := range b.Plan.ResidentBlocks + b.Plan.StreamedBlocks {
			i := b.index(layer)
			if i >= b.Plan.ResidentBlocks {
				continue
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			for j, offset := range b.offsets {
				data := read(layer, j)
				if uint64(len(data)) != b.sizes[j] {
					return errors.New("invalid resident block")
				}
				if err := state.Driver.MemcpyHtoD(base+driver.DevicePtr(uint64(i)*b.Plan.BlockBytes+offset), data); err != nil {
					return err
				}
			}
		}
		b.base = base
		return nil
	})
}

// Close drains any pending prefetch before releasing pinned and device storage.
func (b *BlockStreamer) Close() error {
	if b == nil || b.session == nil {
		return nil
	}
	s := b.session
	b.session = nil
	return s.Cleanup(func(state *device.State) error {
		lib := state.Driver
		var err error
		if b.copies != 0 {
			err = errors.Join(lib.StreamSynchronize(b.copies), lib.StreamDestroy(b.copies))
		}
		if b.host != nil {
			err = errors.Join(err, lib.MemFreeHost(b.host))
			b.host = nil
		}
		if b.base != 0 {
			err = errors.Join(err, s.executor.DropGraphExecs(state), lib.MemFree(b.base))
		}
		return err
	})
}
