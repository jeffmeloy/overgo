package latentimage

import (
	"context"
	"errors"
	"fmt"
	"math/bits"

	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/graphruntime"
	"overgo/internal/tensor"
)

// pendingBytes covers the resident weights, constants and single host
// upload lease. Reflected row indices or KV lengths precede the tile in
// that upload, with both parts on allocation boundaries.
func (p *h3VAEGraph) pendingBytes() (uint64, error) {
	nodes, err := tensor.Topological(p.output)
	if err != nil {
		return 0, err
	}
	var words, resident uint64
	for _, node := range nodes {
		n, err := tensor.RuntimeAttributeWords(node, node.Attrs, nil)
		if err != nil {
			return 0, err
		}
		words += uint64(n)
		if node.Op == tensor.OpInput && node != p.input {
			size, err := node.Shape.Bytes(node.Type)
			if err != nil {
				return 0, err
			}
			// Count each page in full even when a later bias can use its tail.
			charge, ok := graphruntime.ResidentCharge(size)
			if !ok {
				return 0, errors.New("H3 VAE: weight size overflow")
			}
			resident += charge
		}
	}
	input, err := p.input.Shape.Bytes(p.input.Type)
	if err != nil {
		return 0, err
	}
	upload, err := (executor.RetainedBuffers{Fixed: []uint64{4 * words, input}}).AllocatedBytes()
	if err != nil {
		return 0, err
	}
	// ExecuteCompiled leases the next power of two, as for FL2VA.
	return resident + (uint64(1) << bits.Len64(upload-1)), nil
}

// prepare follows 532d2c15 vae.hpp's 256-pixel default and four-cell
// minimum, clamped per axis. Reserve room for all inputs while the executor
// sizes its arena and kernel scratch. Never split an untiled control.
func (codec H3VAEOptions) prepare(ctx context.Context, session *graphruntime.ResidentSession, runtime *executor.Executor, w, h int, encode bool) (*h3VAEGraph, *graphruntime.ResidentProgram, int, error) {
	side, minimum := max(w, h), max(w, h)
	if codec.Tiled {
		side, minimum = min(side, h3VAETile), min(minimum, 4)
	}
	for ; ; side-- {
		tw, th := min(w, side), min(h, side)
		var p *h3VAEGraph
		var err error
		if encode {
			p, err = h3EncoderGraph(tw*h3VAEStride, th*h3VAEStride)
		} else {
			p, err = codec.decoderGraph(tw, th)
		}
		if err != nil {
			return nil, nil, 0, err
		}
		need, err := p.pendingBytes()
		if err != nil {
			return nil, nil, 0, err
		}
		// Both the initial check and the executor's allocation callbacks
		// run on the session's device thread. Recheck free memory after
		// libraries and scratch have taken their share of the card.
		var card *driver.Library
		reserve := func(extra uint64) error {
			free, _, err := card.MemInfo()
			if err != nil {
				return err
			}
			held := card.MemoryStats().CurrentBytes
			limit := free + held
			if codec.BudgetBytes != 0 {
				limit = min(limit, codec.BudgetBytes)
			}
			required := held + need + extra
			if required > limit {
				return &executor.MemoryCapacityError{Required: required, Available: limit}
			}
			return nil
		}
		err = session.Do(ctx, func(state *device.State) error {
			card = state.Driver
			return reserve(0)
		})
		if err == nil {
			if err = runtime.SetMemoryReserve(reserve); err != nil {
				return nil, nil, 0, err
			}
			var program *graphruntime.ResidentProgram
			program, err = compileResidentStatic(ctx, session, "H3 VAE", p.static, nil, p.output)
			if err == nil {
				// Execution now spends the reserved bytes on the actual inputs.
				return p, program, side, runtime.SetMemoryReserve(nil)
			}
		}
		if _, refused := errors.AsType[*executor.MemoryCapacityError](err); !refused || side <= minimum {
			return nil, nil, 0, fmt.Errorf("H3 VAE: %w", err)
		}
		if err := session.ReleaseStageMemory(ctx); err != nil {
			return nil, nil, 0, err
		}
	}
}
