package latentvideo

import (
	"context"
	"fmt"
	"math"

	"overgo/internal/binaryschema"
	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/cuda/kernel"
	"overgo/internal/media"
	"overgo/internal/pytorchzip"
)

// A strip spans the width. Each convolution reads one extra row on both
// sides, a residual reads two, and a downsample starts on an even row.
// Only the interior is copied back. Attention always sees the whole plane.
type vaeStrip struct {
	rows, halo, down, up int
	rowElements          int
}

type vaeTiles struct {
	strips   []vaeStrip
	chunks   int
	copyRows driver.Function
}

// Plan against one cold chunk or the largest continued chunk. The causal
// stream never needs more than two earlier frames, even for a long clip.
// The resident path keeps both slots of every cache. Under pressure the
// same kernels share two slots per cache role, saving only the live tails
// on the host between chunks. Activations stay on the card.
func (p vaePlanCore) planTiles(chunks, frames, h, w int, available uint64) (vaeTiles, error) {
	var activation, caches, attention, fullScores, minimum int
	strips := make([]vaeStrip, len(p.Operations))
	for i, op := range p.Operations {
		t := &strips[i]
		t.down, t.up = 1, 1
		t.halo = op.Convolution.Kernel[1] / 2
		switch op.Operator {
		case media.CodecResidual:
			t.halo *= 2
		case media.CodecDownsampleSpatial, media.CodecDownsampleSpatiotemporal:
			t.down = op.Operator.SpatialScale()
			t.halo = t.down
		case media.CodecUpsampleSpatial, media.CodecUpsampleSpatiotemporal:
			t.up = op.Operator.SpatialScale()
		}
		outFrames := frames
		if chunks > 1 {
			if t.up > 1 {
				outFrames *= op.Operator.TemporalScale()
			} else {
				outFrames /= op.Operator.TemporalScale()
			}
		}
		outH, outW := h/t.down*t.up, w/t.down*t.up
		in, validIn := checked.ProductInt(op.InputChannels, frames, h, w)
		out, validOut := checked.ProductInt(op.OutputChannels, outFrames, outH, outW)
		if !validIn || !validOut || max(in, out) > math.MaxInt32 || outFrames < 1 {
			return vaeTiles{}, fmt.Errorf("latent video: Wan VAE %s exceeds CUDA indexing", op.Name)
		}
		activation = max(activation, in, out)
		if op.Cache != 0 {
			count := op.InputChannels * h * w
			if t.down > 1 {
				count = op.OutputChannels * outH * outW
			}
			if op.Operator == media.CodecResidual {
				count += op.OutputChannels * h * w
			}
			// A cold start writes one frame. The first continued
			// chunk writes two in the opposite slot, later chunks two each.
			caches += count * min(2*chunks-1, 4)
		}
		// Bound a strip's input, output, expanded time convolution,
		// residual scratch and each of the two-frame cache slots.
		row := max(op.InputChannels*w*max(2, frames, outFrames), op.OutputChannels*outW*t.up*max(2, outFrames))
		t.rowElements = row
		least := min(h, 2*t.halo+t.down) * row
		if op.Operator == media.CodecAttention {
			// QKV and at most one channel-width of score rows.
			if in > math.MaxInt32/3 {
				return vaeTiles{}, fmt.Errorf("latent video: Wan VAE %s QKV exceeds CUDA indexing", op.Name)
			}
			attention = max(attention, 3*in+min(op.InputChannels, h*w)*h*w)
			fullScores = max(fullScores, 3*in+(h*w)*(h*w))
			least = in
		}
		minimum = max(minimum, least)
		frames, h, w = outFrames, outH, outW
	}
	const f32 = binaryschema.Uint32Bytes
	// Two activation buffers and two scratch buffers on the resident path.
	if fullScores <= math.MaxInt32 && uint64(4*activation+caches+fullScores)*f32 <= available {
		return vaeTiles{}, nil
	}
	// Two whole activations, plus eight strip slots (input, output,
	// two scratch, and two ping-pong pairs of temporal tails).
	const slots = 8
	fixed := uint64(2*activation+attention) * f32
	need := fixed + uint64(slots*minimum)*f32
	if need > available {
		return vaeTiles{}, &executor.MemoryCapacityError{Required: need, Available: available}
	}
	for i := range strips {
		t := &strips[i]
		t.rows = int((available-fixed)/f32/slots/uint64(t.rowElements)) / t.down * t.down
	}
	return vaeTiles{strips: strips, chunks: chunks}, nil
}

func (s *vaeDecoderCUDASession) prepareTiles(ctx context.Context, chunks, frames, h, w int) error {
	return s.worker.Do(ctx, func(state *device.State) error {
		free, _, err := state.Driver.MemInfo()
		if err != nil {
			return err
		}
		for _, b := range s.buffers {
			free += uint64(b.elements) * binaryschema.Uint32Bytes
		}
		if s.workspaceLimit != 0 {
			free = min(free, s.workspaceLimit)
		}
		tiles, err := s.Plan.planTiles(chunks, frames, h, w, free)
		if err != nil {
			return err
		}
		if len(s.buffers) != 0 && (tiles.strips != nil || s.tiles.strips != nil) {
			if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
				return err
			}
			if err := s.freeBuffers(state); err != nil {
				return err
			}
		}
		if tiles.strips != nil {
			// The F32 kernels have fixed scratch and cache sizes. cuDNN
			// can request another workspace for every new strip shape.
			s.route.taken = false
			tiles.copyRows, err = state.Driver.ModuleFunction(s.module, "strided_row_copy_f32")
			if err != nil {
				return err
			}
		}
		s.tiles = tiles
		return nil
	})
}

func (s *vaeDecoderCUDASession) runOp(ctx context.Context, state *device.State, opIndex, chunkIndex int, op media.CodecOperation[pytorchzip.TensorBinding], values vaeDeviceWeights, opState *vaeDeviceOpState, x driver.DevicePtr, activation media.CodecWorkspaceKey, frames, h, w int) (driver.DevicePtr, int, int, int, error) {
	if s.tiles.strips == nil || op.Operator == media.CodecAttention {
		return s.runStrip(state, opIndex, chunkIndex, op, values, &opState.vaeStripState, x, activation, frames, h, w)
	}
	t := s.tiles.strips[opIndex]
	step := h
	if t.rows < h {
		step = t.rows - 2*t.halo
	}
	outH, outW := h/t.down*t.up, w/t.down*t.up
	var output driver.DevicePtr
	var outFrames int
	copyRows := func(src, dst driver.DevicePtr, planes, count, srcStride, srcOffset, dstStride, dstOffset int) error {
		n, width, ss, so, ds, do := uint32(planes), uint32(count), uint32(srcStride), uint32(srcOffset), uint32(dstStride), uint32(dstOffset)
		return launchVAEKernel(state, s.tiles.copyRows, kernel.ElementwiseGrid(planes*count), kernel.DefaultBlock1D(), 0, &src, &dst, &n, &width, &ss, &so, &ds, &do)
	}
	if opState.strips == nil {
		opState.strips = make([]vaeStripState, 1+(h-1)/step)
	}
	for i := range opState.strips {
		if err := ctx.Err(); err != nil {
			return 0, 0, 0, 0, err
		}
		lo, hi := i*step, min(h, (i+1)*step)
		top, bottom := max(0, lo-t.halo), min(h, hi+t.halo)
		rows := bottom - top
		input, target := x, activation
		if step < h {
			var err error
			input, err = s.buffer(state, media.ProgramCodecWorkspace(media.CodecWorkspaceActivation, 2), op.InputChannels*frames*rows*w)
			if err != nil {
				return 0, 0, 0, 0, err
			}
			if err = copyRows(x, input, op.InputChannels*frames, rows*w, h*w, top*w, rows*w, 0); err != nil {
				return 0, 0, 0, 0, err
			}
			target = media.ProgramCodecWorkspace(media.CodecWorkspaceActivation, 3)
		}
		strip := &opState.strips[i]
		caches := [...]*vaeDeviceCache{&strip.cache0, &strip.cache1}
		for j, cache := range caches {
			if len(cache.tail) == 0 {
				continue
			}
			role := [...]media.CodecWorkspaceRole{media.CodecWorkspaceCacheInput, media.CodecWorkspaceCacheOutput}[j]
			ptr, err := s.buffer(state, media.OperationCodecWorkspace(role, 0, cache.slot), len(cache.tail))
			if err != nil {
				return 0, 0, 0, 0, err
			}
			cache.ptr = ptr
			if err := state.Driver.MemcpyHtoD(ptr, driver.Bytes(cache.tail)); err != nil {
				return 0, 0, 0, 0, err
			}
		}
		next, f, stripH, _, err := s.runStrip(state, 0, chunkIndex, op, values, strip, input, target, frames, rows, w)
		if err != nil {
			return 0, 0, 0, 0, err
		}
		outFrames = f
		if step == h {
			output = next
		} else {
			if output == 0 {
				output, err = s.buffer(state, activation, op.OutputChannels*f*outH*outW)
				if err != nil {
					return 0, 0, 0, 0, err
				}
			}
			offset := func(y int) int { return y / t.down * t.up * outW }
			if err := copyRows(next, output, op.OutputChannels*f, offset(hi-lo), stripH*outW, offset(lo-top), outH*outW, offset(lo)); err != nil {
				return 0, 0, 0, 0, err
			}
		}
		if chunkIndex+1 < s.tiles.chunks && op.Cache != 0 {
			if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
				return 0, 0, 0, 0, err
			}
			for _, cache := range caches {
				if cache.frames == 0 {
					continue
				}
				if cap(cache.tail) < cache.elements {
					cache.tail = make([]float32, cache.elements)
				}
				cache.tail = cache.tail[:cache.elements]
				if err := state.Driver.MemcpyDtoH(driver.Bytes(cache.tail), cache.ptr); err != nil {
					return 0, 0, 0, 0, err
				}
			}
		}
	}
	return output, outFrames, outH, outW, nil
}
