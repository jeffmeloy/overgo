package executor

import (
	"context"
	"errors"
	"fmt"
	"unsafe"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/tensor"
)

// MemoryCapacityError refuses a graph before execution when its working set cannot fit.
// Allocation errors after admission remain distinct because availability can change.
type MemoryCapacityError struct {
	Required, Available uint64
}

// Error reports the required and available byte counts.
func (e *MemoryCapacityError) Error() string {
	return fmt.Sprintf("CUDA graph requires %d additional bytes, available %d", e.Required, e.Available)
}

// RetainedBuffers describes storage the caller supplies to a graph.
// Classed and Fixed are new allocations made with AllocateDeviceBuffer and
// AllocateFixedDeviceBuffer respectively. Inputs are the graph inputs the
// caller binds after admission, including views of existing or mapped storage.
type RetainedBuffers struct {
	Classed, Fixed []uint64
	Inputs         [][]*tensor.Tensor
}

// AvailableMemory reports the same device budget as graph admission before
// a session binds its fixed storage. It does not evict any experts.
func (e *Executor) AvailableMemory(ctx context.Context) (uint64, error) {
	var available uint64
	err := e.transfer(ctx, func(state *device.State) error {
		var err error
		available, err = e.resources.availableMemory(state)
		return err
	})
	return available, err
}

func (r *executorResources) availableMemory(state *device.State) (uint64, error) {
	free, _, err := state.Driver.MemInfo()
	if err != nil || r.experts == nil {
		return free, err
	}
	// A routed node reads its experts where they are. Only their reclaimable
	// slots, excluding the table and memory already lent, can fund growth.
	reclaimable, err := r.experts.ExpertMemory(state)
	if err != nil {
		return 0, err
	}
	return addMemoryBytes(free, reclaimable)
}

// CheckRetainedMemory admits a graph against current memory and reclaimable experts.
// Targets name external output slots. Buffers account for the caller's storage.
// Existing live buffers are already excluded from available memory.
// Free pool buffers receive no credit because scratch allocation cannot reclaim them.
func (e *Executor) CheckRetainedMemory(ctx context.Context, compiled *CompiledGraph, inputs *DeviceInputs, targets []OutputSlot, buffers RetainedBuffers) error {
	if e == nil || compiled == nil {
		return errors.New("CUDA memory admission requires an executor and compiled graph")
	}
	arena, pooled, capacity, err := compiled.retainedAllocations(inputs, targets, buffers)
	if err != nil {
		return err
	}
	return e.transfer(ctx, func(state *device.State) error {
		// Initialize library-owned resources before asking for available bytes.
		resources, err := e.ensureResources(state, compiled.needBlas, 0, 0, 0)
		if err != nil {
			return err
		}
		stagingWant := compiled.matmulStagingBytes
		if len(compiled.convolutions) > 0 {
			bytes, err := resources.blas.convolutionStaging(state, compiled.convolutions)
			if err != nil {
				return err
			}
			stagingWant = max(stagingWant, bytes)
		}
		free, err := resources.availableMemory(state)
		if err != nil {
			return err
		}
		// Staging grows before its predecessor is freed, unlike the arena.
		var staging, scores uint64
		if resources.blas != nil {
			staging, scores = resources.blas.stagingBytes, resources.blas.scoreBytes
		}
		var growth, peak uint64
		for _, pair := range [][tensor.PairedExtent]uint64{{stagingWant, staging}, {compiled.attentionScoreBytes, scores}, {compiled.q8InputBytes, resources.q8Input.stagingBytes}} {
			if pair[0] <= pair[1] {
				continue
			}
			transient, err := addMemoryBytes(growth, pair[0])
			if err != nil {
				return err
			}
			peak = max(peak, transient)
			if growth, err = addMemoryBytes(growth, pair[0]-pair[1]); err != nil {
				return err
			}
		}
		// A prompt's read, the graph admitted here, runs one-shot in its own arena, with its prefetch halves where experts
		// lie in host memory.
		arena = compiled.prefetchArena(arena, resources)
		if arena > resources.promptArenaSize {
			if growth, err = addMemoryBytes(growth, arena-resources.promptArenaSize); err != nil {
				return err
			}
		}
		if growth, err = addMemoryBytes(growth, pooled); err != nil {
			return err
		}
		required, err := addMemoryBytes(capacity, max(peak, growth))
		if err != nil {
			return err
		}
		if required > free {
			return &MemoryCapacityError{Required: required, Available: free}
		}
		return nil
	})
}

func addMemoryBytes(left, right uint64) (uint64, error) {
	value, ok := checked.Add64(left, right)
	if !ok {
		return 0, errors.New("CUDA working set size overflows")
	}
	return value, nil
}

func (c *CompiledGraph) retainedAllocations(inputs *DeviceInputs, slots []OutputSlot, buffers RetainedBuffers) (arena, pooled, capacity uint64, err error) {
	if c == nil || inputs != nil && (inputs.compiled != c || len(inputs.Pointers) != int(c.inputCount)) {
		return 0, 0, 0, errors.New("CUDA memory plan inputs belong to another graph")
	}
	targeted := make([]bool, len(c.outputs))
	for _, slot := range slots {
		if uint64(slot) >= uint64(len(targeted)) || targeted[slot] {
			return 0, 0, 0, errors.New("CUDA memory plan output slot is invalid or duplicated")
		}
		targeted[slot] = true
	}
	isTarget := func(index int) bool { return targeted[index] }
	arena = c.retainedExecutionMemory(isTarget).ArenaSize
	storage := make([]bool, len(c.order))
	offsets := make([]uint64, len(c.order))
	bytes, err := c.retainedLayout(isTarget, storage, offsets)
	if err != nil {
		return 0, 0, 0, err
	}
	addPooled := func(bytes uint64) error {
		if bytes == 0 {
			return nil
		}
		bucket, err := deviceBufferBucket(bytes)
		if err == nil {
			pooled, err = addMemoryBytes(pooled, bucket)
		}
		return err
	}
	if err = addPooled(bytes); err != nil {
		return 0, 0, 0, err
	}
	// Reuse the finished layout's marks for inputs the caller will bind.
	// Until then their slots look like ordinary uploads.
	var supplied []bool
	if len(buffers.Inputs) > 0 {
		supplied = storage[:len(c.inputs)]
		clear(supplied)
		for _, group := range buffers.Inputs {
			for _, node := range group {
				slot, ok := c.InputSlot(node)
				if !ok || supplied[slot] {
					return 0, 0, 0, errors.New("CUDA memory plan input is invalid or duplicated")
				}
				supplied[slot] = true
			}
		}
	}
	for slot, node := range c.inputs {
		if _, retained := c.outputIndexes[node]; retained {
			continue
		}
		if (inputs != nil && inputs.Pointers[slot] != 0) || (supplied != nil && supplied[slot]) {
			continue
		}
		bytes, err := node.Shape.Bytes(node.Type)
		if err != nil {
			return 0, 0, 0, err
		}
		if err = addPooled(bytes); err != nil {
			return 0, 0, 0, err
		}
	}
	if err = addPooled(uint64(c.attributeWords) * uint64(unsafe.Sizeof(uint32(0)))); err != nil {
		return 0, 0, 0, err
	}
	if capacity, err = buffers.AllocatedBytes(); err != nil {
		return 0, 0, 0, err
	}
	return arena, pooled, capacity, nil
}

// AllocatedBytes returns the combined charge for new caller-owned buffers.
func (buffers RetainedBuffers) AllocatedBytes() (uint64, error) {
	total, err := AllocatedBytes(buffers.Classed...)
	if err != nil {
		return 0, err
	}
	for _, size := range buffers.Fixed {
		aligned, ok := fixedBufferSize(size)
		if !ok {
			return 0, errors.New("CUDA fixed buffer capacity is invalid")
		}
		if total, err = addMemoryBytes(total, aligned); err != nil {
			return 0, err
		}
	}
	return total, nil
}

// AllocatedBytes returns the size classes used by AllocateDeviceBuffer.
func AllocatedBytes(sizes ...uint64) (uint64, error) {
	var total uint64
	for _, size := range sizes {
		bucket, ok := deviceBufferClass(size)
		if !ok {
			return 0, errors.New("CUDA memory plan capacity is invalid")
		}
		var err error
		if total, err = addMemoryBytes(total, bucket); err != nil {
			return 0, err
		}
	}
	return total, nil
}

// RetainedPoolBytes counts output and feed leases remaining after PrepareCompiled
// has sized the arena and scratch. Supplied inputs receive device pointers at run time.
func (c *CompiledGraph) RetainedPoolBytes(inputs *DeviceInputs, supplied []*tensor.Tensor) (uint64, error) {
	_, pooled, _, err := c.retainedAllocations(inputs, nil, RetainedBuffers{Inputs: [][]*tensor.Tensor{supplied}})
	return pooled, err
}
