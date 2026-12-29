package executor

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"unsafe"

	"overgo/internal/checked"
	"overgo/internal/cuda/cublas"
	"overgo/internal/cuda/cudnn"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/kernel"
	"overgo/internal/hostexpert"
	"overgo/internal/processmeasure"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/planner"
	"overgo/internal/tensor/reference"
)

// Executor: evaluates initial F32 tensor graph on one CUDA worker
type Executor struct {
	mu sync.RWMutex

	worker     *device.Worker
	ownsWorker bool
	closed     bool
	resources  executorResources
	// preloaded closes once the newest background preload has ended (preload).
	preloaded chan struct{}
	// precision is the recordings passes keep of the graphs they run (RecordPrecision), none while none records.
	precision precisionRecords
}

type executorResources struct {
	// released says Close has released the resources, on the worker's turn, which alone writes and reads it.
	released  bool
	experts   ExpertBanks
	modules   [kernelModuleCount]driver.Module
	functions functionSet
	blas      *blasState
	q8Input   q8InputState
	arena     driver.DevicePtr
	arenaSize uint64
	// mergeWork is the working memory adapter merges share (MergeInt8ConvRot), grown to the largest and kept until the
	// executor closes, where each merge had allocated, waited for and freed its own (moss-merge-time).
	mergeWork      driver.DevicePtr
	mergeWorkBytes uint64
	// promptArena is a one-shot run's arena, a prompt's read's, which no captured graph names and a long read gives
	// back (ReleasePromptMemory).
	promptArena     driver.DevicePtr
	promptArenaSize uint64
	// promptArenaLent, stagingLent, scoresLent and q8Lent: the prompt arena, the matmul staging, the attention scores
	// and the Q8 input staging are lent to the experts between reads (ReleasePromptMemory), and taken back before their
	// next use (reclaim), each but the staging only the part the run uses.
	promptArenaLent, stagingLent, scoresLent, q8Lent bool
	scratch                                          executionScratch
	buffers                                          deviceBufferPool
	graphExecs                                       graphExecCache
	arenaUse                                         arenaMetrics
	// promptRouted: the last run through the expert banks was a prompt.
	promptRouted bool
	// routesApplied: an advance has applied the last expert run's routes, while a later run that reads no routed expert
	// ran (a speculative window's draft), so the next expert run launches without one.
	routesApplied bool
}

// ExecutionMetrics is a point-in-time, executor-owned evidence view. Counters
// are monotonic for the executor lifetime; byte fields describe the most
// recent arena requirement and the retained allocation that serves it.
type ExecutionMetrics struct {
	GraphCacheHits         uint64 `json:"graphCacheHits"`
	GraphCacheMisses       uint64 `json:"graphCacheMisses"`
	GraphCaptures          uint64 `json:"graphCaptures"`
	GraphUpdates           uint64 `json:"graphUpdates"`
	GraphInstantiations    uint64 `json:"graphInstantiations"`
	GraphEvictions         uint64 `json:"graphEvictions"`
	GraphUpdateFallbacks   uint64 `json:"graphUpdateFallbacks"`
	GraphDrops             uint64 `json:"graphDrops"`
	GraphCacheEntries      uint64 `json:"graphCacheEntries"`
	GraphCacheCapacity     uint64 `json:"graphCacheCapacity"`
	ArenaRequiredBytes     uint64 `json:"arenaRequiredBytes"`
	ArenaPeakRequiredBytes uint64 `json:"arenaPeakRequiredBytes"`
	ArenaCommittedBytes    uint64 `json:"arenaCommittedBytes"`
	ArenaUnusedBytes       uint64 `json:"arenaUnusedBytes"`
	ArenaGrowths           uint64 `json:"arenaGrowths"`
	// PromptArenaBytes is the one-shot runs' arena, a prompt's read's, which a long read gives back.
	PromptArenaBytes uint64 `json:"promptArenaBytes"`
	// PrefetchedExperts counts the host experts routed prompt nodes copied ahead of the node that reads them.
	PrefetchedExperts uint64 `json:"prefetchedExperts"`
	// Non-arena device-memory owners, so retained device bytes are fully
	// attributed: cuBLAS matmul staging and attention-score staging, the
	// Q8 activation staging, and the buffer pool's total driver residency
	// with the retained free-list share and its cap. Every context-scaled
	// device buffer the executor holds outside the arena appears here.
	BLASStagingBytes  uint64 `json:"blasStagingBytes"`
	BLASScoreBytes    uint64 `json:"blasScoreBytes"`
	Q8StagingBytes    uint64 `json:"q8StagingBytes"`
	PoolTotalBytes    uint64 `json:"poolTotalBytes"`
	PoolRetainedBytes uint64 `json:"poolRetainedBytes"`
	PoolRetainedLimit uint64 `json:"poolRetainedLimit"`
}

type arenaMetrics struct {
	requiredBytes     uint64
	peakRequiredBytes uint64
	growths           uint64
	// capturedBytes is the most arena a captured run has needed: a decode's, which a model without experts keeps after
	// a read that grew its arena (ReleasePromptMemory).
	capturedBytes uint64
}

type executionScratch struct {
	pointers          []driver.DevicePtr
	attributePointers []driver.DevicePtr
	attributeWords    []uint32
	attributes        []tensor.Attributes
	retainedStorage   []bool
	retainedOffsets   []uint64
	replayFrame       []driver.DevicePtr
	// readBack is pinned host memory a retained run's read-back outputs come down into.
	readBack []byte
}

// stagedHostBytes is one part of the bytes a run writes from the host: the feed of the input at order index node, or the attribute words at node -1, at offset in the run's lease.
type stagedHostBytes struct {
	node   int
	data   []byte
	offset uint64
}

const (
	gemmProductScale     = float32(1)
	gemmAccumulatorScale = float32(0)
	// graphExecCacheCapacity: the captured graphs an executor keeps unless its runner raises it (SetGraphExecCapacity), a
	// decode step's; it trades a recapture against the card memory a kept graph holds.
	graphExecCacheCapacity = 4
)
const nativeWeightStagingLimitBytes = uint64(32 << 20)

const deviceAllocationAlignment uint64 = 256

type DeviceValue struct {
	Pointer       driver.DevicePtr
	Shape         tensor.Shape
	CapacityBytes uint64
}

// DeviceBuffer: pooled capacity allocation for stable device values.
type DeviceBuffer struct {
	mu       sync.Mutex
	executor *Executor
	lease    deviceBufferLease
	released bool
}

func (e *Executor) AllocateDeviceBuffer(ctx context.Context, bytes uint64) (*DeviceBuffer, error) {
	return e.allocateDeviceBuffer(ctx, bytes, deviceBufferClass)
}

// AllocateFixedDeviceBuffer is AllocateDeviceBuffer for a buffer kept for the runner's life, at its own size: a size
// class, which lets a freed buffer serve a request near its size, holds up to an eighth more of the card than the
// buffer uses (Flash-Next's QSA cells, 788 MiB, took a class of 896), card memory the expert residency loses, as
// Strata's session carves its buffers from one arena at their sizes.
func (e *Executor) AllocateFixedDeviceBuffer(ctx context.Context, bytes uint64) (*DeviceBuffer, error) {
	return e.allocateDeviceBuffer(ctx, bytes, fixedBufferSize)
}

func (e *Executor) allocateDeviceBuffer(ctx context.Context, bytes uint64, sizeOf func(uint64) (uint64, bool)) (*DeviceBuffer, error) {
	if e == nil || bytes == 0 {
		return nil, errors.New("CUDA device buffer request is invalid")
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return nil, errors.New("CUDA executor is closed")
	}
	var lease deviceBufferLease
	err := e.worker.Do(ctx, func(state *device.State) error {
		var allocateErr error
		lease, allocateErr = e.resources.buffers.acquireCapacity(state, bytes, sizeOf)
		return allocateErr
	})
	if err != nil {
		return nil, err
	}
	return &DeviceBuffer{executor: e, lease: lease}, nil
}

// ErrBufferCapacity is a device buffer's refusal of a value it is released or too small to hold, which a caller that
// grows its buffer answers with a larger one.
var ErrBufferCapacity = errors.New("CUDA device buffer capacity is insufficient")

// Value is the buffer as a single-precision value of shape (ValueAs).
func (b *DeviceBuffer) Value(shape tensor.Shape) (DeviceValue, error) {
	return b.ValueAs(shape, dtype.F32)
}

// ValueAs is the buffer as a value of shape stored as storage.
func (b *DeviceBuffer) ValueAs(shape tensor.Shape, storage dtype.Type) (DeviceValue, error) {
	if b == nil {
		return DeviceValue{}, errors.New("CUDA device buffer is unavailable")
	}
	bytes, err := shape.Bytes(storage)
	if err != nil {
		return DeviceValue{}, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.released || b.lease.pointer == 0 || bytes > b.lease.size {
		return DeviceValue{}, ErrBufferCapacity
	}
	return DeviceValue{Pointer: b.lease.pointer, Shape: shape, CapacityBytes: b.lease.size}, nil
}

func (b *DeviceBuffer) Release() error {
	return ReleaseDeviceBuffers(b)
}

// ReleaseDeviceBuffers: returns one ownership group through one worker transaction, whatever the context says
// (device.Worker.Cleanup).
func ReleaseDeviceBuffers(buffers ...*DeviceBuffer) error {
	active := make([]*DeviceBuffer, 0, len(buffers))
	seen := make(map[*DeviceBuffer]struct{}, len(buffers))
	for _, buffer := range buffers {
		if buffer == nil {
			continue
		}
		if _, duplicate := seen[buffer]; duplicate {
			return errors.New("CUDA device buffer release contains a duplicate")
		}
		seen[buffer] = struct{}{}
		active = append(active, buffer)
	}
	sort.Slice(active, func(left, right int) bool {
		return uintptr(unsafe.Pointer(active[left])) < uintptr(unsafe.Pointer(active[right]))
	})
	for _, buffer := range active {
		buffer.mu.Lock()
	}
	defer func() {
		for _, a := range slices.Backward(active) {
			a.mu.Unlock()
		}
	}()
	var executor *Executor
	leases := make([]deviceBufferLease, 0, len(active))
	owners := make([]*DeviceBuffer, 0, len(active))
	for _, buffer := range active {
		if buffer.released {
			continue
		}
		if buffer.executor == nil {
			return errors.New("CUDA executor is closed")
		}
		if executor == nil {
			executor = buffer.executor
		} else if buffer.executor != executor {
			return errors.New("CUDA device buffer release spans executors")
		}
		leases = append(leases, buffer.lease)
		owners = append(owners, buffer)
	}
	if len(leases) == 0 {
		return nil
	}
	executor.mu.RLock()
	defer executor.mu.RUnlock()
	if executor.closed || executor.worker == nil {
		return errors.New("CUDA executor is closed")
	}
	return executor.worker.Cleanup(func(state *device.State) error {
		// Ownership transfers when this callback runs, even if trimming a
		// returned allocation fails.
		for _, buffer := range owners {
			buffer.released = true
			buffer.lease = deviceBufferLease{}
		}
		return executor.resources.buffers.release(state, leases...)
	})
}

type DeviceCopySegment struct {
	Source driver.DevicePtr
	Bytes  uint64
}

type DeviceCopy struct {
	Shape    tensor.Shape
	Storage  dtype.Type
	Segments []DeviceCopySegment
}

// RetainedOutputs: owns selected graph outputs in standalone device
// allocations; Call Release when values are no longer used
type RetainedOutputs struct {
	mu       sync.Mutex
	executor *Executor
	compiled *CompiledGraph
	values   []DeviceValue
	leases   []deviceBufferLease
	released bool
	// read is the run's read-back outputs' values by output index, which CopyToHost returns with no wait on the card.
	read [][]float32
}

func (r *RetainedOutputs) Value(output *tensor.Tensor) (DeviceValue, bool) {
	if r == nil {
		return DeviceValue{}, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.released {
		return DeviceValue{}, false
	}
	if r.compiled == nil {
		return DeviceValue{}, false
	}
	index, ok := r.compiled.outputIndexes[output]
	if !ok || index >= len(r.values) || r.values[index].Pointer == 0 {
		return DeviceValue{}, false
	}
	return r.values[index], true
}

func (r *RetainedOutputs) CopyToHost(
	ctx context.Context,
	output *tensor.Tensor,
) (reference.Value, error) {
	if r == nil {
		return reference.Value{}, errors.New("CUDA retained output is unavailable")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.released {
		return reference.Value{}, errors.New("CUDA retained output is unavailable")
	}
	if r.compiled == nil {
		return reference.Value{}, errors.New("CUDA retained output is unavailable")
	}
	index, ok := r.compiled.outputIndexes[output]
	if !ok || index >= len(r.values) || r.values[index].Pointer == 0 {
		return reference.Value{}, errors.New("CUDA retained output is unavailable")
	}
	value := r.values[index]
	if index < len(r.read) && r.read[index] != nil {
		return reference.Value{Shape: value.Shape, Data: slices.Clone(r.read[index])}, nil
	}
	elements, err := value.Shape.Elements()
	if err != nil {
		return reference.Value{}, err
	}
	if elements > uint64(math.MaxInt) {
		return reference.Value{}, errors.New("CUDA retained output is too large")
	}
	data := make([]float32, int(elements))
	r.executor.mu.RLock()
	defer r.executor.mu.RUnlock()
	if r.executor.closed || r.executor.worker == nil {
		return reference.Value{}, errors.New("CUDA executor is closed")
	}
	err = r.executor.worker.Do(ctx, func(state *device.State) error {
		return state.Driver.MemcpyDtoH(driver.Bytes(data), value.Pointer)
	})
	return reference.Value{Shape: value.Shape, Data: data}, err
}

// Release returns the outputs' buffers to the pool whatever the context says (device.Worker.Cleanup).
func (r *RetainedOutputs) Release() error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.released {
		return nil
	}
	var releaseErr error
	if r.executor == nil {
		releaseErr = errors.New("CUDA executor is closed")
	} else {
		r.executor.mu.RLock()
		if r.executor.closed || r.executor.worker == nil {
			releaseErr = errors.New("CUDA executor is closed")
		} else {
			releaseErr = r.executor.worker.Cleanup(func(state *device.State) error {
				return r.executor.resources.buffers.release(state, r.leases...)
			})
		}
		r.executor.mu.RUnlock()
	}
	r.released = true
	r.values = nil
	r.leases = nil
	return releaseErr
}

// CopyDeviceValues creates independently owned device values by concatenating
// caller-selected source segments; used for persistent state edits that
// cannot be represented by pointer view
func (e *Executor) CopyDeviceValues(
	ctx context.Context,
	copies []DeviceCopy,
) (*RetainedOutputs, []DeviceValue, error) {
	if e == nil {
		return nil, nil, errors.New("CUDA executor is closed")
	}
	if len(copies) == 0 {
		return nil, nil, errors.New("CUDA device copy list is empty")
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return nil, nil, errors.New("CUDA executor is closed")
	}
	values := make([]DeviceValue, len(copies))
	leases := make([]deviceBufferLease, 0, len(copies))
	err := e.worker.Do(ctx, func(state *device.State) error {
		fail := func(cause error) error {
			releaseErr := e.resources.buffers.release(state, leases...)
			leases = nil
			return errors.Join(cause, releaseErr)
		}
		for index, copySpec := range copies {
			expected, shapeErr := copySpec.Shape.Bytes(copySpec.Storage)
			if shapeErr != nil {
				return fail(shapeErr)
			}
			var bytes uint64
			for _, segment := range copySpec.Segments {
				if segment.Source == 0 || segment.Bytes == 0 {
					return fail(errors.New(
						"CUDA device copy segment is empty",
					))
				}
				if bytes > math.MaxUint64-segment.Bytes {
					return fail(errors.New(
						"CUDA device copy segment size overflows",
					))
				}
				bytes += segment.Bytes
			}
			if bytes != expected {
				return fail(fmt.Errorf(
					"CUDA device copy has %d bytes for shape %v; want %d",
					bytes,
					copySpec.Shape.Slice(),
					expected,
				))
			}
			lease, allocErr := e.resources.buffers.acquire(state, bytes)
			if allocErr != nil {
				return fail(allocErr)
			}
			leases = append(leases, lease)
			pointer := lease.pointer
			var offset uint64
			for _, segment := range copySpec.Segments {
				if uint64(pointer) > math.MaxUint64-offset {
					return fail(errors.New(
						"CUDA device copy destination overflows",
					))
				}
				if copyErr := state.Driver.MemcpyDtoD(
					pointer+driver.DevicePtr(offset),
					segment.Source,
					segment.Bytes,
				); copyErr != nil {
					return fail(copyErr)
				}
				offset += segment.Bytes
			}
			values[index] = DeviceValue{
				Pointer:       pointer,
				Shape:         copySpec.Shape,
				CapacityBytes: expected,
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	return &RetainedOutputs{
		executor: e,
		leases:   leases,
	}, values, nil
}

type executionResult struct {
	host   map[*tensor.Tensor]reference.Value
	values []DeviceValue
	leases []deviceBufferLease
	// read holds the read-back outputs' values by output index (CompiledGraph.ReadBack), nil for the others.
	read [][]float32
}

func hostResult(result *executionResult, err error) (map[*tensor.Tensor]reference.Value, error) {
	if err != nil {
		return nil, err
	}
	return result.host, nil
}

// RetainedTargets: graph-indexed stable output destinations.
type RetainedTargets struct {
	compiled *CompiledGraph
	values   []DeviceValue
	// HeldPrefix asks a fresh prompt to make room for a branch and its
	// next decode before any routed products depend on expert placement.
	HeldPrefix bool
}

// InputSlot: compiled input ordinal.
type InputSlot uint32

// DeviceInputs: graph-indexed resident input pointers.
type DeviceInputs struct {
	compiled         *CompiledGraph
	Pointers         []driver.DevicePtr
	staticAttributes driver.DevicePtr
}

func (c *CompiledGraph) InputSlot(input *tensor.Tensor) (InputSlot, bool) {
	if c == nil || input == nil || input.Op != tensor.OpInput {
		return 0, false
	}
	index, ok := c.orderIndexes[input]
	if !ok || c.nodes[index].operandOffset >= 0 {
		return 0, false
	}
	return InputSlot(-c.nodes[index].operandOffset - 1), true
}

// InputBytes reports the byte extent the compiled graph reads from one
// input slot: the slot's compiled shape in its dtype. A caller binding a
// resident buffer into the slot compares it with the buffer's capacity; a
// smaller buffer would be read past its end by the kernels that consume
// the slot.
func (c *CompiledGraph) InputBytes(slot InputSlot) (uint64, bool, error) {
	if c == nil || int(slot) >= len(c.inputs) {
		return 0, false, nil
	}
	node := c.inputs[slot]
	bytes, err := node.Shape.Bytes(node.Type)
	if err != nil {
		return 0, false, fmt.Errorf("executor: input %d's bytes: %w", slot, err)
	}
	return bytes, true, nil
}

func (c *CompiledGraph) NewDeviceInputs() *DeviceInputs {
	if c == nil {
		return nil
	}
	return &DeviceInputs{compiled: c, Pointers: make([]driver.DevicePtr, c.inputCount)}
}

// BindStaticAttributes uploads the compiled defaults once for a program whose
// device inputs change between layers. The owner keeps the storage alive for
// these inputs. A runtime override still stages the whole table for that run.
func (i *DeviceInputs) BindStaticAttributes(upload func([]uint32) (driver.DevicePtr, error)) error {
	if i == nil || i.compiled == nil || upload == nil || i.staticAttributes != 0 {
		return errors.New("CUDA static attribute binding is invalid")
	}
	if i.compiled.attributeWords == 0 {
		return nil
	}
	words := make([]uint32, i.compiled.attributeWords)
	if err := i.compiled.writeAttributeWords(words, nil); err != nil {
		return err
	}
	ptr, err := upload(words)
	if err != nil {
		return err
	}
	if ptr == 0 {
		return errors.New("CUDA static attribute storage is null")
	}
	i.staticAttributes = ptr
	return nil
}

func (i *DeviceInputs) attributeBase(overrides *RuntimeAttributes) driver.DevicePtr {
	if i == nil || overrides != nil {
		return 0
	}
	return i.staticAttributes
}

func (compiled *CompiledGraph) writeAttributeWords(words []uint32, resolvedAttributes []tensor.Attributes) error {
	clear(words)
	for _, slot := range compiled.attributeSlots {
		attributes := slot.node.Attrs
		if resolvedAttributes != nil && resolvedAttributes[slot.index] != nil {
			attributes = resolvedAttributes[slot.index]
		}
		written, writeErr := tensor.RuntimeAttributeWords(slot.node, attributes, words[slot.offset:slot.offset+slot.words])
		if writeErr != nil {
			return writeErr
		}
		if written != slot.words {
			return errors.New("CUDA runtime attribute changes compiled slot size")
		}
	}
	return nil
}

// Set binds one compiled input node's device pointer into its indexed slot.
// The indexed slots are the ONLY operand contract: the former tensor-keyed
// map layer (BindDeviceInputs) is deleted, so callers bind directly as they
// produce pointers instead of accumulating a map to convert.
func (i *DeviceInputs) Set(node *tensor.Tensor, pointer driver.DevicePtr) error {
	if i == nil || i.compiled == nil {
		return errors.New("CUDA device inputs are unavailable")
	}
	slot, ok := i.compiled.InputSlot(node)
	if !ok {
		return fmt.Errorf("CUDA device input %q is not compiled", node.Name)
	}
	i.Pointers[slot] = pointer
	return nil
}

// Bind resolves the used inputs from an ordered set of graph bindings.
// Valid inputs pruned from this output graph require no operand slot.
func (i *DeviceInputs) Bind(bindings tensor.InputBindings[driver.DevicePtr]) error {
	if i == nil || i.compiled == nil {
		return errors.New("CUDA device inputs are unavailable")
	}
	for _, binding := range bindings {
		if binding.Node != nil && binding.Node.Op == tensor.OpInput {
			if _, used := i.compiled.InputSlot(binding.Node); !used {
				continue
			}
		}
		if err := i.Set(binding.Node, binding.Value); err != nil {
			return err
		}
	}
	return nil
}

// RuntimeAttributes: graph-indexed per-execution attribute overrides.
type RuntimeAttributes struct {
	compiled *CompiledGraph
	values   []tensor.Attributes
	// launchArguments holds whether an override reaches its kernel as a launch argument.
	//   - a captured graph replays its launch arguments unchanged, so such a graph is never captured
	//   - an attention the decode kernel does not serve is such an override (a multi-token span, sinks, ALiBi, a block mask)
	//   - so is a cell attention whose prompt chunk reads its own keys and values where it starts the cells
	//     (freshPromptOf): its first cell decides on host which attention it launches
	launchArguments bool
}

// NewRuntimeAttributes: indexed override slots.
func (c *CompiledGraph) NewRuntimeAttributes() *RuntimeAttributes {
	if c == nil {
		return nil
	}
	return &RuntimeAttributes{compiled: c, values: make([]tensor.Attributes, len(c.order))}
}

// Set: validated runtime attribute override.
//   - a pointer to a per-step attribute type is checked by the value it points to and kept, so its owner changes the value between executions
func (a *RuntimeAttributes) Set(node *tensor.Tensor, attributes tensor.Attributes) error {
	if a == nil || a.compiled == nil {
		return errors.New("CUDA runtime attributes are unavailable")
	}
	index, ok := a.compiled.orderIndexes[node]
	if !ok || attributes == nil {
		return errors.New("CUDA runtime attribute target is invalid")
	}
	resolved, err := resolveRuntimeAttributes(attributes)
	if err != nil {
		return err
	}
	if err := tensor.ValidateOperationAttributes(node.Op, resolved); err != nil {
		return err
	}
	if err := a.compiled.validateRuntimeAttributes(index, resolved); err != nil {
		return err
	}
	a.values[index] = attributes
	attention, isAttention := resolved.(tensor.AttentionAttributes)
	// The same graph can also run without overrides. A previous capture must have
	// used the device count too, or the two executions cannot share its frame.
	a.launchArguments = a.launchArguments || isAttention &&
		(!decodeAttention(node, node.Attrs.(tensor.AttentionAttributes)) || !decodeAttention(node, attention))
	// A QSA step of several tokens passes its first cell and active blocks as launch arguments; a token's step and a
	// verify window's rows read only their staged step records, so a window's graph is captured as verify.cpp
	// record_window's is.
	qsa, isQSA := resolved.(tensor.QSAAttentionAttributes)
	a.launchArguments = a.launchArguments || isQSA && len(qsa.Cells) > 1 && !qsa.InPlace
	_, fresh := freshPromptOf(node)
	a.launchArguments = a.launchArguments || fresh
	return nil
}

func resolveRuntimeAttributes(attributes tensor.Attributes) (tensor.Attributes, error) {
	switch value := attributes.(type) {
	case *tensor.GetRowsAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.RoPEAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.RoPEMultiAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.AttentionAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.CacheAppendAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.TopKAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.SparseAttentionAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.QSAAttentionAttributes:
		if value != nil {
			return *value, nil
		}
	case *tensor.CellAttentionAttributes:
		if value != nil {
			return *value, nil
		}
	default:
		return attributes, nil
	}
	return nil, errors.New("CUDA runtime attribute binding is nil")
}

// attentionTokenAxis is the token axis of an attention operand's [head dimension, heads, tokens] layout.
const attentionTokenAxis = 2

func (c *CompiledGraph) validateRuntimeAttributes(index int, attributes tensor.Attributes) error {
	node := c.order[index]
	sameLength := func(left, right []uint32) bool { return len(left) == len(right) }
	switch node.Op {
	case tensor.OpGetRows:
		initial, next := node.Attrs.(tensor.GetRowsAttributes), attributes.(tensor.GetRowsAttributes)
		if !sameLength(initial.Rows, next.Rows) {
			return errors.New("CUDA runtime row count changes compiled shape")
		}
		rowCount := node.Inputs[0].Shape.Dims[node.Inputs[0].Shape.Rank-1]
		for _, row := range next.Rows {
			if uint64(row) >= rowCount {
				return errors.New("CUDA runtime row exceeds input table")
			}
		}
	case tensor.OpRoPENeoX, tensor.OpRoPENormal:
		initial, next := node.Attrs.(tensor.RoPEAttributes), attributes.(tensor.RoPEAttributes)
		if !sameLength(node.Attrs.(tensor.RoPEAttributes).Positions, attributes.(tensor.RoPEAttributes).Positions) ||
			initial.NativeBF16 != next.NativeBF16 ||
			initial.RotaryDimensions != next.RotaryDimensions ||
			initial.FrequencyBase != next.FrequencyBase ||
			initial.FrequencyScale != next.FrequencyScale ||
			initial.OriginalContext != next.OriginalContext ||
			initial.ExtFactor != next.ExtFactor ||
			initial.AttentionFactor != next.AttentionFactor ||
			initial.BetaFast != next.BetaFast || initial.BetaSlow != next.BetaSlow {
			return errors.New("CUDA runtime RoPE override changes compiled policy")
		}
	case tensor.OpRoPEMulti:
		initial, next := node.Attrs.(tensor.RoPEMultiAttributes), attributes.(tensor.RoPEMultiAttributes)
		for axis := range initial.Positions {
			if !sameLength(initial.Positions[axis], next.Positions[axis]) {
				return errors.New("CUDA runtime multi-RoPE position count changes compiled shape")
			}
		}
		if initial.NativeBF16 != next.NativeBF16 || initial.Layout != next.Layout || initial.InterleavedSections != next.InterleavedSections ||
			initial.Sections != next.Sections || initial.RotaryDimensions != next.RotaryDimensions ||
			initial.FrequencyBase != next.FrequencyBase || initial.FrequencyScale != next.FrequencyScale {
			return errors.New("CUDA runtime multi-RoPE override changes compiled policy")
		}
	case tensor.OpL2Norm:
		initial, next := node.Attrs.(tensor.L2NormAttributes), attributes.(tensor.L2NormAttributes)
		if initial.NativeBF16 != next.NativeBF16 || initial.NativeBF16 && initial != next {
			return errors.New("CUDA runtime L2Norm override changes compiled source policy")
		}
	case tensor.OpAttention:
		initial, next := node.Attrs.(tensor.AttentionAttributes), attributes.(tensor.AttentionAttributes)
		frame := c.nodes[index]
		if (initial.NativeMath || initial.EightBit || initial.Int8 || frame.skipped || frame.fusion != nil) && initial != next {
			return errors.New("CUDA attention kernel requires its compiled static policy")
		}
		queryStart, logicalTokens := uint64(next.QueryStart), uint64(next.KeyValueTokens)
		initial.QueryStart, next.QueryStart = 0, 0
		initial.KeyValueTokens, next.KeyValueTokens = 0, 0
		capacity := node.Inputs[1].Shape.Dims[attentionTokenAxis]
		logicalTokens = cmp.Or(logicalTokens, capacity)
		queryTokens := node.Inputs[0].Shape.Dims[attentionTokenAxis]
		if initial != next || logicalTokens > capacity ||
			(next.Causal && queryStart+queryTokens > logicalTokens) {
			return errors.New("CUDA runtime attention override changes compiled policy or exceeds capacity")
		}
	case tensor.OpQSAAttention:
		// A replayed QSA step takes the next tokens' cells over the same state: the token count, the capacity and the
		// epsilon are compiled, the cells consecutive and inside the state.
		initial, next := node.Attrs.(tensor.QSAAttentionAttributes), attributes.(tensor.QSAAttentionAttributes)
		if len(next.Cells) != len(initial.Cells) || next.Capacity != initial.Capacity || next.Epsilon != initial.Epsilon ||
			next.InPlace != initial.InPlace {
			return errors.New("CUDA runtime QSA override changes compiled policy")
		}
		for index, cell := range next.Cells {
			if cell >= next.Capacity || index > 0 && cell != next.Cells[index-1]+1 {
				return errors.New("CUDA runtime QSA cells are not consecutive inside the state")
			}
		}
		if !next.InPlace && len(node.Inputs) == tensor.QSAAttentionInputs+tensor.QSAStreamMapInputs &&
			tensor.QSAStreamNeedsStage(next.Cells[0], uint32(len(next.Cells)), qsaStreamSlots(node)) {
			return errors.New("CUDA runtime QSA prefix needs an unbound staging pool")
		}
	case tensor.OpCellAttention:
		// A replayed cell attention step takes the next tokens' cells over the same state: the token count, the
		// capacity, row boundaries, window and scale are compiled.
		initial, next := node.Attrs.(tensor.CellAttentionAttributes), attributes.(tensor.CellAttentionAttributes)
		if len(next.Cells) != len(initial.Cells) || next.Capacity != initial.Capacity || next.Window != initial.Window ||
			next.Scale != initial.Scale || next.FreshPrompt != initial.FreshPrompt || next.MMQ != initial.MMQ || !slices.Equal(next.Bases, initial.Bases) {
			return errors.New("CUDA runtime cell attention override changes compiled policy")
		}
		if err := next.ValidateCells(); err != nil {
			return err
		}
		if cellDecodes(node) && len(next.Reach) != 0 {
			// A short prefix can read ahead within the same partials.
			// Only the actual range must fit the captured grid.
			chunks := cellChunks(cellReadCapacity(initial))
			for i := range next.Cells {
				if _, count := next.ReadsAt(i); cellChunks(int64(count)) > chunks {
					return errors.New("CUDA runtime cell reach exceeds the compiled decode span")
				}
			}
		}
	case tensor.OpCacheAppend:
		initial, next := node.Attrs.(tensor.CacheAppendAttributes), attributes.(tensor.CacheAppendAttributes)
		if initial.Axis != next.Axis || next.Axis >= uint32(node.Shape.Rank) ||
			uint64(next.Offset)+node.Inputs[1].Shape.Dims[next.Axis] > node.Shape.Dims[next.Axis] {
			return errors.New("CUDA runtime cache append exceeds compiled capacity")
		}
	case tensor.OpTopK:
		// A block selection writes K blocks and then the tokens after the last complete block.
		//   - the blocks complete before the last query <= the scored blocks, so its tail stays inside one block
		//   - the written tokens <= the row width
		initial, next := node.Attrs.(tensor.TopKAttributes), attributes.(tensor.TopKAttributes)
		queryEnd := uint64(next.QueryStart) + node.Inputs[0].Shape.Dims[1]
		initial.QueryStart, next.QueryStart = 0, 0
		if initial != next || next.BlockSize == 0 || queryEnd/uint64(next.BlockSize) > node.Inputs[0].Shape.Dims[0] ||
			min((uint64(next.K)+1)*uint64(next.BlockSize)-1, queryEnd) > node.Shape.Dims[0] {
			return errors.New("CUDA runtime block selection changes compiled policy or exceeds its blocks")
		}
	case tensor.OpSparseAttention:
		initial, next := node.Attrs.(tensor.SparseAttentionAttributes), attributes.(tensor.SparseAttentionAttributes)
		queryEnd := uint64(next.QueryStart) + node.Inputs[0].Shape.Dims[attentionTokenAxis]
		initial.QueryStart, next.QueryStart = 0, 0
		if initial != next || queryEnd > node.Inputs[1].Shape.Dims[attentionTokenAxis] {
			return errors.New("CUDA runtime sparse attention changes compiled policy or exceeds capacity")
		}
	default:
		return fmt.Errorf("CUDA operation %s has no runtime parameters", node.Op)
	}
	return nil
}

// OutputSlot: compiled output ordinal.
type OutputSlot uint32

// OutputSlot resolves one graph output to its stable ordinal.
func (c *CompiledGraph) OutputSlot(output *tensor.Tensor) (OutputSlot, bool) {
	if c == nil {
		return 0, false
	}
	index, ok := c.outputIndexes[output]
	return OutputSlot(index), ok
}

// NewRetainedTargets allocates target slots for this compiled graph.
func (c *CompiledGraph) NewRetainedTargets() *RetainedTargets {
	if c == nil {
		return nil
	}
	return &RetainedTargets{compiled: c, values: make([]DeviceValue, len(c.outputs))}
}

// Set assigns one compiled output slot.
func (t *RetainedTargets) Set(output *tensor.Tensor, value DeviceValue) error {
	if t == nil || t.compiled == nil {
		return errors.New("CUDA retained targets are unavailable")
	}
	index, ok := t.compiled.outputIndexes[output]
	if !ok {
		return errors.New("CUDA retained target is not a compiled output")
	}
	return t.SetSlot(OutputSlot(index), value)
}

// SetSlot assigns one precompiled output slot.
func (t *RetainedTargets) SetSlot(slot OutputSlot, value DeviceValue) error {
	if t == nil || t.compiled == nil || uint64(slot) >= uint64(len(t.values)) {
		return errors.New("CUDA retained target slot is invalid")
	}
	t.values[slot] = value
	return nil
}

// CompiledGraph: validated order and memory plan for repeated execution.
type CompiledGraph struct {
	outputs       []*tensor.Tensor
	outputIndexes map[*tensor.Tensor]int
	outputViews   []retainedStorageView
	outputAliases []bool
	order         []*tensor.Tensor
	orderIndexes  map[*tensor.Tensor]int
	inputCount    uint32
	// inputs is each input slot's node, in slot order.
	inputs []*tensor.Tensor
	// expertUse is the last validateExpertUses answer and its source.
	expertUse           atomic.Pointer[expertUse]
	operandSlots        []int
	nodes               []compiledNode
	launches            []int
	attributeSlots      []dynamicAttributeSlot
	attributeWords      int
	memory              planner.Plan
	retainedMemory      planner.Plan
	retainedAliasMemory planner.Plan
	// memoryAt, retainedAt and aliasAt are each plan's arena offset of every node in order, absentOffset where it
	// places none.
	//   - a run reads them by index because a map lookup a node held each Flash-Next launch about 60 us
	memoryAt, retainedAt, aliasAt []uint64
	// fusions: rewrite-only descriptors; released after launch compilation.
	fusions         map[*tensor.Tensor]*compiledFusion
	elided          map[*tensor.Tensor]struct{}
	q8Emit          map[*tensor.Tensor]struct{}
	targetContracts []tensor.OutputTargetContract
	externalOutputs bool
	skipped         map[*tensor.Tensor]struct{}
	stagedOnly      map[*tensor.Tensor]struct{}
	needBlas        bool
	readsRoutes     bool
	q8InputBytes    uint64
	// q81Offset and q81Bytes place the K-quant products' q8_1 activations (kQuantProducts) in the q8 staging, past
	// every q8 input the graph stages; q81Bytes is zero in a graph with no such product.
	q81Offset, q81Bytes uint64
	// matmulStagingBytes: shared exact-weight or tensor-core-input scratch.
	matmulStagingBytes uint64
	convolutions       []cudnn.Shape
	// attentionScoreBytes: cuBLAS attention score staging ([heads][chunk][keys] F32)
	// and the routed-expert scratch, each live only inside its own node.
	attentionScoreBytes uint64
	// doorbellSlots and doorbellWidth bound the routed slots and the token width a decode group of a routed node hands
	// the CPU (moeDoorbell); doorbellRings are the routed nodes a captured run rings for, in launch order.
	doorbellSlots, doorbellWidth uint64
	doorbellRings                []*tensor.Tensor
	// prefetches are the routed prompt nodes, in launch order, whose host experts the one before each copies ahead
	// (moePrefetch), and prefetchBytes the halves a run of them takes past its arena's plan where experts lie in host memory.
	prefetches    []*tensor.Tensor
	prefetchBytes uint64
	// readBack marks the outputs a retained run copies to host memory before it ends (ReadBack).
	readBack []bool
}

// IndexedGraph owns compiled topology and indexed device inputs.
type IndexedGraph struct {
	Graph  *CompiledGraph
	Inputs *DeviceInputs
}

type compiledNode struct {
	operandOffset int
	fusion        *compiledFusion
	view          tensor.StorageView
	aliases       bool
	skipped       bool
	stagedOnly    bool
	launcher      nodeLauncher
	// output is the node's output index plus one, zero for a node no output names: a run reads it for every node,
	// where outputIndexes would take a map lookup each.
	output int32
}

// outputIndex is the output index a node's frame names, as outputIndexes holds it: zero and false for a node no
// output names.
func (n compiledNode) outputIndex() (int, bool) {
	return max(int(n.output)-1, 0), n.output > 0
}

type compiledFusionKind uint8

const (
	compiledFusionWeightedRMS compiledFusionKind = iota + 1
	compiledFusionActivatedGate
	compiledFusionPackedFeed
	compiledFusionPackedHeads
	compiledFusionGELUTanh
	compiledFusionLayerNormModulate
	compiledFusionWeightedRMSGate
	compiledFusionBF16Append
	compiledFusionBF16ArgmaxPartials
	compiledFusionBF16ArgmaxReduction
	compiledFusionRopeAppend
	compiledFusionBF16Gate
	compiledFusionBF16ProjAdd
	compiledFusionBF16Attention
	compiledFusionBF16Linear
	compiledFusionQ8ArgmaxPartials
	compiledFusionQ8ArgmaxReduction
	compiledFusionStreamSum
	compiledFusionStreamCombine
	compiledFusionScaledActivation
	compiledFusionQ8Pair
	compiledFusionQ8PairPeer
	compiledFusionQ8GatedAdd
	compiledFusionRoundedElementwise
	compiledFusionMOSSSitu
	compiledFusionMOSSRotary
	compiledFusionSpatialSiLU
	compiledFusionMOSSNorm
	compiledFusionGatedAdd
	compiledFusionInt8Prologue
	compiledFusionInt8GatedAdd
	compiledFusionMOSSNormRotary
	compiledFusionInt8NormRotary
	// compiledFusionMOSSSituHalves is a MOSS SiTU of a product's halves (tensor.OpMOSSSituHalves) as an int8 product's
	// prologue computes it (applyInt8PrologueRewrite), its one operand the product.
	compiledFusionMOSSSituHalves
	compiledFusionAxisRoPE
	compiledFusionGatedBiasAdd
	compiledFusionGatedRMS
	compiledFusionBF16GeluLinear
	compiledFusionPartialRotary
	compiledFusionCacheRows
	// compiledFusionKinds follows the last kind, so every kind lies below it: a kind no edge case folds is refused
	// without the card (TestEveryFusionKindHasAnEdgeCase).
	compiledFusionKinds
)

type compiledFusion struct {
	cacheCounts []uint32
	// Private rounded activations feeding their projections.
	packedInput, packedOutput bool
	kind                      compiledFusionKind
	operandOffset             int
	operandCount              int
	operands                  []*tensor.Tensor
	emitQ8                    bool
	peer                      *tensor.Tensor
	roundProducts             bool
	// rounded is the elementwise product a BF16 rounding folds into (applyRoundedElementwiseRewrite).
	rounded *tensor.Tensor
	// prologue is the fused norm or SITU activation an int8 ConvRot product computes as it quantizes its activation
	// (applyInt8PrologueRewrite).
	prologue *compiledFusion
	// product is the int8 ConvRot product a gated residual sum, or a MOSS norm and rotation, runs as its own
	// (applyInt8GatedAddRewrite, applyInt8NormRotaryRewrite).
	product *tensor.Tensor
	// Only the active kernel carries parameters. Keep concrete types out of
	// the shared launch frame so a layout change stays local to its users.
	payload any
}

// Read each payload only after its kind has selected the kernel.
func (f *compiledFusion) activatedGate() activatedGateFusion { return f.payload.(activatedGateFusion) }
func (f *compiledFusion) axisRoPE() axisRoPEFusion           { return f.payload.(axisRoPEFusion) }
func (f *compiledFusion) bf16Append() bf16AppendFusion       { return f.payload.(bf16AppendFusion) }
func (f *compiledFusion) bf16Attention() bf16AttentionFusion { return f.payload.(bf16AttentionFusion) }
func (f *compiledFusion) bf16Gate() bf16GateFusion           { return f.payload.(bf16GateFusion) }
func (f *compiledFusion) bf16GeluLinear() bf16GeluLinearFusion {
	return f.payload.(bf16GeluLinearFusion)
}
func (f *compiledFusion) bf16ProjAdd() bf16ProjAddFusion   { return f.payload.(bf16ProjAddFusion) }
func (f *compiledFusion) gatedBiasAdd() gatedBiasAddFusion { return f.payload.(gatedBiasAddFusion) }
func (f *compiledFusion) geluTanh() geluTanhFusion         { return f.payload.(geluTanhFusion) }
func (f *compiledFusion) layerNorm() layerNormModulateFusion {
	return f.payload.(layerNormModulateFusion)
}
func (f *compiledFusion) norm() mossNormFusion         { return f.payload.(mossNormFusion) }
func (f *compiledFusion) q8Pair() q8PairFusion         { return f.payload.(q8PairFusion) }
func (f *compiledFusion) ropeAppend() ropeAppendFusion { return f.payload.(ropeAppendFusion) }
func (f *compiledFusion) scaledActivation() scaledActivationFusion {
	return f.payload.(scaledActivationFusion)
}
func (f *compiledFusion) situ() mossSituFusion               { return f.payload.(mossSituFusion) }
func (f *compiledFusion) streamCombine() streamCombineFusion { return f.payload.(streamCombineFusion) }
func (f *compiledFusion) streamSum() streamSumFusion         { return f.payload.(streamSumFusion) }
func (f *compiledFusion) weightedGate() weightedRMSGateFusion {
	return f.payload.(weightedRMSGateFusion)
}
func (f *compiledFusion) weightedRMS() weightedRMSFusion { return f.payload.(weightedRMSFusion) }

func (f *compiledFusion) packedFeed() (*tensor.Tensor, uint32, geluTanhFusion) {
	if gelu, ok := f.payload.(geluTanhFusion); ok {
		return gelu.input, 1, gelu
	}
	return f.activatedGate().gate, 2, geluTanhFusion{}
}

type dynamicAttributeSlot struct {
	node   *tensor.Tensor
	index  int
	offset int
	words  int
}

// graphPointerTable resolves setup-only tensor addresses.
type graphPointerTable struct {
	indexes map[*tensor.Tensor]int
	values  []driver.DevicePtr
}

func newGraphPointerTable(compiled *CompiledGraph, scratch *[]driver.DevicePtr) graphPointerTable {
	values := prepareAttributePointers(scratch, len(compiled.order))
	return graphPointerTable{indexes: compiled.orderIndexes, values: values}
}

func (p graphPointerTable) get(node *tensor.Tensor) driver.DevicePtr {
	return p.values[p.indexes[node]]
}

func (p graphPointerTable) set(node *tensor.Tensor, pointer driver.DevicePtr) {
	p.values[p.indexes[node]] = pointer
}

// prepareAttributePointers resets graph-indexed invocation addresses.
func prepareAttributePointers(scratch *[]driver.DevicePtr, count int) []driver.DevicePtr {
	if cap(*scratch) < count {
		*scratch = make([]driver.DevicePtr, count)
	}
	values := (*scratch)[:count]
	clear(values)
	return values
}

// launchPointerFrame: precompiled output/input slots.
type launchPointerFrame struct {
	arena   driver.DevicePtr
	ctx     context.Context
	experts ExpertBanks
	// doorbell is a captured run's, whose decode groups ring for the CPU's experts (moeDoorbell); nil otherwise.
	doorbell  *moeDoorbell
	values    []driver.DevicePtr
	slots     []int
	attribute driver.DevicePtr
}

func (p launchPointerFrame) output() driver.DevicePtr {
	return p.values[p.slots[0]]
}

func (p launchPointerFrame) input(index int) driver.DevicePtr {
	return p.values[p.slots[index+1]]
}

func compileFusion(compiled *CompiledGraph, node *tensor.Tensor) (*compiledFusion, error) {
	fusion := compiled.fusions[node]
	if fusion == nil {
		return nil, nil
	}
	fusion.operandOffset = len(compiled.operandSlots)
	fusion.operandCount = len(fusion.operands) + 1
	fusion.emitQ8 = hasTensor(compiled.q8Emit, node)
	appendSlot := func(operand *tensor.Tensor) error {
		slot, ok := compiled.orderIndexes[operand]
		if !ok {
			return errors.New("CUDA fusion operand is outside the compiled graph")
		}
		compiled.operandSlots = append(compiled.operandSlots, slot)
		return nil
	}
	if err := appendSlot(node); err != nil {
		return nil, err
	}
	for _, operand := range fusion.operands {
		if err := appendSlot(operand); err != nil {
			return nil, err
		}
	}
	fusion.operands = nil
	return fusion, nil
}

func hasTensor[T any](values map[*tensor.Tensor]T, node *tensor.Tensor) bool {
	_, ok := values[node]
	return ok
}

const conv2DStagingBytes = uint64(128 << 20)

type retainedStorageView struct {
	source      *tensor.Tensor
	sourceIndex int
	byteOffset  uint64
}

func resolveRetainedStorageView(output *tensor.Tensor) (retainedStorageView, bool, error) {
	current := output
	var byteOffset uint64
	for {
		view, aliases, err := tensor.ResolveStorageView(current)
		if err != nil {
			return retainedStorageView{}, false, err
		}
		if !aliases {
			break
		}
		offset, err := view.ByteOffset(current.Type)
		if err != nil || byteOffset > math.MaxUint64-offset {
			return retainedStorageView{}, false, errors.Join(err, errors.New("CUDA retained view offset overflows"))
		}
		byteOffset += offset
		current = current.Inputs[view.Input]
	}
	if current == output || current.Op == tensor.OpInput {
		return retainedStorageView{}, false, nil
	}
	// A view holding less than half a source of at least 1 MiB is copied into
	// storage of its own, so the source dies with the run's other
	// intermediates: a long prompt's recurrent state, a few MB at the tail of
	// an output of every token's activations, kept each layer's whole output
	// alive. A smaller source keeps the view an alias, a copy saving little.
	viewBytes, viewErr := output.Shape.Bytes(output.Type)
	sourceBytes, sourceErr := current.Shape.Bytes(current.Type)
	if viewErr != nil || sourceErr != nil {
		return retainedStorageView{}, false, errors.Join(viewErr, sourceErr)
	}
	if sourceBytes >= retainedViewCopyFloorBytes && viewBytes < sourceBytes/retainedViewCopyRatio {
		return retainedStorageView{}, false, nil
	}
	return retainedStorageView{source: current, byteOffset: byteOffset}, true, nil
}

const (
	// retainedViewCopyRatio: a retained view smaller than its source divided
	// by this is copied out rather than keeping its source alive.
	retainedViewCopyRatio = 2
	// retainedViewCopyFloorBytes: the source size below which a retained view
	// stays an alias.
	retainedViewCopyFloorBytes = uint64(1 << 20)
)

type deviceAddressRange struct {
	first uint64
	last  uint64
}

func newDeviceAddressRange(pointer driver.DevicePtr, bytes uint64) (deviceAddressRange, error) {
	first := uint64(pointer)
	if pointer == 0 || bytes == 0 || first > math.MaxUint64-bytes {
		return deviceAddressRange{}, errors.New("CUDA device range is invalid")
	}
	return deviceAddressRange{first: first, last: first + bytes}, nil
}

func deviceRangesOverlap(left, right deviceAddressRange) bool {
	return left.first < right.last && right.first < left.last
}

func validateRetainedTargetAlias(
	node *tensor.Tensor,
	fusion *compiledFusion,
	target DeviceValue,
	contract tensor.OutputTargetContract,
	pointers graphPointerTable,
) error {
	outputRange, err := newDeviceAddressRange(target.Pointer, contract.Bytes)
	if err != nil {
		return err
	}
	// A fused node reads its fusion's operands; the inputs it skipped hold no memory.
	inputs := node.Inputs
	if fusion != nil {
		inputs = fusion.operands
	}
	for position, input := range inputs {
		index := position
		if fusion != nil {
			index = slices.Index(node.Inputs, input)
		}
		inputBytes, sizeErr := input.Shape.Bytes(input.Type)
		if sizeErr != nil {
			return sizeErr
		}
		inputRange, rangeErr := newDeviceAddressRange(pointers.get(input), inputBytes)
		if rangeErr != nil {
			return rangeErr
		}
		if !deviceRangesOverlap(outputRange, inputRange) {
			continue
		}
		alias := contract.Alias
		if alias == nil || alias.Input != index || target.Pointer != pointers.get(input) ||
			alias.InitializedBytes != inputBytes ||
			alias.WriteOffsetBytes > contract.Bytes ||
			alias.WriteBytes > contract.Bytes-alias.WriteOffsetBytes {
			return fmt.Errorf(
				"CUDA retained target for tensor %d overlaps input %d without an exact alias contract",
				node.ID, index,
			)
		}
	}
	return nil
}

func retainedOutputLayout(
	compiled *CompiledGraph,
	storage []bool,
	offsets []uint64,
) (uint64, error) {
	var total uint64
	for index, node := range compiled.order {
		if !storage[index] {
			continue
		}
		offset, ok := checked.Align(total, deviceAllocationAlignment)
		if !ok {
			return 0, errors.New("CUDA retained output offset overflows")
		}
		bytes, err := node.Shape.Bytes(node.Type)
		if err != nil || offset > math.MaxUint64-bytes {
			return 0, errors.Join(err, errors.New("CUDA retained output size overflows"))
		}
		offsets[index] = offset
		total = offset + bytes
	}
	return total, nil
}

func (c *CompiledGraph) retainedLayout(targeted func(int) bool, storage []bool, offsets []uint64) (uint64, error) {
	clear(storage)
	clear(offsets)
	for index, output := range c.outputs {
		if targeted(index) {
			continue
		}
		if c.outputAliases[index] {
			storage[c.outputViews[index].sourceIndex] = true
		} else {
			storage[c.orderIndexes[output]] = true
		}
	}
	return retainedOutputLayout(c, storage, offsets)
}

// Compile: validates and plans an immutable tensor graph.
func Compile(outputs ...*tensor.Tensor) (*CompiledGraph, error) {
	return tensor.CompileFor(CompileProgram, outputs...)
}

// CompileExternal plans outputs in caller-owned device buffers.
func CompileExternal(outputs ...*tensor.Tensor) (*CompiledGraph, error) {
	return tensor.CompileFor(func(program tensor.Program) (*CompiledGraph, error) {
		return compileGraph(true, program)
	}, outputs...)
}

// CompileIndexed compiles managed outputs and allocates indexed inputs.
func CompileIndexed(outputs ...*tensor.Tensor) (*IndexedGraph, error) {
	return indexedGraph(Compile(outputs...))
}

// CompileExternalIndexed compiles caller-owned outputs and indexed inputs.
func CompileExternalIndexed(outputs ...*tensor.Tensor) (*IndexedGraph, error) {
	return indexedGraph(CompileExternal(outputs...))
}

func indexedGraph(graph *CompiledGraph, err error) (*IndexedGraph, error) {
	if err != nil {
		return nil, err
	}
	return &IndexedGraph{Graph: graph, Inputs: graph.NewDeviceInputs()}, nil
}

// CompileProgram plans one validated neutral tensor program for CUDA.
func CompileProgram(program tensor.Program) (*CompiledGraph, error) {
	return compileGraph(false, program)
}

func compileGraph(externalOutputs bool, program tensor.Program) (*CompiledGraph, error) {
	if err := program.RequireBackend(tensor.BackendCUDA); err != nil {
		return nil, err
	}
	outputs := program.Outputs()
	order := program.Order()
	compiled := &CompiledGraph{
		outputs:         slices.Clone(outputs),
		outputIndexes:   make(map[*tensor.Tensor]int, len(outputs)),
		outputViews:     make([]retainedStorageView, len(outputs)),
		outputAliases:   make([]bool, len(outputs)),
		targetContracts: make([]tensor.OutputTargetContract, len(outputs)),
		externalOutputs: externalOutputs,
		order:           order,
		orderIndexes:    make(map[*tensor.Tensor]int, len(order)),
	}
	for index, node := range order {
		compiled.orderIndexes[node] = index
		words, slotErr := tensor.RuntimeAttributeWords(node, node.Attrs, nil)
		if slotErr != nil {
			return nil, slotErr
		}
		if words > 0 {
			compiled.attributeSlots = append(compiled.attributeSlots, dynamicAttributeSlot{
				node: node, index: index, offset: compiled.attributeWords, words: words,
			})
			compiled.attributeWords += words
		}
	}
	uses := make(map[*tensor.Tensor]int, len(order))
	consumers := make(map[*tensor.Tensor][]*tensor.Tensor, len(order))
	outputSet := make(map[*tensor.Tensor]struct{}, len(outputs))
	for index, output := range outputs {
		if _, duplicate := compiled.outputIndexes[output]; duplicate {
			return nil, errors.New("CUDA compiled graph contains a duplicate output")
		}
		compiled.outputIndexes[output] = index
		outputSet[output] = struct{}{}
		view, aliases, viewErr := resolveRetainedStorageView(output)
		if viewErr != nil {
			return nil, viewErr
		}
		compiled.outputViews[index] = view
		compiled.outputAliases[index] = aliases
		if aliases {
			compiled.outputViews[index].sourceIndex = compiled.orderIndexes[view.source]
		}
		contract, contractErr := tensor.CompileOutputTargetContract(output)
		if contractErr != nil {
			return nil, contractErr
		}
		compiled.targetContracts[index] = contract
	}
	for _, node := range order {
		for _, input := range node.Inputs {
			uses[input]++
			consumers[input] = append(consumers[input], node)
		}
	}
	for _, node := range order {
		// A fresh prompt chunk the strided-batched path reads keeps its scores in the matmul staging, a query row at
		// least.
		if read, fresh := freshPromptOf(node); fresh && !read.flash {
			compiled.needBlas = true
			compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, read.rowBytes)
		}
		if node.Op == tensor.OpGatedDeltaNet && node.Attrs.(tensor.GatedDeltaNetAttributes).Chunked {
			bytes, err := deltaChunkStagingBytes(node)
			if err != nil {
				return nil, err
			}
			compiled.needBlas = true
			compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, bytes)
		}
		if node.Op == tensor.OpRMSNorm && node.Attrs.(tensor.RMSNormAttributes).Native {
			if _, _, err := tensor.NativeReductionGeometry(node.Shape, false); err != nil {
				return nil, err
			}
		}
		if node.Op == tensor.OpL2Norm && node.Attrs.(tensor.L2NormAttributes).NativeBF16 {
			if _, _, err := tensor.NativeReductionGeometry(node.Shape, true); err != nil {
				return nil, err
			}
		}
		if (node.Op == tensor.OpMulMat || node.Op == tensor.OpGroupedMulMat) &&
			(node.Inputs[0].Type == dtype.F32 || node.Inputs[0].Type == dtype.BF16) {
			compiled.needBlas = true
		}
		if node.Op == tensor.OpMulMat && node.Inputs[0].Type == dtype.I8ConvRot && !int8ConvRotMulMat(node) {
			return nil, fmt.Errorf("int8 ConvRot mul_mat %q has a shape its product does not run", node.Name)
		}
		if fp8TensorCoreMulMat(node) || int8ConvRotMulMat(node) {
			// FP8 tensor-core prefill, and every int8 ConvRot product,
			// stages the byte activation, its column scales and the
			// cuBLASLt workspace; the resident weight is multiplied as
			// stored.
			inner, rightRows := node.Inputs[0].Shape.Dims[0], node.Inputs[1].Shape.Dims[1]
			if inner > math.MaxUint32 || rightRows > math.MaxUint32 {
				return nil, errors.New("fp8 tensor-core mul_mat staging size overflows")
			}
			compiled.needBlas = true
			compiled.matmulStagingBytes = max(
				compiled.matmulStagingBytes, byteActivationStagingBytes(inner, rightRows),
			)
			continue
		}
		if node.Op == tensor.OpMulMat &&
			(node.Inputs[0].Type == dtype.F16 || node.Inputs[0].Type == dtype.BF16 ||
				node.Inputs[0].Type == dtype.F8E4M3) {
			// Multi-token exact paths stage F32 weights. Explicit BF16 tensor-core
			// paths stage BF16 activations. Decode reads native weights directly,
			// and so does a span it serves: a short prompt stages nothing.
			inner := node.Inputs[0].Shape.Dims[0]
			leftRows := node.Inputs[0].Shape.Dims[1]
			rightRows := node.Inputs[1].Shape.Dims[1]
			if rightRows != 1 && !nativeDecodeServes(node) {
				compiled.needBlas = true
				stagingRows, stagingWidth := leftRows, f32ScalarBytes()
				if tensorCoreMulMat(node) {
					// Tensor-core mul_mat stages the activation in the
					// weight's 2-byte dtype, never the weight.
					stagingRows, stagingWidth = rightRows, bf16ScalarBytes()
				}
				if inner > math.MaxUint64/stagingRows {
					return nil, errors.New("half-precision mul_mat staging size overflows")
				}
				stagingElements := inner * stagingRows
				if stagingElements > math.MaxUint64/stagingWidth {
					return nil, errors.New("half-precision mul_mat staging size overflows")
				}
				stagingBytes := stagingElements * stagingWidth
				if stagingWidth == f32ScalarBytes() {
					stagingBytes = nativeWeightStagingBytes(inner, stagingRows)
				}
				compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, stagingBytes)
			}
		}
		if node.Op == tensor.OpMulMat && node.Type == dtype.F16 {
			floating := node.Inputs[0].Type == dtype.F32 && node.Inputs[1].Type == dtype.F32
			quantized := node.Inputs[0].Type == dtype.Q8_0 && quantStagedMulMat(node)
			if _, output := outputSet[node]; output || !floating && !quantized {
				return nil, errors.New("a packed half product must be an intermediate F32 or staged Q8_0 projection")
			}
			if floating {
				left, right := node.Inputs[0].Shape, node.Inputs[1].Shape
				if left.Dims[0] > math.MaxInt32 || left.Dims[1] > math.MaxInt32 || right.Dims[1] > math.MaxInt32 {
					return nil, errors.New("half product exceeds cuBLAS geometry")
				}
				elements := left.Dims[0] * (left.Dims[1] + right.Dims[1])
				if elements > math.MaxUint32 {
					return nil, errors.New("half product staging exceeds addressable elements")
				}
				compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, elements*bf16ScalarBytes())
			}
			for _, part := range consumers[node] {
				if part.Op != tensor.OpGroupSlice || part.Type != dtype.F32 {
					return nil, errors.New("a packed half product must be read through F32 group slices")
				}
			}
		}
		if quantStagedMulMat(node) {
			// Quantized weights past the column floor prefill through f16
			// staging and the tensor-core GEMM; the reservation covers one
			// weight chunk and the packed activation.
			inner := node.Inputs[0].Shape.Dims[0]
			leftRows := node.Inputs[0].Shape.Dims[1]
			rightRows := node.Inputs[1].Shape.Dims[1]
			if inner > math.MaxUint64/max(leftRows, rightRows)/f32ScalarBytes() {
				return nil, errors.New("quantized mul_mat staging size overflows")
			}
			compiled.needBlas = true
			compiled.matmulStagingBytes = max(
				compiled.matmulStagingBytes, quantStagedStagingBytes(inner, leftRows, rightRows),
			)
		}
		if node.Op == tensor.OpConv2D {
			attributes, ok := node.Attrs.(tensor.Conv2DAttributes)
			if ok && attributes.WinogradF32 {
				shape := spatialConvolutionShape(node)
				if !slices.Contains(compiled.convolutions, shape) {
					compiled.convolutions = append(compiled.convolutions, shape)
				}
			}
			if ok && !attributes.Depthwise && node.Inputs[0].Type == dtype.F32 &&
				node.Inputs[1].Type == dtype.F32 {
				compiled.needBlas = true
				if !attributes.WinogradF32 {
					compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, conv2DStagingBytes)
				}
			}
		}
		if node.Op == tensor.OpMoE {
			// Routed experts keep one launch group's scratch in the score
			// staging, which the BLAS state owns.
			group, tokenBytes, scratchErr := moeScratchGroup(node)
			if scratchErr != nil {
				return nil, scratchErr
			}
			if tokens := node.Shape.Dims[1]; tokens <= q8InputSpanColumns {
				compiled.doorbellSlots = max(compiled.doorbellSlots, tokens*uint64(node.Attrs.(tensor.MoEAttributes).TopK))
				compiled.doorbellWidth = max(compiled.doorbellWidth, node.Shape.Dims[0])
			}
			compiled.needBlas = true
			compiled.attentionScoreBytes = max(compiled.attentionScoreBytes, uint64(group)*tokenBytes)
			// A decode group of q8 products stages its q8 activations with the q8 inputs.
			if q8Bytes := moeQ8StagingBytes(node, group); q8Bytes > 0 {
				compiled.q8InputBytes = max(compiled.q8InputBytes, q8Bytes)
			}
			if geometry, ok := nativeMoEMatrix(node); ok {
				compiled.readsRoutes = true
				compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, geometry.stagingBytes(group, node.Attrs.(tensor.MoEAttributes).TopK))
				if tokens := node.Shape.Dims[1]; tokens >= uint64(moePrefetchTokens) && uint64(group) == tokens {
					compiled.prefetches = append(compiled.prefetches, node)
					compiled.prefetchBytes = moePrefetchBytes
				}
			}
		}
		// A native span stages the whole right operand across launches.
		if _, fast := q8InputKernel(node); fast && node.Inputs[1].Shape.Rank == tensor.PairedExtent {
			elements, elementErr := node.Inputs[1].Shape.Elements()
			if elementErr != nil || elements%q8InputTraits().BlockSize != 0 ||
				elements/q8InputTraits().BlockSize > math.MaxUint64/q8InputTraits().TypeSize {
				return nil, errors.Join(elementErr, fmt.Errorf("%s mul_mat input storage overflows", node.Inputs[0].Type))
			}
			compiled.q8InputBytes = max(
				compiled.q8InputBytes,
				elements/q8InputTraits().BlockSize*q8InputTraits().TypeSize,
			)
			if _, routed := nativeActivationProduct(node); routed {
				compiled.q81Bytes = max(compiled.q81Bytes, elements/q8InputTraits().BlockSize*q8InputTraits().TypeSize)
			}
		}
	}
	if compiled.q81Bytes > 0 {
		compiled.q81Offset = compiled.q8InputBytes
		compiled.q8InputBytes += compiled.q81Bytes
	}
	dependencies := compileGraphRewrites(compiled, order, uses, consumers, outputSet)
	for _, node := range order {
		if descriptor := compiled.fusions[node]; descriptor != nil && descriptor.kind == compiledFusionBF16Linear {
			bytes, err := bf16LinearStagingBytes(descriptor.operands)
			if err != nil {
				return nil, err
			}
			compiled.needBlas = true
			compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, bytes)
		}
		if descriptor := compiled.fusions[node]; descriptor != nil && descriptor.kind == compiledFusionBF16GeluLinear {
			bytes, err := bf16GeluLinearStagingBytes(descriptor.bf16GeluLinear().projection.Inputs)
			if err != nil {
				return nil, err
			}
			compiled.needBlas = true
			compiled.matmulStagingBytes = max(compiled.matmulStagingBytes, bytes)
		}
	}
	// Retained outputs already own storage, whether pooled or caller-bound.
	// stagedOnly nodes write directly into tensor-core staging and hold no arena slot.
	plannerExcluded := make(map[*tensor.Tensor]struct{}, len(compiled.skipped)+len(compiled.stagedOnly)+len(outputs))
	for node := range compiled.skipped {
		plannerExcluded[node] = struct{}{}
	}
	for node := range compiled.stagedOnly {
		plannerExcluded[node] = struct{}{}
	}
	for _, output := range outputs {
		plannerExcluded[output] = struct{}{}
	}
	// A retained view the run copies out holds its source only to the copy.
	copiedViews := make(map[*tensor.Tensor]struct{})
	for index, output := range outputs {
		_, aliases, viewErr := tensor.ResolveStorageView(output)
		if viewErr != nil {
			return nil, viewErr
		}
		if aliases && !compiled.outputAliases[index] {
			copiedViews[output] = struct{}{}
		}
	}
	memory, err := planner.BuildReleasing(outputs, deviceAllocationAlignment, dependencies, plannerExcluded, copiedViews)
	if err != nil {
		return nil, err
	}
	compiled.retainedMemory = memory
	if !externalOutputs {
		nonRetainedExcluded := make(map[*tensor.Tensor]struct{}, len(compiled.skipped)+len(compiled.stagedOnly))
		for node := range compiled.skipped {
			nonRetainedExcluded[node] = struct{}{}
		}
		for node := range compiled.stagedOnly {
			nonRetainedExcluded[node] = struct{}{}
		}
		memory, err = planner.BuildReleasing(outputs, deviceAllocationAlignment, dependencies, nonRetainedExcluded, nil)
		if err != nil {
			return nil, err
		}
		compiled.retainedMemory = boundRetainedPlan(compiled.retainedMemory, memory)
	}
	compiled.retainedAliasMemory = compiled.retainedMemory
	if !externalOutputs && slices.Contains(compiled.outputAliases, true) {
		retainedSlices := false
		for index, aliases := range compiled.outputAliases {
			if aliases {
				view := compiled.outputViews[index]
				bytes, err := view.source.Shape.Bytes(view.source.Type)
				if err != nil {
					return nil, err
				}
				// Whole views commonly bind caller-owned cache targets.
				if view.byteOffset != 0 || compiled.targetContracts[index].Bytes < bytes {
					plannerExcluded[view.source] = struct{}{}
					retainedSlices = true
				}
			}
		}
		if retainedSlices {
			aliasMemory, err := planner.BuildReleasing(outputs, deviceAllocationAlignment, dependencies, plannerExcluded, copiedViews)
			if err != nil {
				return nil, err
			}
			compiled.retainedAliasMemory = boundRetainedPlan(aliasMemory, compiled.retainedMemory)
		}
	}
	compiled.memory = memory
	compiled.nodes = make([]compiledNode, len(order))
	for index, node := range order {
		view, aliases, viewErr := tensor.ResolveStorageView(node)
		if viewErr != nil {
			return nil, viewErr
		}
		_, skipped := compiled.skipped[node]
		_, stagedOnly := compiled.stagedOnly[node]
		offset := -int(compiled.inputCount) - 1
		if node.Op != tensor.OpInput {
			offset = len(compiled.operandSlots)
			compiled.operandSlots = append(compiled.operandSlots, index)
			for _, input := range node.Inputs {
				compiled.operandSlots = append(compiled.operandSlots, compiled.orderIndexes[input])
			}
		} else {
			compiled.inputCount++
			compiled.inputs = append(compiled.inputs, node)
		}
		fusion, fusionErr := compileFusion(compiled, node)
		if fusionErr != nil {
			return nil, fusionErr
		}
		frame := compiledNode{
			operandOffset: offset, fusion: fusion,
			view: view, aliases: aliases, skipped: skipped, stagedOnly: stagedOnly,
		}
		if outputIndex, output := compiled.outputIndexes[node]; output {
			frame.output = int32(outputIndex) + 1
		}
		if node.Op != tensor.OpInput {
			descriptor, ok := tensor.DescribeOperation(node.Op)
			if !ok || descriptor.CUDA == tensor.CUDAProgramNone {
				return nil, fmt.Errorf("CUDA operation %s has no compiled launch program", node.Op)
			}
			if int(descriptor.CUDA) >= len(nodeLaunchers) || nodeLaunchers[descriptor.CUDA] == nil {
				return nil, fmt.Errorf("CUDA operation %s has no compiled launcher", node.Op)
			}
			frame.launcher = nodeLaunchers[descriptor.CUDA]
		}
		_, elided := compiled.elided[node]
		if node.Op != tensor.OpInput && !skipped && !elided {
			// A view that is no graph output aliases its input and never launches.
			if _, output := compiled.outputIndexes[node]; output || !aliases {
				if err := checkLaunchWords(node); err != nil {
					return nil, err
				}
			}
			if err := compiled.bindAttention(node, &frame); err != nil {
				return nil, err
			}
			compiled.launches = append(compiled.launches, index)
		}
		compiled.nodes[index] = frame
	}
	if len(compiled.convolutions) > 0 {
		if err := compiled.packSpatial(); err != nil {
			return nil, err
		}
	}
	compiled.memoryAt, compiled.retainedAt, compiled.aliasAt = arenaOffsets(order, compiled.memory), arenaOffsets(order, compiled.retainedMemory), arenaOffsets(order, compiled.retainedAliasMemory)
	dumpOpCounts(compiled)
	compiled.fusions = nil
	compiled.skipped = nil
	compiled.stagedOnly = nil
	compiled.elided = nil
	compiled.q8Emit = nil
	return compiled, nil
}

func nativeWeightStagingBytes(inner, rows uint64) uint64 {
	rowBytes := inner * 4
	return min(inner*rows*4, max(rowBytes, nativeWeightStagingLimitBytes))
}

func New(deviceOrdinal int) (*Executor, error) {
	worker, err := device.New(deviceOrdinal)
	if err != nil {
		return nil, err
	}
	// The first product that needs cuBLAS opens it; its DLLs load beside the work that follows (cublas.Preload).
	cublas.Preload()
	executor := &Executor{worker: worker, ownsWorker: true}
	executor.preloadModules()
	return executor, nil
}

// NewWithWorker: binds executor to caller-owned CUDA worker/context
func NewWithWorker(worker *device.Worker) (*Executor, error) {
	if worker == nil {
		return nil, errors.New("CUDA executor requires a worker")
	}
	cublas.Preload()
	executor := &Executor{worker: worker}
	executor.preloadModules()
	return executor, nil
}

// preloadModules loads the kernel modules and looks up their functions on the worker in the background, where the
// executor is made, so the load's weight upload covers them: a first request loaded all three, about 25 ms on this
// card before the lookups, and Bonsai-27B-Q1_0's first output rose by Strata's native module's share when that module
// joined the two (8cc359407). A failure leaves the modules for the first request to load and report.
func (e *Executor) preloadModules() { e.preload(false) }

// PreloadBLAS sets cuBLAS up on the worker in the background as the modules are, for a load whose model's own decode
// products take it: Qwen2.5-0.5B's first request had set it up, the runtime's start and cuBLAS's handles. An executor
// whose model takes none opens no cuBLAS (TestCellAttentionMatchesReference), whose open took 70 ms of a cell model's
// first prompt.
func (e *Executor) PreloadBLAS() { e.preload(true) }

// preload sets the executor's resources up on the worker in the background, cuBLAS among them where blas is set;
// preloaded closes once it has ended.
func (e *Executor) preload(blas bool) {
	done := make(chan struct{})
	e.preloaded = done
	go func() {
		defer close(done)
		e.mu.RLock()
		defer e.mu.RUnlock()
		if e.closed || e.worker == nil {
			return
		}
		_ = e.worker.Do(context.Background(), func(state *device.State) error {
			_, err := e.ensureResources(state, blas, 0, 0, 0)
			return err
		})
	}()
}

func (e *Executor) Close() error {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil
	}
	e.closed = true
	if e.worker == nil {
		return nil
	}
	var errs []error
	if err := e.worker.Cleanup(e.closeResources); err != nil {
		errs = append(errs, err)
	}
	if e.ownsWorker {
		if err := e.worker.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	e.worker = nil
	return errors.Join(errs...)
}

// DropGraphExecs destroys every instantiated graph exec. Callers that free
// device memory a captured graph may reference (a resident session releasing
// a program's weights) invoke it on the executor's worker turn, with that
// turn's state, before the free; the next execution captures afresh. The
// turn orders it against Close's release of the resources, so it takes no
// executor lock: Close holds that lock while it waits for the worker, and a
// drop waiting for the lock on the worker's turn would hold Close forever
// (executor-close/release-race).
func (e *Executor) DropGraphExecs(state *device.State) error {
	if e == nil || state == nil {
		return errors.New("CUDA executor drop requires the worker state")
	}
	if e.resources.released {
		return nil
	}
	return e.resources.graphExecs.drop(state)
}

// ReleaseWeightStaging ends a weight-streaming phase. Captured graphs must be
// discarded before releasing the staging storage their launches can reference.
// Resident values and reusable execution buffers remain owned by the executor.
func (e *Executor) ReleaseWeightStaging() error {
	if e == nil {
		return nil
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return nil
	}
	return e.worker.Cleanup(func(state *device.State) error {
		if err := e.resources.graphExecs.drop(state); err != nil {
			return err
		}
		return e.resources.releaseWeightStaging(state)
	})
}

// ReleaseStageMemory frees what the runs of a finished stage leave for their next: the arena, the one-shot arena, the matmul
// staging, the attention scores and the buffer pool's free buffers. A session that moves one request through stages of many
// gigabytes each calls it between them, so a stage's memory is not held beside the next stage's weights: MOSS's text encoder
// was placed beside the 4.5 GiB its first request's denoiser had left, raising every later request's peak from 13.0 to 17.5
// GiB. Bound inputs, compiled programs and retained outputs stay, and the next run allocates its own again. It frees them
// whatever the context says (device.Worker.Cleanup).
func (e *Executor) ReleaseStageMemory() error {
	if e == nil {
		return nil
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return nil
	}
	return e.worker.Cleanup(func(state *device.State) error {
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		resources := &e.resources
		if err := resources.graphExecs.drop(state); err != nil {
			return err
		}
		if err := errors.Join(resources.releaseArena(state), resources.releasePromptArena(state),
			resources.releaseWeightStaging(state), resources.releaseScores(state)); err != nil {
			return err
		}
		return resources.buffers.trim(state, math.MaxUint64)
	})
}

// releaseScores frees the attention scores' staging, which a run allocates again by its need.
func (r *executorResources) releaseScores(state *device.State) error {
	if r.blas == nil || r.blas.scores == 0 {
		return nil
	}
	if err := r.reclaim(state, r.blas.scores, r.blas.scoreBytes, r.blas.scoreBytes, &r.scoresLent); err != nil {
		return err
	}
	if err := state.Driver.MemFree(r.blas.scores); err != nil {
		return err
	}
	r.blas.scores, r.blas.scoreBytes = 0, 0
	return nil
}

func (r *executorResources) releaseWeightStaging(state *device.State) error {
	if r.blas == nil || r.blas.staging == 0 {
		return nil
	}
	if err := r.reclaim(state, r.blas.staging, r.blas.stagingBytes, r.blas.stagingBytes, &r.stagingLent); err != nil {
		return err
	}
	if err := state.Driver.MemFree(r.blas.staging); err != nil {
		return err
	}
	r.blas.staging = 0
	r.blas.stagingBytes = 0
	r.blas.stagedNode = nil
	return nil
}

// Metrics returns executor-local graph replay and arena evidence. Reading the
// snapshot is serialized on the CUDA worker with resource mutations.
func (e *Executor) Metrics(ctx context.Context) (ExecutionMetrics, error) {
	if e == nil {
		return ExecutionMetrics{}, errors.New("CUDA executor is closed")
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return ExecutionMetrics{}, errors.New("CUDA executor is closed")
	}
	var metrics ExecutionMetrics
	err := e.worker.Do(ctx, func(_ *device.State) error {
		cache := &e.resources.graphExecs
		arena := e.resources.arenaUse
		pool := &e.resources.buffers
		var poolTotal uint64
		for _, lease := range pool.allocations {
			poolTotal += lease.size
		}
		metrics = ExecutionMetrics{
			GraphCacheHits:         cache.hits,
			GraphCacheMisses:       cache.misses,
			GraphCaptures:          cache.captures,
			GraphUpdates:           cache.updates,
			GraphInstantiations:    cache.instantiations,
			GraphEvictions:         cache.evictions,
			GraphUpdateFallbacks:   cache.updateFallbacks,
			GraphDrops:             cache.drops,
			GraphCacheEntries:      uint64(len(cache.entries)),
			GraphCacheCapacity:     uint64(max(cache.capacity, graphExecCacheCapacity)),
			ArenaRequiredBytes:     arena.requiredBytes,
			ArenaPeakRequiredBytes: arena.peakRequiredBytes,
			ArenaCommittedBytes:    e.resources.arenaSize,
			ArenaGrowths:           arena.growths,
			PromptArenaBytes:       e.resources.promptArenaSize,
			Q8StagingBytes:         e.resources.q8Input.stagingBytes,
			PoolTotalBytes:         poolTotal,
			PoolRetainedBytes:      pool.freeBytes,
			PoolRetainedLimit:      pool.freeLimit,
		}
		if blas := e.resources.blas; blas != nil {
			metrics.BLASStagingBytes = blas.stagingBytes
			metrics.BLASScoreBytes = blas.scoreBytes
			metrics.PrefetchedExperts = blas.moePrefetch.experts
		}
		if metrics.ArenaCommittedBytes >= metrics.ArenaRequiredBytes {
			metrics.ArenaUnusedBytes = metrics.ArenaCommittedBytes - metrics.ArenaRequiredBytes
		}
		return nil
	})
	return metrics, err
}

// ExecuteCompiled: reuses validated topology and memory planning.
func (e *Executor) ExecuteCompiled(
	ctx context.Context,
	compiled *CompiledGraph,
	feeds map[*tensor.Tensor]reference.Value,
	inputs *DeviceInputs,
) (map[*tensor.Tensor]reference.Value, error) {
	return hostResult(e.runCompiled(ctx, compiled, feeds, inputs, nil, nil, false, false))
}

// ExecuteRetainedCompiled: indexed retained execution.
func (e *Executor) ExecuteRetainedCompiled(
	ctx context.Context,
	compiled *CompiledGraph,
	hostFeeds map[*tensor.Tensor]reference.Value,
	deviceInputs *DeviceInputs,
	targets *RetainedTargets,
	attributes *RuntimeAttributes,
) (*RetainedOutputs, error) {
	execution, err := e.runCompiled(ctx, compiled, hostFeeds, deviceInputs, targets, attributes, true, true)
	if err != nil {
		return nil, err
	}
	return &RetainedOutputs{
		executor: e, compiled: compiled, values: execution.values, leases: execution.leases, read: execution.read,
	}, nil
}

// ExecuteRetainedCompiledOnce: retained outputs without replay-cache ownership.
func (e *Executor) ExecuteRetainedCompiledOnce(
	ctx context.Context,
	compiled *CompiledGraph,
	hostFeeds map[*tensor.Tensor]reference.Value,
	deviceInputs *DeviceInputs,
	targets *RetainedTargets,
	attributes *RuntimeAttributes,
) (*RetainedOutputs, error) {
	execution, err := e.runCompiled(ctx, compiled, hostFeeds, deviceInputs, targets, attributes, true, false)
	if err != nil {
		return nil, err
	}
	return &RetainedOutputs{
		executor: e, compiled: compiled, values: execution.values, leases: execution.leases, read: execution.read,
	}, nil
}

// PrepareCompiled loads modules and sizes persistent execution storage. The weight staging a run takes is not
// persistent: the run reserves it and a one-shot run gives it back at its end, so it is not reserved here, where it
// stood under every weight a load uploads after (SenseNova-U1's 6 MiB under its 16.6 GB, at its peak).
func (e *Executor) PrepareCompiled(ctx context.Context, compiled *CompiledGraph) error {
	if e == nil || compiled == nil {
		return errors.New("CUDA executor or compiled graph absent")
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return errors.New("CUDA executor is closed")
	}
	return e.worker.Do(ctx, func(state *device.State) error {
		resources, err := e.ensureResources(
			state, compiled.needBlas, compiled.q8InputBytes,
			compiled.attentionScoreBytes, compiled.matmulStagingBytes, compiled.convolutions...,
		)
		if err != nil {
			return err
		}
		// A prepared graph's need is planned, not a prompt a token longer than the last, so it grows the arena to it
		// exactly: rounded, SenseNova-U1's 55 MiB took 64.
		_, err = resources.growArena(state, compiled.memory.ArenaSize, false)
		return err
	})
}

// Exclusions can worsen best-fit packing. Keep the smaller valid layout.
func boundRetainedPlan(candidate, bound planner.Plan) planner.Plan {
	if candidate.ArenaSize <= bound.ArenaSize {
		return candidate
	}
	candidate.ArenaSize = 0
	for node := range candidate.Allocations {
		allocation := bound.Allocations[node]
		candidate.Allocations[node] = allocation
		candidate.ArenaSize = max(candidate.ArenaSize, allocation.Offset+allocation.Size)
	}
	return candidate
}

func (c *CompiledGraph) executionMemory(retain bool, targets *RetainedTargets) planner.Plan {
	plan, _ := c.executionPlan(retain, targets)
	return plan
}

// executionPlan returns the plan a run's arena follows and that plan's offset of every node in order.
func (c *CompiledGraph) executionPlan(retain bool, targets *RetainedTargets) (planner.Plan, []uint64) {
	if !retain {
		return c.memory, c.memoryAt
	}
	if targets != nil && len(targets.values) != len(c.outputs) {
		return c.retainedMemory, c.retainedAt
	}
	if c.retainedAliased(func(index int) bool { return targets != nil && targets.values[index].Pointer != 0 }) {
		return c.retainedAliasMemory, c.aliasAt
	}
	return c.retainedMemory, c.retainedAt
}

func (c *CompiledGraph) retainedExecutionMemory(targeted func(int) bool) planner.Plan {
	if c.retainedAliased(targeted) {
		return c.retainedAliasMemory
	}
	return c.retainedMemory
}

// retainedAliased reports whether a retained run's targeted outputs let it follow the aliasing plan: every targeted
// alias whose root the plain retained plan holds is held by the aliasing plan too.
func (c *CompiledGraph) retainedAliased(targeted func(int) bool) bool {
	for index, aliases := range c.outputAliases {
		if aliases && targeted(index) {
			root := c.outputViews[index].source
			_, reserved := c.retainedAliasMemory.Allocations[root]
			_, required := c.retainedMemory.Allocations[root]
			if required && !reserved {
				return false
			}
		}
	}
	return true
}

// absentOffset marks a node a plan places no arena allocation for.
const absentOffset = ^uint64(0)

// arenaOffsets returns plan's arena offset of every node in order, absentOffset where it places none.
func arenaOffsets(order []*tensor.Tensor, plan planner.Plan) []uint64 {
	offsets := make([]uint64, len(order))
	for index, node := range order {
		offsets[index] = absentOffset
		if allocation, ok := plan.Allocations[node]; ok {
			offsets[index] = allocation.Offset
		}
	}
	return offsets
}

func (e *Executor) runCompiled(
	ctx context.Context,
	compiled *CompiledGraph,
	hostFeeds map[*tensor.Tensor]reference.Value,
	deviceInputs *DeviceInputs,
	targets *RetainedTargets,
	attributes *RuntimeAttributes,
	retain, cacheGraph bool,
) (*executionResult, error) {
	if e == nil {
		return nil, errors.New("CUDA executor is closed")
	}
	if compiled == nil {
		return nil, errors.New("CUDA compiled graph is nil")
	}
	if deviceInputs != nil && (deviceInputs.compiled != compiled || len(deviceInputs.Pointers) != int(compiled.inputCount)) {
		return nil, errors.New("CUDA device inputs belong to another compiled graph")
	}
	e.precision.add(compiled)
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return nil, errors.New("CUDA executor is closed")
	}
	usesExperts, routedTokens, err := validateExpertUses(compiled, e.resources.experts)
	if err != nil {
		return nil, err
	}
	// A replay reads each routed expert through its bank's table, whose address holds while the experts move between runs.
	// A profiled section needs individual launches. Other callers retain graph replay.
	record := processmeasure.Recorder(ctx)
	cacheGraph = cacheGraph && !compiled.readsRoutes && (attributes == nil || !attributes.launchArguments) && record == nil
	var result *executionResult
	err = e.worker.Do(ctx, func(state *device.State) (runErr error) {
		if record != nil {
			state.Profile = device.NewLaunchProfile(record, func(work processmeasure.LaunchWork, ms []float64) error {
				return readLaunchFloor(state, &e.resources.buffers, e.resources.blas, work, ms)
			})
			defer func() {
				runErr = errors.Join(runErr, state.Profile.Resolve(state))
				state.Profile = nil
			}()
		}
		resources, resourceErr := e.ensureResources(
			state, compiled.needBlas, compiled.q8InputBytes,
			compiled.attentionScoreBytes, compiled.matmulStagingBytes, compiled.convolutions...,
		)
		if resourceErr != nil {
			return resourceErr
		}
		arenaSize := compiled.executionMemory(retain, targets).ArenaSize
		// A captured run's arena is the one its kept frames name; a one-shot run, a prompt's read, takes its own where
		// experts can take it back after the read, and shares the captured runs' otherwise, so a model without experts
		// holds one arena, the larger, not both (every dense model's peak rose by a prompt arena, 2026-10-24).
		ensure := resources.ensureArena
		prefetched := arenaSize
		if !cacheGraph && resources.experts != nil {
			ensure = resources.ensurePromptArena
			prefetched = compiled.prefetchArena(arenaSize, resources)
		}
		arena, arenaErr := ensure(state, prefetched)
		if arenaErr != nil {
			return arenaErr
		}
		if resources.blas != nil {
			resources.blas.moePrefetch.base = 0
			if prefetched > arenaSize {
				resources.blas.moePrefetch.base = arena + driver.DevicePtr(moeAlign(arenaSize))
			}
		}
		if cacheGraph {
			resources.arenaUse.capturedBytes = max(resources.arenaUse.capturedBytes, arenaSize)
		}
		// Between runs, so no expert moves while a kernel reads its table: before an expert run's launch, or while a run
		// that reads none runs, which hides the advance's bookkeeping behind its graph (a draft's 0.74 ms on Flash-Next
		// against the advance's 0.16).
		var whileRunning func() error
		if usesExperts {
			if !resources.routesApplied {
				if err := resources.experts.AdvanceExperts(ctx, state, resources.promptRouted); err != nil {
					return err
				}
			}
			resources.routesApplied = false
			// A run of more tokens than a verify span is a prompt, whose routes the next advance applies without moves.
			resources.promptRouted = routedTokens > q8InputSpanColumns
			// A captured run's decode groups ring for the CPU's experts; its doorbell is sized before the capture.
			if retain && cacheGraph && compiled.doorbellSlots > 0 && resources.blas != nil {
				if err := resources.blas.doorbell.ensure(state, resources.buffers.reserve, compiled.doorbellSlots, compiled.doorbellWidth); err != nil {
					return err
				}
			}
		} else if resources.experts != nil && !resources.routesApplied {
			whileRunning = func() error {
				err := resources.experts.AdvanceExperts(ctx, state, resources.promptRouted)
				resources.routesApplied = err == nil
				return err
			}
		}
		var executeErr error
		var graphExecs *graphExecCache
		if cacheGraph {
			graphExecs = &resources.graphExecs
		}
		result, executeErr = execute(
			ctx, resources.experts, state,
			compiled,
			hostFeeds,
			deviceInputs,
			targets,
			attributes,
			resources.functions,
			resources.blas,
			&resources.q8Input,
			arena,
			&resources.scratch,
			&resources.buffers,
			graphExecs,
			whileRunning,
			retain,
		)
		// A cache keeping its frames (a speculating runner's) keeps the
		// reservation through one-shot runs too: a release moves the
		// staging every kept frame names, and a regrowth for a longer
		// verify span drops every exec. A runner with experts keeps it
		// as well, lent to them between reads (ReleasePromptMemory) as
		// Strata's prompt borrows its cache's slots: freed, each read
		// allocated it again and the reservation moved a layer's card
		// experts to host memory for it (Flash-Next's round: 292 MiB to
		// 1.1 GB a read, the card 15.2-16.3K experts through the bench).
		if executeErr == nil && !cacheGraph && compiled.matmulStagingBytes > 0 && resources.experts == nil &&
			resources.blas != nil && resources.blas.staging != 0 && !resources.graphExecs.keepsFrames() {
			// A one-shot staged run (no replay-cache ownership -- prefill,
			// not steady-state decode) releases the multi-token weight
			// staging reservation at completion instead of riding the
			// whole session: nothing decode-resident coexists with prefill
			// scratch, and the next staged run re-reserves. Replay-cached
			// graphs keep their reservation because their captured frames
			// key on the staging pointer. The free follows the grow path's
			// established free-after-submission contract on this stream.
			if freeErr := resources.releaseWeightStaging(state); freeErr != nil {
				return freeErr
			}
		}
		dumpResourceMemory(resources)
		return executeErr
	})
	return result, err
}

// nodeAttributes are the attributes a node launches with: those its run resolved for it, or its own.
func nodeAttributes(node *tensor.Tensor, index int, resolved []tensor.Attributes) tensor.Attributes {
	if resolved != nil && resolved[index] != nil {
		return resolved[index]
	}
	return node.Attrs
}

// profiledAttention is the shape of an attention node, its launches filed under it in a profiled run
// (device.LaunchProfile), read from its queries' and keys' shapes and its attributes; nil for any other node.
func profiledAttention(node *tensor.Tensor, attributes tensor.Attributes) *processmeasure.AttentionShape {
	attention, isAttention := attributes.(tensor.AttentionAttributes)
	if node.Op != tensor.OpAttention || !isAttention || len(node.Inputs) < attentionFlashValueInput+1 {
		return nil
	}
	geometry := headsGeometry(node.Inputs[0].Shape, node.Inputs[1].Shape)
	keys := geometry.keyValueTokens
	if attention.KeyValueTokens != 0 {
		keys = attention.KeyValueTokens
	}
	return &processmeasure.AttentionShape{
		QueryTokens: geometry.queryTokens, KeyTokens: keys, QueryHeads: geometry.queryHeads, KeyValueHeads: geometry.keyValueHeads,
		Width: uint32(node.Inputs[0].Shape.Dims[0]), Sequences: geometry.sequences,
		KeyBias: attention.HasKeyBias, Causal: attention.Causal, BlockMask: attention.HasBlockMask,
	}
}

func launchCompiledFusion(
	state *device.State,
	functions functionSet,
	blas *blasState,
	q8Input *q8InputState,
	node *tensor.Tensor,
	fusion *compiledFusion,
	pointers launchPointerFrame,
	attributePointers []driver.DevicePtr,
) (string, error) {
	if fusion == nil {
		return "", nil
	}
	switch fusion.kind {
	case compiledFusionWeightedRMS:
		return "weighted_rms_norm", launchWeightedRMSNorm(state, functions, q8Input, node, fusion.weightedRMS(), fusion.emitQ8, pointers)
	case compiledFusionActivatedGate:
		return "activated_gate", launchActivatedGate(state, functions, q8Input, node, fusion.activatedGate(), fusion.emitQ8, pointers)
	case compiledFusionPackedHeads:
		count, err := elementCount32(node.Shape)
		if err != nil {
			return "packed_heads", err
		}
		part := node
		var weight, adapter, bias driver.DevicePtr
		var epsilon float32
		if norm := fusion.weightedRMS().normalization; norm != nil {
			part = norm.Inputs[0]
			epsilon = norm.Attrs.(tensor.RMSNormAttributes).Epsilon
		}
		layout := part.Attrs.(tensor.GroupSliceAttributes)
		offset, narrow := packedOffset(part, layout)
		if layout.Width == 64 {
			bias = pointers.input(1) + offset
		} else if fusion.weightedRMS().weight != nil {
			weight = pointers.input(1)
			if fusion.operandCount == 4 {
				adapter = pointers.input(2)
			}
		} else {
			adapter = pointers.input(1)
		}
		input := pointers.input(0) + offset
		if adapter != 0 {
			adapter += offset
		}
		result := pointers.output()
		stride, step := uint32(part.Inputs[0].Shape.Dims[0]), uint32(layout.Stride)
		heads, rows := uint32(layout.Groups), count/uint32(layout.Width)
		return "packed_heads", launch1DABI(state, functions[kernelPackedHeadsF32], rows*uint32(kernel.WarpThreads()),
			&input, &weight, &adapter, &bias, &result, &stride, &step, &heads, &epsilon, &rows, &narrow)
	case compiledFusionPackedFeed:
		count, err := elementCount32(node.Shape)
		if err != nil {
			return "packed_feed", err
		}
		packed, result := pointers.input(0), pointers.output()
		part, spans, gelu := fusion.packedFeed()
		narrow := kernelBool(part.Inputs[0].Inputs[0].Type == dtype.F16)
		if fusion.packedOutput {
			size := uint64(count) * bf16ScalarBytes()
			if blas == nil || blas.staging == 0 || size > blas.stagingBytes {
				return "packed_feed", errors.New("packed feed staging is unavailable")
			}
			result = blas.staging + driver.DevicePtr(blas.stagingBytes-size)
			blas.stagedNode, blas.stagedType, blas.stagedPtr = node, dtype.F16, result
			narrow = 2 // Both the projection input and the feed output are half.
		}
		stride := uint32(part.Inputs[0].Inputs[0].Shape.Dims[0])
		width := uint32(part.Shape.Dims[0])
		prefix := uint32(node.Shape.Dims[0]) - width
		var attention, adapter, bias driver.DevicePtr
		if fusion.nativePackedGate() {
			bias = pointers.input(1)
		} else if prefix != 0 {
			attention = pointers.input(1)
		} else if fusion.operandCount == 3 { // Output, base and adapter.
			adapter = pointers.input(1)
		}
		inputScale, outputScale := float32(1), float32(1)
		if node.Op == tensor.OpScale {
			inputScale, _ = scaleFactorFor(part.Inputs[0].Inputs[0])
			outputScale, _ = scaleFactorFor(node)
		}
		return "packed_feed", launch1DABI(state, functions[kernelPackedFeedF32], count,
			&packed, &attention, &adapter, &bias, &result, &stride, &width, &prefix, &spans,
			&gelu.cubicCoefficient, &gelu.innerScale, &gelu.halfScale, &count, &narrow, &inputScale, &outputScale)
	case compiledFusionGELUTanh:
		return "gelu_tanh", launchGELUTanh(state, functions, node, fusion.geluTanh(), pointers)
	case compiledFusionLayerNormModulate:
		return "layer_norm_modulate", launchLayerNormModulate(state, functions, blas, node, fusion.layerNorm(), pointers)
	case compiledFusionWeightedRMSGate:
		return "weighted_rms_gate", launchWeightedRMSGate(state, functions, q8Input, node, fusion.weightedGate(), fusion.emitQ8, pointers)
	case compiledFusionBF16Append:
		return "bf16_append", launchBF16Append(
			state, functions, node, fusion.bf16Append(), pointers, pointers.attribute,
		)
	case compiledFusionBF16ArgmaxPartials:
		return "bf16_argmax", launchBF16ArgmaxPartials(state, functions, node, pointers)
	case compiledFusionBF16ArgmaxReduction:
		return "bf16_argmax", launchQ8ArgmaxReduction(state, functions, fusion.peer, node, pointers)
	case compiledFusionRopeAppend:
		return "rope_append", launchRopeAppend(
			state, functions, node, fusion.ropeAppend(), pointers,
			attributePointers[fusion.ropeAppend().attributeIndex],
		)
	case compiledFusionAxisRoPE:
		idx := fusion.axisRoPE().attributeIndexes
		positions := [4]driver.DevicePtr{attributePointers[idx[0]], attributePointers[idx[1]], attributePointers[idx[2]]}
		if fusion.axisRoPE().channels[3] != 0 {
			positions[3] = attributePointers[idx[3]]
		}
		return "axis_rope", launchAxisRoPE(state, functions, node, fusion.axisRoPE(), pointers, positions)
	case compiledFusionGatedRMS:
		width, rows := rowWords(node.Shape)
		input, weight, gate := pointers.input(0), pointers.input(1), pointers.input(2)
		var residual driver.DevicePtr
		if fusion.operandCount-1 == 4 {
			residual = pointers.input(3)
		}
		output := pointers.output()
		epsilon := fusion.weightedRMS().normalization.Attrs.(tensor.RMSNormAttributes).Epsilon
		return "gated_rms", launchNormalizationABI(state, functions[kernelGatedRmsF32], rows,
			&input, &weight, &gate, &residual, &output, &width, &epsilon)
	case compiledFusionGatedBiasAdd:
		return "gated_bias_add", launchGatedBiasAdd(state, functions, node, fusion.gatedBiasAdd(), pointers, attributePointers)
	case compiledFusionBF16GeluLinear:
		return "bf16_gelu_linear", launchBF16GeluLinear(state, functions, blas, node, fusion.bf16GeluLinear(), pointers)
	case compiledFusionBF16Gate:
		return "bf16_gate", launchBF16Gate(state, functions, node, fusion.bf16Gate(), pointers)
	case compiledFusionBF16ProjAdd:
		return "bf16_projection_add", launchBF16ProjAdd(state, functions, node, fusion.bf16ProjAdd(), pointers)
	case compiledFusionBF16Attention:
		return "bf16_attention", launchBF16Attention(state, functions, blas, node, fusion.bf16Attention(), pointers)
	case compiledFusionBF16Linear:
		return "bf16_linear", launchBF16Linear(state, functions, blas, fusion, pointers)
	case compiledFusionQ8ArgmaxPartials:
		return "q8_argmax", launchQ8ArgmaxPartials(state, functions, q8Input, node, pointers)
	case compiledFusionQ8ArgmaxReduction:
		return "q8_argmax", launchQ8ArgmaxReduction(state, functions, fusion.peer, node, pointers)
	case compiledFusionStreamSum:
		return "stream_sum", launchStreamSum(state, functions, q8Input, node, fusion.streamSum(), fusion.emitQ8, pointers)
	case compiledFusionStreamCombine:
		return "stream_combine", launchStreamCombine(state, functions, node, fusion.streamCombine(), pointers)
	case compiledFusionScaledActivation:
		return "scaled_activation", launchScaledActivation(state, functions, q8Input, node, fusion.scaledActivation(), fusion.emitQ8, pointers)
	case compiledFusionQ8Pair:
		return "q8_pair", launchQ8Pair(state, functions, q8Input, node, fusion.q8Pair(), pointers)
	case compiledFusionQ8PairPeer:
		// The pair's later product writes this one's output.
		return "q8_pair", nil
	case compiledFusionQ8GatedAdd:
		return "q8_gated_add", launchQ8GatedAdd(state, functions, q8Input, node, pointers)
	case compiledFusionCacheRows:
		out := pointers.output()
		for i, count := range fusion.cacheCounts {
			in := pointers.input(i)
			if err := launch1DABI(state, functions[kernelCopyBf16], count, &in, &out, &count); err != nil {
				return "cache_rows", err
			}
			out += driver.DevicePtr(count) * 2
		}
		return "cache_rows", nil
	case compiledFusionPartialRotary:
		count, err := elementCount32(node.Shape)
		if err != nil {
			return "", err
		}
		width, heads := uint32(node.Shape.Dims[0]), uint32(node.Shape.Dims[1])
		pairs := uint32(node.Inputs[0].Shape.Dims[0] / tensor.PairedExtent)
		rounded := kernelBool(fusion.roundProducts)
		input, cos, sin, out := pointers.input(0), pointers.input(1), pointers.input(2), pointers.output()
		return "partial_rotary", launch1DABI(state, functions[kernelPartialRotaryF32], count, &input, &cos, &sin, &out, &width, &heads, &pairs, &count, &rounded)
	case compiledFusionMOSSRotary:
		return "moss_rotate", launchMOSSRotary(state, functions, node, pointers)
	case compiledFusionMOSSNormRotary:
		return "moss_norm_rotate", launchMOSSNormRotary(state, functions, node, fusion.norm(), pointers)
	case compiledFusionSpatialSiLU:
		return "spatial_silu", launchNativeGroupNorm(state, functions, blas, node.Inputs[0], pointers, fusion)
	case compiledFusionMOSSNorm:
		return "moss_norm", launchMOSSNorm(state, functions, node, fusion.norm(), pointers)
	case compiledFusionInt8GatedAdd:
		return "int8_gated_add", launchInt8GatedAdd(state, functions, blas, fusion, pointers)
	case compiledFusionInt8NormRotary:
		return "int8_norm_rotate", launchInt8NormRotary(state, functions, blas, fusion, pointers)
	case compiledFusionInt8Prologue:
		return "int8_prologue", launchInt8Prologue(state, functions, blas, node, fusion, pointers)
	case compiledFusionGatedAdd:
		return "gated_add", launchGatedAdd(state, functions, node, pointers, kernelBool(fusion.packedInput))
	case compiledFusionMOSSSitu:
		return "moss_situ", launchMOSSSitu(state, functions, node, fusion, pointers)
	case compiledFusionRoundedElementwise:
		return "rounded_elementwise", launchRoundedElementwise(state, functions, blas, q8Input, fusion.rounded, pointers)
	default:
		return "", errors.New("compiled CUDA fusion is invalid")
	}
}

func execute(
	ctx context.Context,
	experts ExpertBanks,
	state *device.State,
	compiled *CompiledGraph,
	feeds map[*tensor.Tensor]reference.Value,
	deviceInputs *DeviceInputs,
	retainedTargets *RetainedTargets,
	runtimeAttributes *RuntimeAttributes,
	functions functionSet,
	blas *blasState,
	q8Input *q8InputState,
	arena driver.DevicePtr,
	scratch *executionScratch,
	buffers *deviceBufferPool,
	execCache *graphExecCache,
	// whileRunning runs between the launch and the run's one synchronization, nil for none.
	whileRunning func() error,
	retainOutputs bool,
) (_ *executionResult, err error) {
	outputs := compiled.outputs
	order := compiled.order
	plan, arenaAt := compiled.executionPlan(retainOutputs, retainedTargets)
	if runtimeAttributes != nil &&
		(runtimeAttributes.compiled != compiled || len(runtimeAttributes.values) != len(order)) {
		return nil, errors.New("CUDA runtime attributes belong to another compiled graph")
	}
	var resolvedAttributes []tensor.Attributes
	if runtimeAttributes != nil {
		if cap(scratch.attributes) < len(order) {
			scratch.attributes = make([]tensor.Attributes, len(order))
		}
		resolvedAttributes = scratch.attributes[:len(order)]
		clear(resolvedAttributes)
		for index, attributes := range runtimeAttributes.values {
			if attributes == nil {
				continue
			}
			resolved, resolveErr := resolveRuntimeAttributes(attributes)
			if resolveErr != nil {
				return nil, resolveErr
			}
			// A session can update positions after Set. Cell slices can change
			// even when the descriptor was passed by value.
			switch attributes.(type) {
			case *tensor.AttentionAttributes, *tensor.SparseAttentionAttributes, *tensor.TopKAttributes, *tensor.CacheAppendAttributes,
				*tensor.QSAAttentionAttributes, tensor.QSAAttentionAttributes, *tensor.CellAttentionAttributes, tensor.CellAttentionAttributes:
				if err := compiled.validateRuntimeAttributes(index, resolved); err != nil {
					return nil, err
				}
				if a, dense := resolved.(tensor.AttentionAttributes); dense && !decodeAttention(order[index], a) {
					execCache = nil
				}
			}
			resolvedAttributes[index] = resolved
		}
	}

	if plan.ArenaSize > 0 && arena == 0 {
		return nil, errors.New("CUDA executor arena is unavailable")
	}
	// Every exit, from here on, waits for the work the run queued before its leases go back to the pool.
	run := executionLeases{retained: make([]deviceBufferLease, 0, 1)}
	defer func() {
		var read driver.Stream
		if blas != nil {
			read = blas.moeReadStream
		}
		err = finishExecution(state, state.Driver, buffers, state.Stream, read, &run, err)
	}()

	pointers := newGraphPointerTable(compiled, &scratch.pointers)
	var targetValues []DeviceValue
	if retainedTargets != nil {
		if retainedTargets.compiled != compiled || len(retainedTargets.values) != len(outputs) {
			return nil, errors.New("CUDA retained targets belong to another compiled graph")
		}
		targetValues = retainedTargets.values
	}
	if compiled.externalOutputs {
		if len(targetValues) != len(outputs) {
			return nil, errors.New("CUDA external-output graph requires retained targets")
		}
		for _, target := range targetValues {
			if target.Pointer == 0 {
				return nil, errors.New("CUDA external-output graph has an unbound target")
			}
		}
	}
	ownsOutput := func(index int) bool {
		return len(targetValues) == 0 || targetValues[index].Pointer == 0
	}
	retainedValues := make([]DeviceValue, len(outputs))
	for index, target := range targetValues {
		if target.Pointer == 0 {
			continue
		}
		node := outputs[index]
		if !target.Shape.Equal(node.Shape) {
			return nil, errors.New("CUDA retained output target is invalid")
		}
		contract := compiled.targetContracts[index]
		if contract.Alignment == 0 || uint64(target.Pointer)%contract.Alignment != 0 ||
			target.CapacityBytes < contract.Bytes {
			return nil, errors.New("CUDA retained output target capacity is insufficient")
		}
	}
	if cap(scratch.retainedStorage) < len(order) {
		scratch.retainedStorage = make([]bool, len(order))
	}
	if cap(scratch.retainedOffsets) < len(order) {
		scratch.retainedOffsets = make([]uint64, len(order))
	}
	retainedStorage := scratch.retainedStorage[:len(order)]
	retainedOffsets := scratch.retainedOffsets[:len(order)]
	retainedBytes, err := compiled.retainedLayout(func(index int) bool { return !ownsOutput(index) }, retainedStorage, retainedOffsets)
	if err != nil {
		return nil, err
	}
	var retainedBase driver.DevicePtr
	if retainOutputs && retainedBytes > 0 {
		lease, allocateErr := buffers.acquire(state, retainedBytes)
		err = allocateErr
		if err != nil {
			return nil, err
		}
		retainedBase = lease.pointer
		run.retained = append(run.retained, lease)
	}
	attributePointers := prepareAttributePointers(&scratch.attributePointers, len(compiled.order))
	// The runtime attribute words and the host feeds reach the device in one lease and one copy a run.
	//   - the words come first, and each part starts at an allocation boundary, so a kernel reads it as aligned as its own allocation
	var staged []stagedHostBytes
	attributeBase := deviceInputs.attributeBase(runtimeAttributes)
	if compiled.attributeWords > 0 && attributeBase == 0 {
		if cap(scratch.attributeWords) < compiled.attributeWords {
			scratch.attributeWords = make([]uint32, compiled.attributeWords)
		}
		words := scratch.attributeWords[:compiled.attributeWords]
		if err := compiled.writeAttributeWords(words, resolvedAttributes); err != nil {
			return nil, err
		}
		staged = append(staged, stagedHostBytes{node: -1, data: driver.Bytes(words)})
	}
	for nodeIndex, frame := range compiled.nodes {
		node := compiled.order[nodeIndex]
		if node.Op != tensor.OpInput {
			continue
		}
		pointer, deviceFed := driver.DevicePtr(0), false
		outputIndex, retainedInput := frame.outputIndex()
		retainedInput = retainedInput && retainOutputs
		var inputTarget driver.DevicePtr
		if retainedInput {
			bytes, sizeErr := node.Shape.Bytes(node.Type)
			if sizeErr != nil {
				return nil, sizeErr
			}
			inputTarget = retainedBase + driver.DevicePtr(retainedOffsets[nodeIndex])
			if !ownsOutput(outputIndex) {
				inputTarget = targetValues[outputIndex].Pointer
			}
			retainedValues[outputIndex] = DeviceValue{Pointer: inputTarget, Shape: node.Shape, CapacityBytes: bytes}
		}
		if inputSlot := -frame.operandOffset - 1; deviceInputs != nil && deviceInputs.Pointers[inputSlot] != 0 {
			pointer, deviceFed = deviceInputs.Pointers[inputSlot], true
		}
		if deviceFed {
			if node.Type != dtype.F32 && node.Type != dtype.BF16 && node.Type != dtype.F16 &&
				node.Type != dtype.F8E4M3 && node.Type != dtype.I8ConvRot && node.Type != dtype.I8 && node.Type != dtype.I32 && !nativeQuantizedType(node.Type) {
				return nil, fmt.Errorf("CUDA device feed %q has unsupported type %s", node.Name, node.Type)
			}
			if pointer == 0 {
				return nil, fmt.Errorf("device feed for input %q is null", node.Name)
			}
			if _, duplicate := feeds[node]; duplicate {
				return nil, fmt.Errorf("input %q has both host and device feeds", node.Name)
			}
			if retainedInput && pointer != inputTarget {
				bytes := retainedValues[outputIndex].CapacityBytes
				source, sourceErr := newDeviceAddressRange(pointer, bytes)
				target, targetErr := newDeviceAddressRange(inputTarget, bytes)
				if sourceErr != nil || targetErr != nil || deviceRangesOverlap(source, target) {
					return nil, errors.Join(sourceErr, targetErr, errors.New("retained input target overlaps its source or has an invalid range"))
				}
				if err := state.Driver.MemcpyDtoD(inputTarget, pointer, bytes); err != nil {
					return nil, err
				}
				pointer = inputTarget
			}
			pointers.set(node, pointer)
			continue
		}
		if node.Type != dtype.F32 {
			return nil, fmt.Errorf("host feed %q has unsupported type %s", node.Name, node.Type)
		}
		value, ok := feeds[node]
		if !ok {
			if embedded, embeddedOK := node.Attrs.(tensor.EmbeddedInputAttributes); embeddedOK {
				value = reference.Value{Shape: node.Shape, Data: embedded.Data}
				ok = true
			}
		}
		if !ok {
			return nil, fmt.Errorf("missing feed for input %q", node.Name)
		}
		if !value.Shape.Equal(node.Shape) {
			return nil, fmt.Errorf("feed shape for %q does not match graph", node.Name)
		}
		elements, storageErr := value.Shape.Elements()
		if storageErr != nil {
			return nil, storageErr
		}
		if value.Storage == reference.ValueMaterialized && elements != uint64(len(value.Data)) {
			return nil, fmt.Errorf("feed storage for %q has %d elements, need %d", node.Name, len(value.Data), elements)
		}
		if value.Storage == reference.ValueImplicitZero && len(value.Data) != 0 {
			return nil, fmt.Errorf("implicit-zero feed %q has materialized data", node.Name)
		}
		if value.Storage == reference.ValueMaterialized && !retainedInput {
			staged = append(staged, stagedHostBytes{node: nodeIndex, data: driver.Bytes(value.Data)})
			continue
		}
		bytes, err := node.Shape.Bytes(node.Type)
		if err != nil {
			return nil, err
		}
		pointer = inputTarget
		if !retainedInput {
			lease, err := buffers.acquire(state, bytes)
			if err != nil {
				return nil, err
			}
			run.input = append(run.input, lease)
			pointer = lease.pointer
		}
		pointers.set(node, pointer)
		if value.Storage == reference.ValueImplicitZero {
			run.pending = true
			if err := state.Driver.MemsetD32Async(
				pointer,
				0,
				elements,
				state.Stream,
			); err != nil {
				return nil, err
			}
		} else if value.Storage == reference.ValueMaterialized {
			if err := state.Driver.MemcpyHtoD(pointer, driver.Bytes(value.Data)); err != nil {
				return nil, err
			}
		} else {
			return nil, fmt.Errorf("feed storage for %q is invalid", node.Name)
		}
	}
	if len(staged) > 0 {
		var total uint64
		for index := range staged {
			staged[index].offset = total
			next, ok := checked.Align(total+uint64(len(staged[index].data)), deviceAllocationAlignment)
			if !ok {
				return nil, errors.New("CUDA host feed bytes overflow uint64")
			}
			total = next
		}
		// A cache keeping its frames stages a captured run through its one
		// buffer: a pooled lease's address follows the pool's reuse order,
		// which other holders of its size class reorder, and a replay keys
		// on it.
		var lease deviceBufferLease
		if retainOutputs && execCache.keepsFrames() {
			lease, err = execCache.stagedLease(state, buffers, total)
			if err != nil {
				return nil, err
			}
		} else {
			lease, err = buffers.acquire(state, total)
			if err != nil {
				return nil, err
			}
			run.auxiliary = append(run.auxiliary, lease)
		}
		host := make([]byte, total)
		for _, part := range staged {
			copy(host[part.offset:], part.data)
			if part.node >= 0 {
				pointers.values[part.node] = lease.pointer + driver.DevicePtr(part.offset)
			}
		}
		if attributeBase == 0 {
			attributeBase = lease.pointer
		}
		if err := state.Driver.MemcpyHtoD(lease.pointer, host); err != nil {
			return nil, err
		}
	}
	for _, slot := range compiled.attributeSlots {
		attributePointers[slot.index] = attributeBase + driver.DevicePtr(uint64(slot.offset)*uint64(unsafe.Sizeof(uint32(0))))
	}

	for nodeIndex, frame := range compiled.nodes {
		node := compiled.order[nodeIndex]
		if node.Op == tensor.OpInput {
			continue
		}
		// A cache's writes (store, concatenation, append) output the cache, which may hold BF16.
		cacheWrite := node.Op == tensor.OpCacheAppend || node.Op == tensor.OpCacheStore || node.Op == tensor.OpConcat
		halfOutput := node.Type == dtype.F16 && (node.Op == tensor.OpMulMat || node.Op == tensor.OpCacheStore)
		if node.Type != dtype.F32 && !halfOutput && (!cacheWrite || node.Type != dtype.BF16) {
			return nil, fmt.Errorf("CUDA executor does not support %s for tensor %d", node.Type, node.ID)
		}
		if frame.skipped || frame.stagedOnly {
			continue
		}
		outputIndex, retainedOutput := frame.outputIndex()
		retainStorage := retainedStorage[nodeIndex]
		if frame.aliases {
			offset, offsetErr := frame.view.ByteOffset(node.Type)
			input := pointers.get(node.Inputs[frame.view.Input])
			if offsetErr != nil || uint64(input) > math.MaxUint64-offset {
				return nil, errors.Join(offsetErr, errors.New("CUDA storage view offset is invalid"))
			}
			retainedAlias := retainedOutput && ownsOutput(outputIndex) && compiled.outputAliases[outputIndex]
			retainedView := compiled.outputViews[outputIndex]
			if retainedAlias ||
				!(retainOutputs && retainedOutput) {
				pointer := input + driver.DevicePtr(offset)
				pointers.values[nodeIndex] = pointer
				if retainedAlias {
					if retainedView.source == nil {
						return nil, errors.New("CUDA retained storage view is invalid")
					}
					bytes, sizeErr := node.Shape.Bytes(node.Type)
					if sizeErr != nil {
						return nil, sizeErr
					}
					retainedValues[outputIndex] = DeviceValue{
						Pointer: pointer, Shape: node.Shape, CapacityBytes: bytes,
					}
				}
				continue
			}
		}
		if retainOutputs && (retainedOutput || retainStorage) {
			if retainedOutput && len(targetValues) != 0 && targetValues[outputIndex].Pointer != 0 {
				target := targetValues[outputIndex]
				if err := validateRetainedTargetAlias(
					node, frame.fusion, target, compiled.targetContracts[outputIndex], pointers,
				); err != nil {
					return nil, err
				}
				retainedValues[outputIndex] = target
				pointers.values[nodeIndex] = target.Pointer
				continue
			}
			offset := retainedOffsets[nodeIndex]
			if !retainStorage || uint64(retainedBase) > math.MaxUint64-offset {
				return nil, errors.New("CUDA retained output layout is invalid")
			}
			pointer := retainedBase + driver.DevicePtr(offset)
			if retainedOutput {
				bytes, sizeErr := node.Shape.Bytes(node.Type)
				if sizeErr != nil {
					return nil, sizeErr
				}
				retainedValues[outputIndex] = DeviceValue{
					Pointer: pointer, Shape: node.Shape, CapacityBytes: bytes,
				}
			}
			pointers.values[nodeIndex] = pointer
			continue
		}
		offset := arenaAt[nodeIndex]
		if offset == absentOffset {
			return nil, fmt.Errorf("tensor %d has no arena allocation", node.ID)
		}
		if uint64(arena) > math.MaxUint64-offset {
			return nil, errors.New("device pointer offset overflows uint64")
		}
		pointers.values[nodeIndex] = arena + driver.DevicePtr(offset)
	}

	if retainedTargets != nil && retainedTargets.HeldPrefix && len(run.retained) != 0 && experts != nil && experts.HeldHostExperts() {
		if err := buffers.reserveBranch(state, run.retained[0].size); err != nil {
			return nil, err
		}
	}
	// A retained run's read-back outputs take their pinned places before the run is launched.
	var readBack []readBackCopy
	if retainOutputs && len(compiled.readBack) != 0 {
		if readBack, err = compiled.planReadBack(state, retainedValues, &scratch.readBack); err != nil {
			return nil, err
		}
	}
	capturing := retainOutputs && execCache != nil
	// A captured run's decode groups ring for the CPU's experts on host, which this worker computes once it launches the run.
	var doorbell *moeDoorbell
	if capturing && experts != nil && blas != nil && blas.doorbell.host != nil && compiled.doorbellSlots > 0 {
		doorbell = &blas.doorbell
	}
	resetStaged := func() {
		if blas != nil {
			blas.stagedNode = nil
			blas.stagedPtr = 0
		}
		if q8Input != nil {
			q8Input.stagedNode, q8Input.stagedQ81, q8Input.q81 = nil, nil, 0
			if compiled.q81Bytes > 0 && !q8Input.spanKernels {
				q8Input.q81 = q8Input.staging + driver.DevicePtr(compiled.q81Offset)
			}
		}
	}
	resetStaged()
	if blas != nil {
		blas.moePrefetch.begin(compiled.prefetches)
		defer func() { err = errors.Join(err, blas.moePrefetch.end(state, blas.moeCopyStream)) }()
	}
	runLaunches := func() error {
		for _, nodeIndex := range compiled.launches {
			frame := compiled.nodes[nodeIndex]
			node := compiled.order[nodeIndex]
			operands := launchPointerFrame{
				arena: arena,
				ctx:   ctx, experts: experts, doorbell: doorbell,
				values:    pointers.values,
				slots:     compiled.operandSlots[frame.operandOffset : frame.operandOffset+len(node.Inputs)+1],
				attribute: attributePointers[nodeIndex],
			}
			if frame.aliases {
				outputIndex, retainedOutput := frame.outputIndex()
				retainedAlias := retainedOutput && ownsOutput(outputIndex) && compiled.outputAliases[outputIndex]
				if retainedAlias || !(retainOutputs && retainedOutput) {
					continue
				}
			}
			if state.Profile != nil {
				// A BF16 cross-attention can write the sum directly. Attribute
				// its packs and kernel to the attention folded into that Add.
				op, index := node, nodeIndex
				if f := frame.fusion; f != nil && f.kind == compiledFusionBF16Attention && f.peer != nil {
					op, index = f.peer, compiled.orderIndexes[f.peer]
				}
				state.Profile.Operation(op.Op.String(), profiledAttention(op, nodeAttributes(op, index, resolvedAttributes)))
			}
			var fusionOperands launchPointerFrame
			if frame.fusion != nil {
				// The fusion frame carries the HOST node's own attribute
				// pointer (a cache append's offset word); dropping it left
				// every fused append reading a zero offset address.
				fusionOperands = launchPointerFrame{
					values:    pointers.values,
					slots:     compiled.operandSlots[frame.fusion.operandOffset : frame.fusion.operandOffset+frame.fusion.operandCount],
					attribute: attributePointers[nodeIndex],
				}
			}
			if label, err := launchCompiledFusion(
				state, functions, blas, q8Input, node, frame.fusion, fusionOperands,
				attributePointers,
			); label != "" {
				if err != nil {
					return fmt.Errorf("launch tensor %d (%s): %w", node.ID, label, err)
				}
				continue
			}
			if err := frame.launcher(state, functions, blas, q8Input, node, nodeAttributes(node, nodeIndex, resolvedAttributes), operands); err != nil {
				return fmt.Errorf("launch tensor %d (%s): %w", node.ID, node.Op, err)
			}
		}
		return nil
	}
	var blasStaging, blasScores, q8Staging driver.DevicePtr
	if blas != nil {
		blasStaging, blasScores = blas.staging, blas.scores
	}
	if q8Input != nil {
		q8Staging = q8Input.staging
	}
	scratch.replayFrame = append(
		scratch.replayFrame[:0], arena, blasStaging, blasScores, q8Staging,
	)
	scratch.replayFrame = append(scratch.replayFrame, pointers.values...)
	scratch.replayFrame = append(scratch.replayFrame, attributePointers...)
	// A graph rings for the doorbell it was captured with, and for none where it was captured without one.
	var doorbellDescriptor driver.DevicePtr
	if doorbell != nil {
		doorbellDescriptor = doorbell.descriptor
	}
	scratch.replayFrame = append(scratch.replayFrame, doorbellDescriptor)
	frame := scratch.replayFrame
	replayed := false
	var ringBase uint32
	// A launch that fails may have queued work before it, as the MoE host gather queues its read: from here every exit
	// waits.
	run.pending = true
	if capturing {
		if exec, ok := execCache.match(compiled, frame); ok {
			if doorbell != nil {
				ringBase = doorbell.prepare()
			}
			if err := state.Driver.GraphLaunch(exec, state.Stream); err != nil {
				return nil, err
			}
			replayed = true
		}
	}
	if !replayed {
		if capturing {
			if reserveErr := buffers.reserveGraph(state); reserveErr != nil {
				return nil, reserveErr
			}
			if captureErr := state.Driver.StreamBeginCapture(state.Stream); captureErr != nil {
				return nil, captureErr
			}
		}
		// A capture the launches leave, by an error or by a panic the worker turns into one, is ended and its graph
		// destroyed unused, so the stream serves the next execution out of capture.
		ended := !capturing
		defer func() {
			if !ended {
				graph, _ := state.Driver.StreamEndCapture(state.Stream)
				_ = state.Driver.GraphDestroy(graph)
			}
		}()
		if doorbell != nil {
			doorbell.capture = doorbell.capture[:0]
		}
		if launchErr := runLaunches(); launchErr != nil {
			return nil, launchErr
		}
		if capturing {
			ended = true
			graph, captureErr := state.Driver.StreamEndCapture(state.Stream)
			if captureErr != nil {
				return nil, captureErr
			}
			defer state.Driver.GraphDestroy(graph)
			exec, storeErr := execCache.store(state, graph, compiled, frame)
			if storeErr != nil {
				return nil, storeErr
			}
			// Every capture with a doorbell rings for the same nodes, so a replay serves the last capture's.
			if doorbell != nil {
				compiled.doorbellRings = slices.Clone(doorbell.capture)
				ringBase = doorbell.prepare()
			}
			if err := state.Driver.GraphLaunch(exec, state.Stream); err != nil {
				return nil, err
			}
		}
	}
	rings := doorbell != nil && len(compiled.doorbellRings) > 0
	// The residency's copies start behind the run's own, which they would otherwise delay on the copy engine.
	if experts != nil {
		// A failure returns once the run is done (the deferred wait), which waits for no ring.
		if err := experts.StartExpertCopies(ctx, state); err != nil {
			if rings {
				doorbell.abandon()
			}
			return nil, err
		}
	}
	var serveErr error
	if rings {
		serveErr = doorbell.serve(ctx, state, experts, compiled.doorbellRings, ringBase)
	}
	// A retained run's read-back outputs come down behind its graph, before the one wait the run ends with, queued
	// once the doorbell is answered: a profiler's tracing made the queueing wait for the run, whose ring then went
	// unanswered.
	if serveErr == nil {
		serveErr = queueReadBack(state, readBack, retainedValues, scratch.readBack)
	}
	if serveErr == nil && whileRunning != nil {
		serveErr = whileRunning()
	}
	if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
		return nil, errors.Join(serveErr, err)
	}
	run.pending = false
	if rings {
		serveErr = errors.Join(serveErr, doorbell.failure())
	}
	if serveErr != nil {
		return nil, serveErr
	}
	if retainOutputs {
		run.handedOff = true
		return &executionResult{
			values: retainedValues,
			leases: run.retained,
			read:   takeReadBack(readBack, scratch.readBack, len(outputs)),
		}, nil
	}

	results := make(map[*tensor.Tensor]reference.Value, len(outputs))
	for _, output := range outputs {
		elements, err := output.Shape.Elements()
		if err != nil {
			return nil, err
		}
		if elements > uint64(math.MaxInt) {
			return nil, errors.New("output is too large for host memory")
		}
		data := make([]float32, int(elements))
		if err := state.Driver.MemcpyDtoH(driver.Bytes(data), pointers.get(output)); err != nil {
			return nil, err
		}
		results[output] = reference.Value{Shape: output.Shape, Data: data}
	}
	return &executionResult{host: results}, nil
}

type quantKernelDescriptor struct {
	label   string
	getRows kernelFunctionID
	mulMat  kernelFunctionID
}

var quantKernels = [dtype.Count]quantKernelDescriptor{
	dtype.Q8_0:   {"Q8_0", kernelGetRowsQ80F32, kernelMulMatQ80F32},
	dtype.Q8_1:   {"Q8_1", kernelGetRowsQ81F32, kernelMulMatQ81F32},
	dtype.Q8K:    {"Q8_K", kernelGetRowsQ8KF32, kernelMulMatQ8KF32},
	dtype.Q4_0:   {"Q4_0", kernelGetRowsQ40F32, kernelMulMatQ40F32},
	dtype.Q4_1:   {"Q4_1", kernelGetRowsQ41F32, kernelMulMatQ41F32},
	dtype.Q5_0:   {"Q5_0", kernelGetRowsQ50F32, kernelMulMatQ50F32},
	dtype.Q5_1:   {"Q5_1", kernelGetRowsQ51F32, kernelMulMatQ51F32},
	dtype.Q1_0:   {"Q1_0", kernelGetRowsQ10F32, kernelMulMatQ10F32},
	dtype.Q2_0:   {"Q2_0", kernelGetRowsQ20F32, kernelMulMatQ20F32},
	dtype.TQ2_0:  {"TQ2_0", kernelGetRowsTq20F32, kernelMulMatTq20F32},
	dtype.TQ1_0:  {"TQ1_0", kernelGetRowsTq10F32, kernelMulMatTq10F32},
	dtype.Q2K:    {"Q2_K", kernelGetRowsQ2KF32, kernelMulMatQ2KF32},
	dtype.Q3K:    {"Q3_K", kernelGetRowsQ3KF32, kernelMulMatQ3KF32},
	dtype.Q4K:    {"Q4_K", kernelGetRowsQ4KF32, kernelMulMatQ4KF32},
	dtype.Q5K:    {"Q5_K", kernelGetRowsQ5KF32, kernelMulMatQ5KF32},
	dtype.IQ4XS:  {"IQ4_XS", kernelGetRowsIq4XsF32, kernelMulMatIq4XsF32},
	dtype.IQ4NL:  {"IQ4_NL", kernelGetRowsIq4NlF32, kernelMulMatIq4NlF32},
	dtype.IQ2XXS: {"IQ2_XXS", kernelGetRowsIq2XxsF32, kernelMulMatIq2XxsF32},
	dtype.IQ2XS:  {"IQ2_XS", kernelGetRowsIq2XsF32, kernelMulMatIq2XsF32},
	dtype.IQ2S:   {"IQ2_S", kernelGetRowsIq2SF32, kernelMulMatIq2SF32},
	dtype.IQ3XXS: {"IQ3_XXS", kernelGetRowsIq3XxsF32, kernelMulMatIq3XxsF32},
	dtype.IQ3S:   {"IQ3_S", kernelGetRowsIq3SF32, kernelMulMatIq3SF32},
	dtype.IQ1S:   {"IQ1_S", kernelGetRowsIq1SF32, kernelMulMatIq1SF32},
	dtype.IQ1M:   {"IQ1_M", kernelGetRowsIq1MF32, kernelMulMatIq1MF32},
	dtype.MXFP4:  {"MXFP4", kernelGetRowsMxfp4F32, kernelMulMatMxfp4F32},
	dtype.NVFP4:  {"NVFP4", kernelGetRowsNvfp4F32, kernelMulMatNvfp4F32},
	dtype.Q6K:    {"Q6_K", kernelGetRowsQ6KF32, kernelMulMatQ6KF32},
}

func quantKernel(dataType dtype.Type) (quantKernelDescriptor, bool) {
	if dataType >= dtype.Count {
		return quantKernelDescriptor{}, false
	}
	descriptor := quantKernels[dataType]
	return descriptor, descriptor.label != ""
}

type blasState struct {
	moeRoutes  []uint32
	moeCounts  []uint32
	moeOffsets []uint32
	moeTable   []uint32
	// moeSources and moeHosted hold a group's expert addresses and host bytes a bank, and moeCopyTable its copied addresses.
	moeSources   []driver.DevicePtr
	moeHosted    [][]byte
	moeCopyTable []driver.DevicePtr
	moeBatches   []moeBatch
	moeCopied    []uint32
	// moeTensor holds a group's experts that take their products on tensor cores, a batch's after the card's.
	moeTensor []uint32
	// hostPool computes experts in host memory on the CPU; hostInput and hostRows are its pinned input rows
	// and output slots, hostQuantized its tokens' Q8_K activations, hostTokens and hostQuantizedAt which.
	hostPool        *hostexpert.Pool
	hostInput       []byte
	hostRows        []byte
	hostQuantized   []byte
	hostTokens      []uint32
	hostQuantizedAt []int
	// doorbell hands a captured decode step's experts on host to the CPU.
	doorbell moeDoorbell
	// moeCopyStream copies host experts beside the compute stream, and moeReadStream brings the CPU's input rows
	// back beside both.
	moeCopyStream driver.Stream
	moeReadStream driver.Stream
	// moePrefetch copies the next routed prompt node's host experts on moeCopyStream while the node before computes.
	moePrefetch  moePrefetch
	library      *cublas.Library
	handle       cublas.Handle
	staging      driver.DevicePtr
	stagingBytes uint64
	stagedNode   *tensor.Tensor
	stagedPtr    driver.DevicePtr
	// stagedType is the dtype the staged activation was packed to; a
	// node feeding both F16 and BF16 weights repacks when it switches.
	stagedType dtype.Type
	// scores: attention score staging for the strided-batched SGEMM path
	scores     driver.DevicePtr
	scoreBytes uint64
	// lt owns native tensor-core products with one bounded shape cache per token count.
	lt                 cublas.LtHandle
	matmulPlans        map[matmulWeightShape]*cublas.MatmulPlan
	matmulPlanColumns  uint32
	convolutionLibrary *cudnn.Library
	convolutionPlans   map[cudnn.Shape]cudnn.Convolution
}

var (
	q8InputTraits = sync.OnceValue(func() dtype.Traits {
		traits, _ := dtype.Q8_1.Traits()
		return traits
	})
	f32ScalarBytes = sync.OnceValue(func() uint64 {
		width, _ := dtype.F32.ScalarBytes()
		return width
	})
	bf16ScalarBytes = sync.OnceValue(func() uint64 {
		width, _ := dtype.BF16.ScalarBytes()
		return width
	})
	f16ScalarBytes = sync.OnceValue(func() uint64 {
		width, _ := dtype.F16.ScalarBytes()
		return width
	})
)

type q8InputState struct {
	processors   uint64
	staging      driver.DevicePtr
	stagingBytes uint64
	stagedNode   *tensor.Tensor
	// q81 is the run's q8_1 activations for its K-quant products (CompiledGraph.q81Offset), zero where it has none or
	// spanKernels keeps them on the q8-input span kernels (KeepSpanKernels); stagedQ81 is the source whose columns it
	// holds.
	q81         driver.DevicePtr
	stagedQ81   *tensor.Tensor
	spanKernels bool
}

// KeepSpanKernels keeps the K-quant products of one to eight columns on the q8-input span kernels, where they take
// Strata's native MMVQ (kQuantProducts): the path a held-out check holds the native products to.
func (e *Executor) KeepSpanKernels() error {
	if e == nil {
		return errors.New("span kernels executor is unavailable")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return errors.New("span kernels executor is closed")
	}
	e.resources.q8Input.spanKernels = true
	return nil
}

func (e *Executor) ensureResources(
	state *device.State,
	needBlas bool,
	q8InputBytes uint64,
	attentionScoreBytes uint64,
	matmulStagingBytes uint64,
	convolutions ...cudnn.Shape,
) (*executorResources, error) {
	if e.resources.modules[0] == 0 {
		// The bundle the binary embeds is held to its manifest by kernel's TestValidateAssets at every commit that changes
		// it; hashing its 14 MB here took 11 ms of every model's first request.
		// The modules in kernelModuleCount's order: the operation module, MOSS's source-pinned native kernels, Strata's QSA
		// kernels, then its round's native kernels.
		var modules [kernelModuleCount]driver.Module
		for index, ptx := range [kernelModuleCount][]byte{kernel.OpsF32PTX, kernel.OpsNativePTX, kernel.StrataQsaPTX, kernel.StrataNativePTX} {
			module, err := kernel.LoadModule(state.Driver, ptx)
			if err != nil {
				return nil, errors.Join(err, unloadModules(state.Driver, modules[:index]))
			}
			modules[index] = module
		}
		functions, err := loadFunctions(state.Driver, modules)
		if err == nil {
			err = configureLargeSharedKernels(state.Driver, functions)
		}
		if err != nil {
			return nil, errors.Join(err, unloadModules(state.Driver, modules[:]))
		}
		e.resources.modules = modules
		e.resources.functions = functions
	}
	// The score staging and the tables the launches keep live beside cuBLAS's handles; a graph that needs only the staging
	// opens no cuBLAS, and the first graph that takes a cuBLAS product opens it.
	if (needBlas || attentionScoreBytes > 0) && e.resources.blas == nil {
		e.resources.blas = &blasState{}
	}
	if needBlas && e.resources.blas.library == nil {
		library, err := cublas.Open()
		if err != nil {
			return nil, err
		}
		handle, err := library.Create()
		if err != nil {
			return nil, errors.Join(err, library.Close())
		}
		if err := library.SetStream(handle, state.Stream); err != nil {
			return nil, errors.Join(err, library.Destroy(handle), library.Close())
		}
		lt, err := library.CreateLt()
		if err != nil {
			return nil, errors.Join(err, library.Destroy(handle), library.Close())
		}
		e.resources.blas.library, e.resources.blas.handle, e.resources.blas.lt = library, handle, lt
	}
	if len(convolutions) > 0 {
		if e.resources.blas == nil {
			return nil, errors.New("winograd convolution requires prepared BLAS resources")
		}
		bytes, err := e.resources.blas.convolutionStaging(state, convolutions)
		if err != nil {
			return nil, err
		}
		matmulStagingBytes = max(matmulStagingBytes, bytes)
	}
	// A run takes back the whole staging: its launches size their rows to all of it and place their activations at its
	// end, where the experts' slots are carved first (launch_linear_layout.go).
	if matmulStagingBytes > 0 && e.resources.blas != nil {
		if err := e.resources.reclaim(state, e.resources.blas.staging, e.resources.blas.stagingBytes, e.resources.blas.stagingBytes, &e.resources.stagingLent); err != nil {
			return nil, err
		}
	}
	if matmulStagingBytes > 0 && e.resources.blas != nil && e.resources.blas.stagingBytes < matmulStagingBytes {
		staging, err := e.resources.allocate(state, matmulStagingBytes)
		if err != nil {
			return nil, err
		}
		if e.resources.blas.staging != 0 {
			if err := e.resources.graphExecs.drop(state); err != nil {
				return nil, errors.Join(err, state.Driver.MemFree(staging))
			}
			if err := state.Driver.MemFree(e.resources.blas.staging); err != nil {
				return nil, errors.Join(err, state.Driver.MemFree(staging))
			}
		}
		e.resources.blas.staging = staging
		e.resources.blas.stagingBytes = matmulStagingBytes
	}
	// A run takes back the part of the lent scores and Q8 staging it uses, the whole of either it outgrows before it is
	// freed: a short read leaves the rest with the experts.
	if attentionScoreBytes > 0 && e.resources.blas != nil {
		if err := e.resources.reclaim(state, e.resources.blas.scores, min(attentionScoreBytes, e.resources.blas.scoreBytes),
			e.resources.blas.scoreBytes, &e.resources.scoresLent); err != nil {
			return nil, err
		}
	}
	if q8InputBytes > 0 {
		if err := e.resources.reclaim(state, e.resources.q8Input.staging, min(q8InputBytes, e.resources.q8Input.stagingBytes),
			e.resources.q8Input.stagingBytes, &e.resources.q8Lent); err != nil {
			return nil, err
		}
	}
	if attentionScoreBytes > 0 && e.resources.blas != nil && e.resources.blas.scoreBytes < attentionScoreBytes {
		scores, err := e.resources.allocate(state, attentionScoreBytes)
		if err != nil {
			return nil, err
		}
		if e.resources.blas.scores != 0 {
			if err := e.resources.graphExecs.drop(state); err != nil {
				return nil, errors.Join(err, state.Driver.MemFree(scores))
			}
			if err := state.Driver.MemFree(e.resources.blas.scores); err != nil {
				return nil, errors.Join(err, state.Driver.MemFree(scores))
			}
		}
		e.resources.blas.scores = scores
		e.resources.blas.scoreBytes = attentionScoreBytes
	}
	if q8InputBytes > e.resources.q8Input.stagingBytes {
		staging, err := e.resources.allocate(state, q8InputBytes)
		if err != nil {
			return nil, err
		}
		if e.resources.q8Input.staging != 0 {
			if err := e.resources.graphExecs.drop(state); err != nil {
				return nil, errors.Join(err, state.Driver.MemFree(staging))
			}
			if err := state.Driver.MemFree(e.resources.q8Input.staging); err != nil {
				return nil, errors.Join(err, state.Driver.MemFree(staging))
			}
		}
		e.resources.q8Input.staging = staging
		e.resources.q8Input.stagingBytes = q8InputBytes
	}
	return &e.resources, nil
}

func (r *executorResources) ensureArena(state *device.State, size uint64) (driver.DevicePtr, error) {
	return r.growArena(state, size, r.arena != 0)
}

// growArena gives the arena size bytes at least, a growth rounded up to the granule where rounded.
func (r *executorResources) growArena(state *device.State, size uint64, rounded bool) (driver.DevicePtr, error) {
	r.arenaUse.requiredBytes = size
	r.arenaUse.peakRequiredBytes = max(r.arenaUse.peakRequiredBytes, size)
	if size == 0 {
		return 0, nil
	}
	if r.arena != 0 && r.arenaSize >= size {
		return r.arena, nil
	}
	// A first arena takes its need exactly, since the rounding below paid nothing on the one arena most models hold yet
	// held 64 MiB idle on each (17 peak rows of the run of 2026-10-24); a run's growing arena rounds its need up
	// (arenaGranule), and takes its need alone where the card has no room for the rest.
	if err := r.releaseArena(state); err != nil {
		return 0, err
	}
	grown := size
	if rounded {
		grown = arenaBytes(size)
	}
	next, err := r.allocate(state, grown)
	if err != nil {
		grown = size
		if next, err = r.allocate(state, size); err != nil {
			return 0, err
		}
	}
	r.arena, r.arenaSize = next, grown
	r.arenaUse.growths++
	return r.arena, nil
}

// arenaGranule rounds a growing arena's need up: a prompt a token longer than the last needs a few bytes more, and
// each growth frees the arena, drops the graphs that name it and waits while Windows clears the new allocation (a
// Flash-Next 16K prompt's read waited about 100 ms for its 2.8 GB). A share of the need to spare (a quarter) also kept
// a long prompt's second chunk from growing it again, but held card memory the experts lost: agent turns decoded 2.8%
// slower over three alternating rounds. It trades the growths a rounding saves against the card memory it holds
// idle.
const arenaGranule = uint64(64 << 20)

// arenaBytes is the arena a run needing need bytes grows to.
func arenaBytes(need uint64) uint64 {
	if need > math.MaxUint64-arenaGranule {
		return need
	}
	return (need + arenaGranule - 1) / arenaGranule * arenaGranule
}

// releaseArena frees the arena; captured graphs address it directly, so none may replay over the range freed.
func (r *executorResources) releaseArena(state *device.State) error {
	if r.arena == 0 {
		return nil
	}
	if err := r.graphExecs.drop(state); err != nil {
		return err
	}
	if err := state.Driver.MemFree(r.arena); err != nil {
		return err
	}
	r.arena, r.arenaSize = 0, 0
	return nil
}

// ensurePromptArena is ensureArena for a one-shot run: no captured graph names its arena, so it grows without dropping
// a kept graph.
func (r *executorResources) ensurePromptArena(state *device.State, size uint64) (driver.DevicePtr, error) {
	r.arenaUse.requiredBytes = size
	r.arenaUse.peakRequiredBytes = max(r.arenaUse.peakRequiredBytes, size)
	if size == 0 {
		return 0, nil
	}
	if err := r.reclaim(state, r.promptArena, size, r.promptArenaSize, &r.promptArenaLent); err != nil {
		return 0, err
	}
	if r.promptArena != 0 && r.promptArenaSize >= size {
		return r.promptArena, nil
	}
	if err := r.releasePromptArena(state); err != nil {
		return 0, err
	}
	grown := arenaBytes(size)
	next, err := r.allocate(state, grown)
	if err != nil {
		grown = size
		if next, err = r.allocate(state, size); err != nil {
			return 0, err
		}
	}
	r.promptArena, r.promptArenaSize = next, grown
	r.arenaUse.growths++
	return next, nil
}

// releasePromptArena frees the one-shot runs' arena; each of those runs ended with its stream's wait.
func (r *executorResources) releasePromptArena(state *device.State) error {
	if r.promptArena == 0 {
		return nil
	}
	if err := r.reclaim(state, r.promptArena, r.promptArenaSize, r.promptArenaSize, &r.promptArenaLent); err != nil {
		return err
	}
	if err := state.Driver.MemFree(r.promptArena); err != nil {
		return err
	}
	r.promptArena, r.promptArenaSize = 0, 0
	return nil
}

// reclaim takes back the first need bytes of the size bytes at pointer from the experts where they are lent, before
// the executor uses them, and all of them before it frees them.
func (r *executorResources) reclaim(state *device.State, pointer driver.DevicePtr, need, size uint64, lent *bool) error {
	if !*lent {
		return nil
	}
	if r.experts != nil {
		if err := r.experts.ReclaimExpertMemory(context.Background(), state, pointer, min(need, size)); err != nil {
			return err
		}
	}
	*lent = need < size
	return nil
}

// ReleasePromptMemory lends the expert residency the card memory a prompt's read borrowed, its one-shot arena, the
// matmul staging and the buffer pool's free buffers (lendFree), which the decode's promotions fill while the request
// decodes and the next read takes back, as Strata's prompt borrows its cache's slots and gives them back: a 16K-token
// read had left Flash-Next's card 5.6 GB of experts short through every decode after it. Lent, not freed: freed, each
// next read cleared its arena again and moved experts out of the card's allocations to allocate it (about 220 ms of a
// 16K read's first token). Without a residency, a model's one arena, grown by the read, is freed where it exceeds what
// its captured runs need by more than the pool holds idle (deviceBufferFreeShare), and the decode takes its own again
// and captures its graphs over it: a 16K-token read had left Qwen3.8-27B 3.4 GB it never used again. A read within that
// leaves the arena as it is, since freeing it costs every request a new arena and its graphs again (a 5-token request on
// Qwen3.5-9B took 2 to 6 ms more to its first token to free 54 MB).
func (e *Executor) ReleasePromptMemory(ctx context.Context) error {
	if e == nil {
		return nil
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed || e.worker == nil {
		return nil
	}
	if e.resources.experts == nil {
		resources := &e.resources
		return e.worker.Do(ctx, func(state *device.State) error {
			idle, err := resources.buffers.idleLimit(state)
			if err != nil || resources.arenaSize <= resources.arenaUse.capturedBytes+idle {
				return err
			}
			if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
				return err
			}
			if err := resources.graphExecs.drop(state); err != nil {
				return err
			}
			return resources.releaseArena(state)
		})
	}
	resources := &e.resources
	return e.worker.Do(ctx, func(state *device.State) error {
		// The read's runs end before the experts' copies, on a stream of their own, may write where they ran.
		if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
			return err
		}
		// Memory already lent is lent again whole, the read done with the part it took back.
		lend := func(pointer driver.DevicePtr, bytes uint64, lent *bool) error {
			if pointer == 0 {
				return nil
			}
			if err := resources.experts.LendExpertMemory(ctx, state, pointer, bytes); err != nil {
				return err
			}
			*lent = true
			return nil
		}
		if err := lend(resources.promptArena, resources.promptArenaSize, &resources.promptArenaLent); err != nil {
			return err
		}
		if resources.blas != nil {
			if err := errors.Join(lend(resources.blas.staging, resources.blas.stagingBytes, &resources.stagingLent),
				lend(resources.blas.scores, resources.blas.scoreBytes, &resources.scoresLent)); err != nil {
				return err
			}
		}
		if err := lend(resources.q8Input.staging, resources.q8Input.stagingBytes, &resources.q8Lent); err != nil {
			return err
		}
		return resources.buffers.lendFree(func(pointer driver.DevicePtr, bytes uint64) error {
			return resources.experts.LendExpertMemory(ctx, state, pointer, bytes)
		})
	})
}

func (e *Executor) closeResources(state *device.State) error {
	e.resources.released = true
	var errs []error
	if err := e.resources.buffers.close(state); err != nil {
		errs = append(errs, err)
	}
	if e.resources.arena != 0 {
		if err := state.Driver.MemFree(e.resources.arena); err != nil {
			errs = append(errs, err)
		}
		e.resources.arena = 0
		e.resources.arenaSize = 0
	}
	if e.resources.mergeWork != 0 {
		errs = append(errs, state.Driver.MemFree(e.resources.mergeWork))
		e.resources.mergeWork, e.resources.mergeWorkBytes = 0, 0
	}
	if err := e.resources.releasePromptArena(state); err != nil {
		errs = append(errs, err)
	}
	if len(e.resources.scratch.readBack) > 0 {
		errs = append(errs, state.Driver.MemFreeHost(e.resources.scratch.readBack))
		e.resources.scratch.readBack = nil
	}
	if err := e.resources.graphExecs.close(state); err != nil {
		errs = append(errs, err)
	}
	if e.resources.blas != nil {
		// The copy and read streams are idle once a run ends: its compute stream waited for each copy, and its
		// host for each read.
		for _, stream := range []driver.Stream{e.resources.blas.moeCopyStream, e.resources.blas.moeReadStream} {
			if stream != 0 {
				errs = append(errs, state.Driver.StreamDestroy(stream))
			}
		}
		// The host experts' buffers are idle once a run ends, whose stream finished each upload from them.
		for _, buffer := range [][]byte{e.resources.blas.hostInput, e.resources.blas.hostRows} {
			if len(buffer) > 0 {
				errs = append(errs, state.Driver.MemFreeHost(buffer))
			}
		}
		if e.resources.blas.hostPool != nil {
			e.resources.blas.hostPool.Close()
		}
		errs = append(errs, e.resources.blas.doorbell.close(state))
		if e.resources.blas.staging != 0 {
			errs = append(errs, e.resources.reclaim(state, e.resources.blas.staging, e.resources.blas.stagingBytes, e.resources.blas.stagingBytes, &e.resources.stagingLent))
			errs = append(errs, state.Driver.MemFree(e.resources.blas.staging))
			e.resources.blas.staging = 0
			e.resources.blas.stagingBytes = 0
			e.resources.blas.stagedNode = nil
		}
		errs = append(errs, e.resources.releaseScores(state))
		errs = append(errs, e.resources.blas.dropMatmulPlans(), e.resources.blas.closeConvolutions())
		if library := e.resources.blas.library; library != nil {
			errs = append(errs, library.DestroyLt(e.resources.blas.lt), library.Destroy(e.resources.blas.handle), library.Close())
		}
		e.resources.blas = nil
	}
	if e.resources.q8Input.staging != 0 {
		errs = append(errs, e.resources.reclaim(state, e.resources.q8Input.staging, e.resources.q8Input.stagingBytes, e.resources.q8Input.stagingBytes, &e.resources.q8Lent))
		errs = append(errs, state.Driver.MemFree(e.resources.q8Input.staging))
		e.resources.q8Input = q8InputState{}
	}
	if e.resources.modules[0] != 0 {
		errs = append(errs, unloadModules(state.Driver, e.resources.modules[:]))
		e.resources.modules = [kernelModuleCount]driver.Module{}
		e.resources.functions = functionSet{}
	}
	return errors.Join(errs...)
}

func packedOffset(part *tensor.Tensor, layout tensor.GroupSliceAttributes) (driver.DevicePtr, uint32) {
	storage := part.Inputs[0].Type
	width, _ := storage.ScalarBytes()
	return driver.DevicePtr(layout.Offset * width), kernelBool(storage == dtype.F16)
}
