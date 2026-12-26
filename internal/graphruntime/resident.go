package graphruntime

import (
	"context"
	"errors"
	"fmt"

	"overgo/internal/checked"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/cuda/executor"
	"overgo/internal/devicestats"
	"overgo/internal/tensor"
	"overgo/internal/tensor/dtype"
	"overgo/internal/tensor/reference"
)

type residentBinding struct {
	source string
	name   string
	type_  dtype.Type
	shape  tensor.Shape
}

type residentAllocation struct {
	key     residentBinding
	pointer driver.DevicePtr
	bytes   uint64
	refs    int
	// chunk is the allocation the input is packed in.
	chunk *residentChunk
}

// residentChunk is one card allocation a program's bound inputs are packed in. A chunk is sized to what the card
// charges the input it was made for, so it costs what that input alone would (ResidentCharge), and the inputs the
// program binds after it fill the rest. A small input the card packs at no loss takes a chunk of its own size. It is
// freed once no input in it is held.
type residentChunk struct {
	pointer     driver.DevicePtr
	bytes, used uint64
	live        int
}

// The card's charge for an allocation, measured as free memory's fall over 256 allocations of each size
// (resident-bytes/measured-granule): up to residentPacked it packs allocations together at no loss; above that, up to
// residentMidPage, it charges residentMidPage (704 KB took 1 MiB); above that, whole residentPages (1.5 MiB took 2,
// 3 MiB took 4, 5 MiB took 6).
const (
	residentPacked  = 512 << 10
	residentMidPage = 1 << 20
	residentPage    = 2 << 20
)

// ResidentCharge is what the card charges one new resident input before reusing slack.
func ResidentCharge(bytes uint64) (uint64, bool) {
	switch {
	case bytes <= residentPacked:
		return checked.Align(bytes, residentAlignment)
	case bytes <= residentMidPage:
		return residentMidPage, true
	}
	return checked.Align(bytes, residentPage)
}

// residentAlignment is where each packed input begins, the alignment a card allocation itself gives.
const residentAlignment = 256

// drop lets go of one input in the chunk and frees the chunk once none is held; freed says it did.
func (c *residentChunk) drop(state *device.State) (freed bool, err error) {
	if c.live--; c.live > 0 {
		return false, nil
	}
	return true, state.Driver.MemFree(c.pointer)
}

// ResidentSession owns one device context and shared immutable inputs.
type ResidentSession struct {
	worker      *device.Worker
	executor    *executor.Executor
	byBinding   map[residentBinding]int
	allocations []residentAllocation
	staticBytes uint64
	// keeper packs the inputs the session keeps itself (Keep), and kept names them by their allocation.
	keeper *ResidentProgram
	kept   map[int]bool
}

// ResidentProgram owns compiled topology and indexed input slots.
type ResidentProgram struct {
	*executor.IndexedGraph
	dynamic []executor.InputSlot
	weights []int
	// chunk is the allocation the program packs its next new input in.
	chunk *residentChunk
}

// place finds room for a new input of bytes: in the program's chunk when its rest holds them, else in a new chunk of
// what the card charges the input alone. Only a chunk with room past its input becomes the one the next inputs fill.
func (p *ResidentProgram) place(state *device.State, bytes uint64) (driver.DevicePtr, *residentChunk, error) {
	aligned, fits := checked.Align(bytes, residentAlignment)
	charge, charged := ResidentCharge(aligned)
	if !fits || !charged {
		return 0, nil, errors.New("resident input size overflows")
	}
	chunk := p.chunk
	if chunk == nil || chunk.used+aligned > chunk.bytes {
		pointer, err := state.Driver.MemAlloc(charge)
		if err != nil {
			return 0, nil, err
		}
		chunk = &residentChunk{pointer: pointer, bytes: charge}
		if charge > aligned {
			p.chunk = chunk
		}
	}
	placed := chunk.pointer + driver.DevicePtr(chunk.used)
	chunk.used, chunk.live = chunk.used+aligned, chunk.live+1
	return placed, chunk, nil
}

// ResidentStats reports session-owned device storage and execution. StaticBytes are the bound inputs' own bytes, and
// HeldBytes what the card holds for them: each live chunk once, at what the card charged for it, the pages its packing
// rounds to among them, which the device's ledger counts.
type ResidentStats struct {
	StaticBytes uint64
	HeldBytes   uint64
	Device      devicestats.MemoryStats
	Execution   devicestats.ExecutionStats
}

// NewResidentSession opens one shared resident device session.
func NewResidentSession(ordinal int) (*ResidentSession, error) {
	worker, err := device.New(ordinal)
	if err != nil {
		return nil, err
	}
	runtime, err := executor.NewWithWorker(worker)
	if err != nil {
		return nil, errors.Join(err, worker.Close())
	}
	return NewResidentSessionOn(worker, runtime), nil
}

// NewResidentSessionOn opens a session on worker that runs its programs on runtime, and closes both with it. A session
// on a host worker (hostworker) and no runtime runs no graph: its releases and close run as a card's do, for a test of
// how its callers give them back.
func NewResidentSessionOn(worker *device.Worker, runtime *executor.Executor) *ResidentSession {
	return &ResidentSession{worker: worker, executor: runtime, byBinding: make(map[residentBinding]int)}
}

// Compile fixes one graph and its dynamic input order.
func (s *ResidentSession) Compile(
	ctx context.Context,
	label string,
	dynamic []*tensor.Tensor,
	outputs ...*tensor.Tensor,
) (*ResidentProgram, error) {
	if s == nil || s.worker == nil || s.executor == nil {
		return nil, errors.New("resident session is unavailable")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	program, err := CompileResidentProgram(label, dynamic, outputs)
	if err != nil {
		return nil, err
	}
	if err := s.executor.PrepareCompiled(ctx, program.Graph); err != nil {
		return nil, fmt.Errorf("%s: prepare: %w", label, err)
	}
	return program, nil
}

// CompileResidentProgram fixes the graph and slots without reserving execution
// memory. Use it when another stage runs before this program executes.
func CompileResidentProgram(label string, dynamic, outputs []*tensor.Tensor) (*ResidentProgram, error) {
	indexed, err := executor.CompileIndexed(outputs...)
	if err != nil {
		return nil, fmt.Errorf("%s: compile: %w", label, err)
	}
	program := &ResidentProgram{
		IndexedGraph: indexed,
		dynamic:      make([]executor.InputSlot, len(dynamic)),
	}
	for index, input := range dynamic {
		slot, ok := indexed.Graph.InputSlot(input)
		if !ok {
			return nil, fmt.Errorf("%s: dynamic input is not compiled", label)
		}
		program.dynamic[index] = slot
	}
	return program, nil
}

// Bind uploads or reuses one immutable program input.
func (s *ResidentSession) Bind(
	ctx context.Context,
	program *ResidentProgram,
	source string,
	name string,
	node *tensor.Tensor,
	payload func() ([]byte, error),
) error {
	return s.bind(ctx, program, source, name, node, func(bytes uint64) (residentFill, error) {
		data, err := payload()
		if err != nil {
			return nil, err
		}
		if uint64(len(data)) != bytes {
			return nil, fmt.Errorf("resident payload = %d bytes, want %d", len(data), bytes)
		}
		return func(state *device.State, placed driver.DevicePtr) error {
			return state.Driver.MemcpyHtoD(placed, data)
		}, nil
	})
}

// BindMerged binds one immutable int8 ConvRot program input as an adapter merge makes it on the card
// (executor.MergeInt8ConvRot, its output where the input is placed), or reuses the input of that source and name the
// session holds, merge read only where it holds none.
func (s *ResidentSession) BindMerged(
	ctx context.Context,
	program *ResidentProgram,
	source string,
	name string,
	node *tensor.Tensor,
	merge func() (executor.Int8ConvRotMerge, error),
) error {
	if node == nil || node.Type != dtype.I8ConvRot {
		return errors.New("a merged resident input is an int8 ConvRot weight")
	}
	return s.bind(ctx, program, source, name, node, func(uint64) (residentFill, error) {
		merged, err := merge()
		if err != nil {
			return nil, err
		}
		return func(state *device.State, placed driver.DevicePtr) error {
			merged.Output = placed
			return s.executor.MergeInt8ConvRot(state, merged)
		}, nil
	})
}

// BindDecoded binds one immutable F32 program input as an int8 ConvRot weight decodes to on the card
// (executor.DecodeInt8ConvRot, its output where the input is placed), by comfy_kitchen's float32 stages, or reuses the
// input of that source and name the session holds, the stored weight read only where it holds none.
func (s *ResidentSession) BindDecoded(
	ctx context.Context,
	program *ResidentProgram,
	source string,
	name string,
	node *tensor.Tensor,
	decode func() (executor.Int8ConvRotDecode, error),
) error {
	if node == nil || node.Type != dtype.F32 {
		return errors.New("a decoded resident input is an F32 weight")
	}
	return s.bind(ctx, program, source, name, node, func(bytes uint64) (residentFill, error) {
		decoded, err := decode()
		if err != nil {
			return nil, err
		}
		if want := 4 * uint64(decoded.Rows) * uint64(decoded.Inner); want != bytes {
			return nil, fmt.Errorf("a decoded resident input of %d x %d F32 values is %d bytes, its input %d", decoded.Rows, decoded.Inner, want, bytes)
		}
		return func(state *device.State, placed driver.DevicePtr) error {
			decoded.Output = placed
			return s.executor.DecodeInt8ConvRot(state, decoded)
		}, nil
	})
}

// Keep holds an immutable input of source and name in node's type and shape in the session itself, beside the programs
// that bind it, until the session closes, and gives where it is: one a program has bound already is kept where it is,
// else payload is placed. A merge reads the weight it merges into there, whatever the programs since have bound merged
// in its place (moss-merge-order): reading it only where a program still held it as its file does, the workflow's
// Turbo sections read 5.3 GiB of rows from the file again after a section with other adapters.
func (s *ResidentSession) Keep(ctx context.Context, source, name string, node *tensor.Tensor, payload func() ([]byte, error)) (driver.DevicePtr, error) {
	if s == nil || s.worker == nil || s.byBinding == nil || node == nil {
		return 0, errors.New("resident keeping is unavailable")
	}
	if s.keeper == nil {
		s.keeper, s.kept = &ResidentProgram{}, map[int]bool{}
	}
	key := residentBinding{source: source, name: name, type_: node.Type, shape: node.Shape}
	if index, found := s.byBinding[key]; found {
		if !s.kept[index] {
			s.kept[index] = true
			s.allocations[index].refs++
		}
		return s.allocations[index].pointer, nil
	}
	bytes, err := node.Shape.Bytes(node.Type)
	if err != nil {
		return 0, err
	}
	data, err := payload()
	if err != nil {
		return 0, err
	}
	if uint64(len(data)) != bytes {
		return 0, fmt.Errorf("resident payload = %d bytes, want %d", len(data), bytes)
	}
	var pointer driver.DevicePtr
	var chunk *residentChunk
	if err := s.worker.Do(ctx, func(state *device.State) error {
		placed, held, placeErr := s.keeper.place(state, bytes)
		if placeErr != nil {
			return placeErr
		}
		if copyErr := state.Driver.MemcpyHtoD(placed, data); copyErr != nil {
			freed, freeErr := held.drop(state)
			if freed && held == s.keeper.chunk {
				s.keeper.chunk = nil
			}
			return errors.Join(copyErr, freeErr)
		}
		pointer, chunk = placed, held
		return nil
	}); err != nil {
		return 0, err
	}
	index := len(s.allocations)
	s.byBinding[key] = index
	s.kept[index] = true
	s.allocations = append(s.allocations, residentAllocation{key: key, pointer: pointer, bytes: bytes, refs: 1, chunk: chunk})
	s.staticBytes += bytes
	return pointer, nil
}

// residentFill writes an input's bytes where it is placed on the card, on the worker's turn.
type residentFill func(state *device.State, placed driver.DevicePtr) error

// bind places one immutable program input and fills it, the fill made of the input's bytes (prepare) only where the
// session holds no input of its source, name, type and shape, which it reuses instead.
func (s *ResidentSession) bind(
	ctx context.Context,
	program *ResidentProgram,
	source string,
	name string,
	node *tensor.Tensor,
	prepare func(bytes uint64) (residentFill, error),
) error {
	if s == nil || s.byBinding == nil || program == nil || program.Graph == nil || node == nil {
		return errors.New("resident binding is unavailable")
	}
	slot, ok := program.Graph.InputSlot(node)
	if !ok || checked.Nonzero(program.Inputs.Pointers[slot]) {
		return errors.New("resident static input is invalid")
	}
	bytes, err := node.Shape.Bytes(node.Type)
	if err != nil {
		return err
	}
	key := residentBinding{source: source, name: name, type_: node.Type, shape: node.Shape}
	allocationIndex, found := s.byBinding[key]
	var pointer driver.DevicePtr
	if found {
		pointer = s.allocations[allocationIndex].pointer
	} else {
		fill, prepareErr := prepare(bytes)
		if prepareErr != nil {
			return prepareErr
		}
		var chunk *residentChunk
		if err := s.worker.Do(ctx, func(state *device.State) error {
			placed, held, placeErr := program.place(state, bytes)
			if placeErr != nil {
				return placeErr
			}
			if fillErr := fill(state, placed); fillErr != nil {
				freed, freeErr := held.drop(state)
				if freed && held == program.chunk {
					program.chunk = nil
				}
				return errors.Join(fillErr, freeErr)
			}
			pointer, chunk = placed, held
			return nil
		}); err != nil {
			return err
		}
		allocationIndex = len(s.allocations)
		s.byBinding[key] = allocationIndex
		s.allocations = append(s.allocations, residentAllocation{key: key, pointer: pointer, bytes: bytes, chunk: chunk})
		s.staticBytes += bytes
	}
	program.Inputs.Pointers[slot] = pointer
	program.weights = append(program.weights, allocationIndex)
	s.allocations[allocationIndex].refs++
	return nil
}

// BindF32 binds one immutable F32 input.
func (s *ResidentSession) BindF32(
	ctx context.Context,
	program *ResidentProgram,
	source string,
	node *tensor.Tensor,
	values []float32,
) error {
	if node == nil || node.Type != dtype.F32 {
		return errors.New("resident static input must be F32")
	}
	return s.Bind(ctx, program, source, node.Name, node, func() ([]byte, error) {
		return driver.Bytes(values), nil
	})
}

// Execute runs with indexed static inputs and host dynamic inputs.
func (s *ResidentSession) Execute(
	ctx context.Context,
	program *ResidentProgram,
	host map[*tensor.Tensor]reference.Value,
) (map[*tensor.Tensor]reference.Value, error) {
	if s == nil || s.executor == nil || program == nil || program.Graph == nil {
		return nil, errors.New("resident execution is unavailable")
	}
	return s.executor.ExecuteCompiled(ctx, program.Graph, host, program.Inputs)
}

// ExecuteDevice runs with temporary indexed device inputs.
func (s *ResidentSession) ExecuteDevice(
	ctx context.Context,
	program *ResidentProgram,
	host map[*tensor.Tensor]reference.Value,
	pointers []driver.DevicePtr,
) (map[*tensor.Tensor]reference.Value, error) {
	if err := program.bindDynamic(pointers); err != nil {
		return nil, err
	}
	defer program.clearDynamic(len(pointers))
	return s.Execute(ctx, program, host)
}

// Retain runs with temporary device inputs and retains outputs.
func (s *ResidentSession) Retain(
	ctx context.Context,
	program *ResidentProgram,
	host map[*tensor.Tensor]reference.Value,
	pointers []driver.DevicePtr,
) (*executor.RetainedOutputs, error) {
	return s.retain(ctx, program, host, pointers, true)
}

// RetainOnce keeps the output buffers without capturing a CUDA graph for
// replay. A streaming prefill sees a different prefix on every call.
func (s *ResidentSession) RetainOnce(ctx context.Context, program *ResidentProgram, host map[*tensor.Tensor]reference.Value, pointers []driver.DevicePtr) (*executor.RetainedOutputs, error) {
	return s.retain(ctx, program, host, pointers, false)
}

func (s *ResidentSession) retain(ctx context.Context, program *ResidentProgram, host map[*tensor.Tensor]reference.Value, pointers []driver.DevicePtr, replay bool) (*executor.RetainedOutputs, error) {
	if s == nil || s.executor == nil || program == nil || program.Graph == nil {
		return nil, errors.New("resident execution is unavailable")
	}
	if err := program.bindDynamic(pointers); err != nil {
		return nil, err
	}
	defer program.clearDynamic(len(pointers))
	execute := s.executor.ExecuteRetainedCompiled
	if !replay {
		execute = s.executor.ExecuteRetainedCompiledOnce
	}
	return execute(ctx, program.Graph, host, program.Inputs, nil, nil)
}

// CopyDeviceValues detaches selected rows from retained outputs so their larger storage can be released.
func (s *ResidentSession) CopyDeviceValues(ctx context.Context, copies []executor.DeviceCopy) (*executor.RetainedOutputs, []executor.DeviceValue, error) {
	if s == nil || s.executor == nil {
		return nil, nil, errors.New("resident execution is unavailable")
	}
	return s.executor.CopyDeviceValues(ctx, copies)
}

// Release drops program references and frees unshared inputs, whatever the context says (device.Worker.Cleanup).
func (s *ResidentSession) Release(programs ...*ResidentProgram) error {
	if s == nil || s.worker == nil {
		return errors.New("resident session is unavailable")
	}
	return s.worker.Cleanup(func(state *device.State) error {
		var errs []error
		for _, program := range programs {
			if program == nil {
				continue
			}
			for _, allocationIndex := range program.weights {
				errs = append(errs, s.unref(state, allocationIndex))
			}
			program.Graph = nil
			program.Inputs = nil
			program.dynamic = nil
			program.weights = nil
		}
		s.trim()
		return errors.Join(errs...)
	})
}

// Unkeep drops the session's own hold (Keep) on each input it keeps of source, freeing those no program binds: a
// source whose inputs are no longer asked for, an adapter file replaced under its name, whose pairs had stayed on the
// card under its earlier content until the session closed (moss-merge-compute). It frees them whatever the context
// says (device.Worker.Cleanup).
func (s *ResidentSession) Unkeep(source string) error {
	if s == nil || s.worker == nil {
		return errors.New("resident session is unavailable")
	}
	return s.worker.Cleanup(func(state *device.State) error {
		var errs []error
		for index := range s.kept {
			if s.allocations[index].key.source == source {
				delete(s.kept, index)
				errs = append(errs, s.unref(state, index))
			}
		}
		s.trim()
		return errors.Join(errs...)
	})
}

// unref drops one reference to an allocation, on the worker's turn (state), freeing it where it was the last.
func (s *ResidentSession) unref(state *device.State, index int) (err error) {
	allocation := &s.allocations[index]
	allocation.refs--
	if allocation.refs > 0 {
		return nil
	}
	if checked.Nonzero(allocation.pointer) {
		// Graphs captured over the allocation must not replay after its range is freed.
		if s.executor != nil {
			err = s.executor.DropGraphExecs(state)
		}
		freed, dropErr := allocation.chunk.drop(state)
		err = errors.Join(err, dropErr)
		// The chunk the session packs its next kept input in goes with it, where it was freed.
		if freed && s.keeper != nil && allocation.chunk == s.keeper.chunk {
			s.keeper.chunk = nil
		}
	}
	if allocation.bytes <= s.staticBytes {
		s.staticBytes -= allocation.bytes
	}
	delete(s.byBinding, allocation.key)
	*allocation = residentAllocation{}
	return err
}

// trim drops the released records that end the list: a released record is empty and nothing names it, so a session
// that binds and releases each request does not grow with them, and a live record keeps its index.
func (s *ResidentSession) trim() {
	for count := len(s.allocations); count > 0 && s.allocations[count-1] == (residentAllocation{}); count-- {
		s.allocations = s.allocations[:count-1]
	}
}

// ReleaseStageMemory frees the execution memory a finished stage leaves for its
// next run, for a session whose next stage places other weights. Bound inputs,
// compiled programs and retained outputs stay. It frees them whatever the
// context says (executor.Executor.ReleaseStageMemory).
func (s *ResidentSession) ReleaseStageMemory() error {
	if s == nil || s.executor == nil {
		return errors.New("resident session is unavailable")
	}
	return s.executor.ReleaseStageMemory()
}

// Seal drops deduplication metadata after all programs bind.
func (s *ResidentSession) Seal() {
	if s == nil {
		return
	}
	s.byBinding = nil
	for index := range s.allocations {
		s.allocations[index].key = residentBinding{}
	}
}

// StaticBytes returns unique immutable device storage.
func (s *ResidentSession) StaticBytes() uint64 {
	if s == nil {
		return uint64(tensor.FirstOffset)
	}
	return s.staticBytes
}

// Cleanup runs one release or close in the session device context, whatever any context says (device.Worker.Cleanup).
func (s *ResidentSession) Cleanup(operation func(*device.State) error) error {
	if s == nil || s.worker == nil || operation == nil {
		return errors.New("resident device operation is unavailable")
	}
	return s.worker.Cleanup(operation)
}

// Do runs one operation in the session device context.
func (s *ResidentSession) Do(ctx context.Context, operation func(*device.State) error) error {
	if s == nil || s.worker == nil || operation == nil {
		return errors.New("resident device operation is unavailable")
	}
	return s.worker.Do(ctx, operation)
}

func (p *ResidentProgram) bindDynamic(pointers []driver.DevicePtr) error {
	if p == nil || p.Inputs == nil || len(pointers) != len(p.dynamic) {
		return errors.New("resident dynamic inputs do not match compiled slots")
	}
	for index, pointer := range pointers {
		slot := p.dynamic[index]
		if !checked.Nonzero(pointer) || checked.Nonzero(p.Inputs.Pointers[slot]) {
			p.clearDynamic(index)
			return errors.New("resident dynamic input is invalid")
		}
		p.Inputs.Pointers[slot] = pointer
	}
	return nil
}

func (p *ResidentProgram) clearDynamic(count int) {
	for index := range min(count, len(p.dynamic)) {
		p.Inputs.Pointers[p.dynamic[index]] = driver.DevicePtr(tensor.FirstOffset)
	}
}

// Stats returns session allocation and execution evidence: accounting reads, which take no context (device.Worker),
// so a session is read alike after its request ended as during it.
func (s *ResidentSession) Stats() (ResidentStats, error) {
	if s == nil || s.worker == nil {
		return ResidentStats{}, errors.New("resident session is unavailable")
	}
	deviceStats, err := s.worker.MemoryStats()
	if err != nil {
		return ResidentStats{}, err
	}
	executionStats, err := s.worker.ExecutionStats()
	seen := map[*residentChunk]bool{}
	var held uint64
	for _, allocation := range s.allocations {
		if chunk := allocation.chunk; chunk != nil && chunk.live > 0 && !seen[chunk] {
			seen[chunk], held = true, held+chunk.bytes
		}
	}
	return ResidentStats{StaticBytes: s.staticBytes, HeldBytes: held, Device: deviceStats, Execution: executionStats}, err
}

// Close releases all resident resources through device.Worker.Cleanup.
func (s *ResidentSession) Close() error {
	if s == nil {
		return nil
	}
	var errs []error
	if s.executor != nil {
		errs = append(errs, s.executor.Close())
		s.executor = nil
	}
	if s.worker != nil && len(s.allocations) != 0 {
		errs = append(errs, s.worker.Cleanup(func(state *device.State) error {
			var freeErrors []error
			freed := map[*residentChunk]bool{}
			for index := range s.allocations {
				if chunk := s.allocations[index].chunk; chunk != nil && !freed[chunk] {
					freed[chunk] = true
					freeErrors = append(freeErrors, state.Driver.MemFree(chunk.pointer))
				}
				s.allocations[index] = residentAllocation{}
			}
			return errors.Join(freeErrors...)
		}))
	}
	if s.worker != nil {
		errs = append(errs, s.worker.Close())
		s.worker = nil
	}
	s.allocations = nil
	s.byBinding = nil
	s.keeper, s.kept = nil, nil
	s.staticBytes = uint64(tensor.FirstOffset)
	return errors.Join(errs...)
}
