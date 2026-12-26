package driver

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"overgo/internal/cuda/dynlib"
	"overgo/internal/devicebudget"
	"overgo/internal/devicelibraries"
	"overgo/internal/devicestats"
	"overgo/internal/envsetting"
	"overgo/internal/processcontrol"
)

const cudaDeviceNameBytes = 256

// MachineCommit is the machine's commit left and its limit, as processcontrol reads it (processcontrol.MachineCommit).
func MachineCommit() (Commit, error) {
	left, limit, err := processcontrol.MachineCommit()
	return Commit{Left: left, Limit: limit}, err
}

// processCurrentBytes and processPeakBytes are the device memory every
// Library of the process holds together and its high-water mark. Libraries
// that are resident together add up here, which no one Library's ledger
// sees: each is owned by its own worker.
var processCurrentBytes, processPeakBytes atomic.Uint64

var processUploads, processDownloads atomic.Uint64

// ProcessTransferBytes counts successful host transfers across workers,
// including copies made by sessions that have since closed.
func ProcessTransferBytes() (uploaded, downloaded uint64) {
	return processUploads.Load(), processDownloads.Load()
}

// stagePeakBytes is the high-water mark of processCurrentBytes since a part of
// a request last began or ended: each part reads the most it held without
// lowering the process's own peak, which an attempt is measured by.
var stagePeakBytes atomic.Uint64

// StagePeakBytes reports the most device memory the process has held at once
// since ResetStagePeakBytes.
func StagePeakBytes() uint64 { return stagePeakBytes.Load() }

// ResetStagePeakBytes lowers the stage high-water mark to what the process
// holds now.
func ResetStagePeakBytes() { stagePeakBytes.Store(processCurrentBytes.Load()) }

// raise lifts a high-water mark shared by every Library to current, unless
// another library raised it past current meanwhile: libraries share no lock.
func raise(peak *atomic.Uint64, current uint64) {
	for held := peak.Load(); current > held && !peak.CompareAndSwap(held, current); {
		held = peak.Load()
	}
}

// ProcessPeakBytes reports the most device memory the process has held at
// once across every Library, by the allocations it made through them.
func ProcessPeakBytes() uint64 { return processPeakBytes.Load() }

// ProcessCurrentBytes reports the device memory the process holds now across
// every Library.
func ProcessCurrentBytes() uint64 { return processCurrentBytes.Load() }

// Library: dynamically loaded CUDA Driver API library
type Library struct {
	dll           *dynlib.Library
	contextMu     sync.Mutex
	contextClaims map[Context]func() error

	allocationMu sync.Mutex
	freeTraces   map[DevicePtr]string
	allocations  map[DevicePtr]uint64
	// Only expert chunks need an allocation kind. A slot lent by another buffer remains charged to that buffer.
	expertSlots               map[DevicePtr]allocationKind
	expertBytes, fillingBytes uint64
	peakWithoutFillingExperts uint64
	hadFillingExperts         bool
	liveSizes                 map[uint64]uint64
	peakSizes                 map[uint64]uint64
	currentBytes              uint64
	peakBytes                 uint64
	peakAllocationBytes       uint64
	// pinned are the host bytes MemHostAlloc holds pinned, by the address it answered, and pinnedBytes their sum: a pin
	// that fails says what this process already holds (flash-next-load).
	pinned          map[uintptr]uint64
	pinnedBytes     uint64
	peakPinnedBytes uint64
	// reservation is the ordinary commit the library's allocations take their commit from (ReserveCommit).
	reservation commitReservation

	kernelLaunches         atomic.Uint64
	streamSynchronizations atomic.Uint64
	// streamWaits counts each stream's host waits apart (StreamSynchronizations), so a worker reports those on the
	// stream it computes on without its side streams' (replay-waits/own-waits).
	streamWaits             sync.Map
	contextSynchronizations atomic.Uint64
	hostToDeviceCopies      atomic.Uint64
	hostToDeviceBytes       atomic.Uint64
	deviceToHostCopies      atomic.Uint64
	deviceToHostBytes       atomic.Uint64
	deviceToDeviceCopies    atomic.Uint64
	deviceToDeviceBytes     atomic.Uint64
	deviceMemsets           atomic.Uint64
	deviceMemsetBytes       atomic.Uint64
	graphInstantiations     atomic.Uint64
	graphUpdates            atomic.Uint64
	graphLaunches           atomic.Uint64

	cuInit               *dynlib.Proc
	cuDriverGetVersion   *dynlib.Proc
	cuDeviceGetCount     *dynlib.Proc
	cuDeviceGet          *dynlib.Proc
	cuDeviceGetName      *dynlib.Proc
	cuDeviceGetUUID      *dynlib.Proc
	cuDeviceTotalMem     *dynlib.Proc
	cuDeviceGetAttribute *dynlib.Proc
	cuGetErrorName       *dynlib.Proc
	cuGetErrorString     *dynlib.Proc
	cuCtxCreate          *dynlib.Proc
	cuCtxGetDevice       *dynlib.Proc
	cuCtxDestroy         *dynlib.Proc
	cuCtxSetCurrent      *dynlib.Proc
	cuStreamCreate       *dynlib.Proc
	cuStreamDestroy      *dynlib.Proc
	cuStreamSynchronize  *dynlib.Proc
	cuStreamQuery        *dynlib.Proc
	cuStreamWaitEvent    *dynlib.Proc
	cuEventCreate        *dynlib.Proc
	cuEventDestroy       *dynlib.Proc
	cuEventRecord        *dynlib.Proc
	cuEventElapsedTime   *dynlib.Proc
	cuMemAlloc           *dynlib.Proc
	cuMemFree            *dynlib.Proc
	cuMemGetInfo         *dynlib.Proc
	cuMemGetAddressRange *dynlib.Proc
	cuMemcpyHtoD         *dynlib.Proc
	cuMemcpyHtoDAsync    *dynlib.Proc
	cuMemcpyDtoH         *dynlib.Proc
	cuMemcpyDtoHAsync    *dynlib.Proc
	cuMemcpyDtoD         *dynlib.Proc
	cuMemcpyDtoDAsync    *dynlib.Proc
	cuMemsetD32Async     *dynlib.Proc
	cuMemHostAlloc       *dynlib.Proc
	cuMemHostDevice      *dynlib.Proc
	cuMemFreeHost        *dynlib.Proc
	cuModuleLoadData     *dynlib.Proc
	cuModuleUnload       *dynlib.Proc
	cuModuleGetFunction  *dynlib.Proc
	cuFuncSetAttribute   *dynlib.Proc
	cuLaunchKernel       *dynlib.Proc
	cuStreamBeginCapture *dynlib.Proc
	cuStreamEndCapture   *dynlib.Proc
	cuGraphInstantiate   *dynlib.Proc
	cuGraphExecUpdate    *dynlib.Proc
	cuGraphLaunch        *dynlib.Proc
	cuGraphUpload        *dynlib.Proc
	cuGraphDestroy       *dynlib.Proc
	cuGraphExecDestroy   *dynlib.Proc
}

// Open: loads the CUDA driver library (libcuda.so.1) and resolves required entry points
func Open() (*Library, error) {
	var dll *dynlib.Library
	var err error
	for _, candidate := range devicelibraries.DriverCandidates() {
		dll, err = dynlib.Open(candidate)
		if err == nil {
			break
		}
	}
	if dll == nil {
		return nil, errors.New("load CUDA driver: " + err.Error())
	}

	lib := &Library{dll: dll}
	required := []struct {
		name string
		dst  **dynlib.Proc
	}{
		{"cuInit", &lib.cuInit},
		{"cuDriverGetVersion", &lib.cuDriverGetVersion},
		{"cuDeviceGetCount", &lib.cuDeviceGetCount},
		{"cuDeviceGet", &lib.cuDeviceGet},
		{"cuDeviceGetName", &lib.cuDeviceGetName},
		{"cuDeviceGetUuid_v2", &lib.cuDeviceGetUUID},
		{"cuDeviceTotalMem_v2", &lib.cuDeviceTotalMem},
		{"cuDeviceGetAttribute", &lib.cuDeviceGetAttribute},
		{"cuGetErrorName", &lib.cuGetErrorName},
		{"cuGetErrorString", &lib.cuGetErrorString},
		{"cuCtxCreate_v2", &lib.cuCtxCreate},
		{"cuCtxGetDevice", &lib.cuCtxGetDevice},
		{"cuCtxDestroy_v2", &lib.cuCtxDestroy},
		{"cuCtxSetCurrent", &lib.cuCtxSetCurrent},
		{"cuStreamCreate", &lib.cuStreamCreate},
		{"cuStreamDestroy_v2", &lib.cuStreamDestroy},
		{"cuStreamSynchronize", &lib.cuStreamSynchronize},
		{"cuStreamQuery", &lib.cuStreamQuery},
		{"cuStreamWaitEvent", &lib.cuStreamWaitEvent},
		{"cuEventCreate", &lib.cuEventCreate},
		{"cuEventDestroy_v2", &lib.cuEventDestroy},
		{"cuEventRecord", &lib.cuEventRecord},
		{"cuEventElapsedTime", &lib.cuEventElapsedTime},
		{"cuMemAlloc_v2", &lib.cuMemAlloc},
		{"cuMemFree_v2", &lib.cuMemFree},
		{"cuMemGetInfo_v2", &lib.cuMemGetInfo},
		{"cuMemGetAddressRange_v2", &lib.cuMemGetAddressRange},
		{"cuMemcpyHtoD_v2", &lib.cuMemcpyHtoD},
		{"cuMemcpyHtoDAsync_v2", &lib.cuMemcpyHtoDAsync},
		{"cuMemcpyDtoH_v2", &lib.cuMemcpyDtoH},
		{"cuMemcpyDtoHAsync_v2", &lib.cuMemcpyDtoHAsync},
		{"cuMemcpyDtoD_v2", &lib.cuMemcpyDtoD},
		{"cuMemcpyDtoDAsync_v2", &lib.cuMemcpyDtoDAsync},
		{"cuMemsetD32Async", &lib.cuMemsetD32Async},
		{"cuMemHostAlloc", &lib.cuMemHostAlloc},
		{"cuMemHostGetDevicePointer_v2", &lib.cuMemHostDevice},
		{"cuMemFreeHost", &lib.cuMemFreeHost},
		{"cuModuleLoadData", &lib.cuModuleLoadData},
		{"cuModuleUnload", &lib.cuModuleUnload},
		{"cuModuleGetFunction", &lib.cuModuleGetFunction},
		{"cuFuncSetAttribute", &lib.cuFuncSetAttribute},
		{"cuLaunchKernel", &lib.cuLaunchKernel},
		{"cuStreamBeginCapture", &lib.cuStreamBeginCapture},
		{"cuStreamEndCapture", &lib.cuStreamEndCapture},
		{"cuGraphInstantiateWithFlags", &lib.cuGraphInstantiate},
		{"cuGraphExecUpdate_v2", &lib.cuGraphExecUpdate},
		{"cuGraphLaunch", &lib.cuGraphLaunch},
		{"cuGraphUpload", &lib.cuGraphUpload},
		{"cuGraphDestroy", &lib.cuGraphDestroy},
		{"cuGraphExecDestroy", &lib.cuGraphExecDestroy},
	}

	for _, item := range required {
		proc, findErr := dll.Find(item.name)
		if findErr != nil {
			return nil, errors.Join(errors.New("resolve "+item.name+": "+findErr.Error()), dll.Close())
		}
		*item.dst = proc
	}

	return lib, nil
}

func (l *Library) StreamBeginCapture(stream Stream) error {
	return l.call(l.cuStreamBeginCapture, uintptr(stream), 0)
}

func (l *Library) StreamEndCapture(stream Stream) (Graph, error) {
	var graph Graph
	var pinned runtime.Pinner
	pinned.Pin(&graph)
	defer pinned.Unpin()
	result := l.cuStreamEndCapture.Call(uintptr(stream), uintptr(unsafe.Pointer(&graph)))
	return graph, l.result("cuStreamEndCapture", result)
}

func (l *Library) GraphInstantiate(graph Graph) (GraphExec, error) {
	var execution GraphExec
	var pinned runtime.Pinner
	pinned.Pin(&execution)
	defer pinned.Unpin()
	result := l.cuGraphInstantiate.Call(uintptr(unsafe.Pointer(&execution)), uintptr(graph), 0)
	err := l.result("cuGraphInstantiateWithFlags", result)
	if err == nil {
		l.graphInstantiations.Add(1)
	}
	return execution, err
}

// graphExecUpdateResultInfo mirrors CUgraphExecUpdateResultInfo: the
// out-parameter cuGraphExecUpdate_v2 writes. Passing anything smaller
// lets the driver write past the allocation -- the update writes two
// node handles beyond an 8-byte slot, scribbling zeros into adjacent
// Go heap on every successful update.
type graphExecUpdateResultInfo struct {
	result        uint32
	_             uint32
	errorNode     uintptr
	errorFromNode uintptr
}

func (l *Library) GraphExecUpdate(execution GraphExec, graph Graph) (bool, error) {
	var info graphExecUpdateResultInfo
	var pinned runtime.Pinner
	pinned.Pin(&info)
	defer pinned.Unpin()
	result := l.cuGraphExecUpdate.Call(
		uintptr(execution), uintptr(graph), uintptr(unsafe.Pointer(&info)),
	)
	err := l.result("cuGraphExecUpdate_v2", result)
	updated := err == nil && info.result == 0
	if updated {
		l.graphUpdates.Add(1)
	}
	return updated, err
}

func (l *Library) GraphLaunch(execution GraphExec, stream Stream) error {
	result := l.cuGraphLaunch.Call(uintptr(execution), uintptr(stream))
	err := l.result("cuGraphLaunch", result)
	if err == nil {
		l.graphLaunches.Add(1)
	}
	return err
}

// GraphUpload uploads an instantiated graph's work to the device on stream, so its first launch does not.
func (l *Library) GraphUpload(execution GraphExec, stream Stream) error {
	return l.call(l.cuGraphUpload, uintptr(execution), uintptr(stream))
}

func (l *Library) GraphDestroy(graph Graph) error {
	if graph == 0 {
		return nil
	}
	return l.call(l.cuGraphDestroy, uintptr(graph))
}

func (l *Library) GraphExecDestroy(execution GraphExec) error {
	if execution == 0 {
		return nil
	}
	return l.call(l.cuGraphExecDestroy, uintptr(execution))
}

// Close releases the process handle of libcuda.so.1
func (l *Library) Close() error {
	if l == nil {
		return nil
	}
	l.contextMu.Lock()
	defer l.contextMu.Unlock()
	if l.dll == nil {
		return nil
	}
	if len(l.contextClaims) != 0 {
		return errors.New("CUDA library still owns live contexts")
	}
	err := errors.Join(l.ReleaseCommit(0), l.dll.Close())
	l.dll = nil
	return err
}

// Init initializes CUDA driver. The driver itself reads CUDA_VISIBLE_DEVICES as it starts, which decides the device it
// gives first, so a device result depends on it though no code here uses it: read through envsetting.Result as the
// driver starts, it is counted in every identity that reaches the driver (internal/inferencesurface).
func (l *Library) Init() error {
	_ = envsetting.Result("CUDA_VISIBLE_DEVICES")
	return l.call(l.cuInit, 0)
}

// DriverVersion: returns highest CUDA version supported by driver
func (l *Library) DriverVersion() (Version, error) {
	version, err := l.int32Out(l.cuDriverGetVersion)
	return Version(version), err
}

// DeviceCount: returns number of CUDA devices visible to driver
func (l *Library) DeviceCount() (int, error) {
	count, err := l.int32Out(l.cuDeviceGetCount)
	return int(count), err
}

// Device: returns CUDA device handle for ordinal
func (l *Library) Device(ordinal int) (Device, error) {
	device, err := l.int32Out(l.cuDeviceGet, uintptr(ordinal))
	return Device(device), err
}

// DeviceInfo: returns properties used by Go runtime
func (l *Library) DeviceInfo(ordinal int) (DeviceInfo, error) {
	device, err := l.Device(ordinal)
	if err != nil {
		return DeviceInfo{}, err
	}

	nameBytes := make([]byte, cudaDeviceNameBytes)
	var pinned runtime.Pinner
	pinned.Pin(&nameBytes[0])
	defer pinned.Unpin()
	result := l.cuDeviceGetName.Call(
		uintptr(unsafe.Pointer(&nameBytes[0])),
		uintptr(len(nameBytes)),
		uintptr(device),
	)
	if err := l.result("cuDeviceGetName", result); err != nil {
		return DeviceInfo{}, err
	}

	var totalMemory uint64
	pinned.Pin(&totalMemory)
	result = l.cuDeviceTotalMem.Call(
		uintptr(unsafe.Pointer(&totalMemory)),
		uintptr(device),
	)
	if err := l.result("cuDeviceTotalMem_v2", result); err != nil {
		return DeviceInfo{}, err
	}

	major, err := l.deviceAttribute(device, attributeComputeCapabilityMajor)
	if err != nil {
		return DeviceInfo{}, err
	}
	minor, err := l.deviceAttribute(device, attributeComputeCapabilityMinor)
	if err != nil {
		return DeviceInfo{}, err
	}
	multiprocessors, err := l.deviceAttribute(device, attributeMultiprocessorCount)
	if err != nil {
		return DeviceInfo{}, err
	}
	uuid, err := l.DeviceUUID(device)
	if err != nil {
		return DeviceInfo{}, err
	}

	runtime.KeepAlive(nameBytes)
	budget, err := declaredBudget()
	if err != nil {
		return DeviceInfo{}, err
	}
	var budgetBytes uint64
	if _, bound := devicebudget.Bound(totalMemory, totalMemory, budget); bound < totalMemory {
		budgetBytes = bound
	}
	return DeviceInfo{
		Ordinal:                ordinal,
		UUID:                   uuid,
		Name:                   strings.TrimRight(string(nameBytes), "\x00"),
		TotalMemoryBytes:       totalMemory,
		BudgetBytes:            budgetBytes,
		ComputeCapabilityMajor: major,
		ComputeCapabilityMinor: minor,
		MultiprocessorCount:    multiprocessors,
	}, nil
}

// ContextCreate creates CUDA context for device; calling goroutine
// must remain locked to its OS thread while it uses context. The context
// is created in the card's one turn, which every user of the card queues
// for (card-turn): a process holds the turn while any context of its
// lives, and one waiting for it says which process holds it and for what.
// No caller context ends the wait: every holder is a process whose turn
// the system hands on when it ends.
func (l *Library) ContextCreate(device Device, flags uint32) (Context, error) {
	if err := hostTestReach(); err != nil {
		return 0, err
	}
	var created Context
	var total uint64
	var card devicelibraries.Card
	uuid, err := func() (string, error) {
		l.contextMu.Lock()
		defer l.contextMu.Unlock()
		if l.dll == nil {
			return "", errors.New("CUDA library is closed")
		}
		// The card's size is what a claim is counted in parts of, where the card is shared (processcontrol.TakeCard);
		// a size that cannot be read is none, and the card is taken alone.
		var sized runtime.Pinner
		sized.Pin(&total)
		defer sized.Unpin()
		if result := l.cuDeviceTotalMem.Call(uintptr(unsafe.Pointer(&total)), uintptr(device)); result != 0 {
			total = 0
		}
		var err error
		if card, err = l.Card(device); err != nil {
			return "", err
		}
		return l.DeviceUUID(device)
	}()
	if err != nil {
		return 0, err
	}
	// The wait for the turn holds no lock of the library's.
	release, err := processcontrol.TakeCard(CardTurn(uuid), total, processcontrol.CommandPurpose(), os.Stderr)
	if err != nil {
		return 0, err
	}
	l.contextMu.Lock()
	defer l.contextMu.Unlock()
	if l.dll == nil {
		return 0, errors.Join(errors.New("CUDA library is closed"), release())
	}
	var pinned runtime.Pinner
	pinned.Pin(&created)
	defer pinned.Unpin()
	err = processcontrol.ResourceTransaction(uuid, func() error {
		return l.call(l.cuCtxCreate, uintptr(unsafe.Pointer(&created)), uintptr(flags), uintptr(device))
	})
	if err != nil {
		return 0, errors.Join(err, release())
	}
	if l.contextClaims == nil {
		l.contextClaims = make(map[Context]func() error)
	}
	l.contextClaims[created] = release
	devicelibraries.RanOn(card)
	return created, nil
}

// Card is device as the process's device work runs on it (devicelibraries.Card): the driver, read from its own report,
// the CUDA version this driver library serves, and the card's compute capability and multiprocessor count. It needs no
// context: ContextCreate records the card it reads here (devicelibraries.RanOn), and a run named before its card loads
// names the same reading (cublas.CardLibraries).
func (l *Library) Card(device Device) (devicelibraries.Card, error) {
	version, err := l.DriverVersion()
	if err != nil {
		return devicelibraries.Card{}, err
	}
	major, minor, err := l.ComputeCapability(device)
	if err != nil {
		return devicelibraries.Card{}, err
	}
	processors, err := l.deviceAttribute(device, attributeMultiprocessorCount)
	if err != nil {
		return devicelibraries.Card{}, err
	}
	return devicelibraries.Card{Driver: devicelibraries.DriverReport(), CUDA: int(version), Major: major, Minor: minor, Processors: processors}, nil
}

// ContextDestroy destroys CUDA context
func (l *Library) ContextDestroy(context Context) error {
	l.contextMu.Lock()
	release, found := l.contextClaims[context]
	if !found {
		l.contextMu.Unlock()
		return errors.New("CUDA context is not owned by this library")
	}
	result := l.cuCtxDestroy.Call(uintptr(context))
	if err := l.result("cuCtxDestroy_v2", result); err != nil {
		l.contextMu.Unlock()
		return err
	}
	delete(l.contextClaims, context)
	l.contextMu.Unlock()
	l.forgetAllocations()
	return release()
}

// forgetAllocations empties the ledger of what the library still held when
// its context was destroyed, which freed it on the device: the live totals,
// the library's and the process's, fall by it, and the high-water marks stay.
func (l *Library) forgetAllocations() {
	l.allocationMu.Lock()
	processCurrentBytes.Add(-l.currentBytes)
	l.currentBytes, l.expertBytes, l.fillingBytes = 0, 0, 0
	clear(l.expertSlots)
	clear(l.allocations)
	clear(l.liveSizes)
	l.allocationMu.Unlock()
}

// ContextSetCurrent makes context current on calling OS thread
func (l *Library) ContextSetCurrent(context Context) error {
	return l.call(l.cuCtxSetCurrent, uintptr(context))
}

// StreamCreate creates stream in current context
func (l *Library) StreamCreate(flags uint32) (Stream, error) {
	var stream Stream
	var pinned runtime.Pinner
	pinned.Pin(&stream)
	defer pinned.Unpin()
	result := l.cuStreamCreate.Call(
		uintptr(unsafe.Pointer(&stream)),
		uintptr(flags),
	)
	if err := l.result("cuStreamCreate", result); err != nil {
		return 0, err
	}
	return stream, nil
}

// StreamDestroy destroys stream
func (l *Library) StreamDestroy(stream Stream) error {
	// A later stream may take the handle: it starts its count afresh.
	l.streamWaits.Delete(stream)
	return l.call(l.cuStreamDestroy, uintptr(stream))
}

// streamNotReady is cuStreamQuery's answer for a stream still working.
const streamNotReady = 600

// StreamQuery submits the work queued on stream to the device and reports
// whether all of it has completed; a stream still working is no error. Under
// Windows' display driver model queued work can wait unsubmitted in the
// driver's buffer, so work another stream waits on starts late unless its
// stream is queried.
func (l *Library) StreamQuery(stream Stream) (bool, error) {
	result := l.cuStreamQuery.Call(uintptr(stream))
	if result == streamNotReady {
		return false, nil
	}
	return true, l.result("cuStreamQuery", result)
}

// StreamSynchronize waits for preceding work in stream
func (l *Library) StreamSynchronize(stream Stream) error {
	result := l.cuStreamSynchronize.Call(uintptr(stream))
	if err := l.result("cuStreamSynchronize", result); err != nil {
		return err
	}
	l.streamSynchronizations.Add(1)
	counter, _ := l.streamWaits.LoadOrStore(stream, new(atomic.Uint64))
	counter.(*atomic.Uint64).Add(1)
	return nil
}

// StreamSynchronizations is how many times the host has waited for stream.
func (l *Library) StreamSynchronizations(stream Stream) uint64 {
	if counter, counted := l.streamWaits.Load(stream); counted {
		return counter.(*atomic.Uint64).Load()
	}
	return 0
}

// StreamWait makes the work waiter takes from now on wait for the work
// signaler holds now, without the host waiting: an event records signaler's
// point, waiter waits for that record, and the event goes once both are queued.
func (l *Library) StreamWait(waiter, signaler Stream) error {
	var event uintptr
	result := l.cuEventCreate.Call(uintptr(unsafe.Pointer(&event)), eventDisableTiming)
	if err := l.result("cuEventCreate", result); err != nil {
		return err
	}
	return errors.Join(l.call(l.cuEventRecord, event, uintptr(signaler)), l.call(l.cuStreamWaitEvent, uintptr(waiter), event, 0), l.call(l.cuEventDestroy, event))
}

// RecordEvent marks the work stream holds now, for one WaitEvent to order another stream after it.
func (l *Library) RecordEvent(stream Stream) (Event, error) {
	var event uintptr
	result := l.cuEventCreate.Call(uintptr(unsafe.Pointer(&event)), eventDisableTiming)
	if err := l.result("cuEventCreate", result); err != nil {
		return 0, err
	}
	if err := l.call(l.cuEventRecord, event, uintptr(stream)); err != nil {
		return 0, errors.Join(err, l.call(l.cuEventDestroy, event))
	}
	return Event(event), nil
}

// WaitEvent makes the work waiter takes from now on wait for the mark RecordEvent made, and releases the mark.
func (l *Library) WaitEvent(waiter Stream, event Event) error {
	return errors.Join(l.call(l.cuStreamWaitEvent, uintptr(waiter), uintptr(event), 0), l.ReleaseEvent(event))
}

// TimingEvent marks the work stream holds now with an event that keeps the time its work reached it, for
// EventMilliseconds to read once the stream has passed it; ReleaseEvent releases it.
func (l *Library) TimingEvent(stream Stream) (Event, error) {
	var event uintptr
	if err := l.result("cuEventCreate", l.cuEventCreate.Call(uintptr(unsafe.Pointer(&event)), 0)); err != nil {
		return 0, err
	}
	if err := l.call(l.cuEventRecord, event, uintptr(stream)); err != nil {
		return 0, errors.Join(err, l.call(l.cuEventDestroy, event))
	}
	return Event(event), nil
}

// EventMilliseconds is the device time between two timing events (TimingEvent) the stream has passed.
func (l *Library) EventMilliseconds(start, end Event) (float32, error) {
	var milliseconds float32
	err := l.call(l.cuEventElapsedTime, uintptr(unsafe.Pointer(&milliseconds)), uintptr(start), uintptr(end))
	return milliseconds, err
}

// ReleaseEvent releases a mark RecordEvent made that no stream will wait for.
func (l *Library) ReleaseEvent(event Event) error {
	return l.call(l.cuEventDestroy, uintptr(event))
}

type allocationKind uint8

const (
	ordinary allocationKind = iota
	fixedExperts
	fillingExperts
)

// MemAlloc allocates bytes in the current CUDA context.
func (l *Library) MemAlloc(bytes uint64) (DevicePtr, error) {
	return l.memAlloc(bytes, ordinary)
}

// MemAllocExperts allocates expert slots, identifying those sized to fill spare memory before the ledger sees them.
func (l *Library) MemAllocExperts(bytes uint64, filling bool) (DevicePtr, error) {
	if filling {
		return l.memAlloc(bytes, fillingExperts)
	}
	return l.memAlloc(bytes, fixedExperts)
}

func (l *Library) memAlloc(bytes uint64, kind allocationKind) (DevicePtr, error) {
	if bytes == 0 {
		return 0, errors.New("cuMemAlloc_v2: allocation size is zero")
	}
	var pointer DevicePtr
	var device Device
	var pinned runtime.Pinner
	pinned.Pin(&pointer)
	pinned.Pin(&device)
	defer pinned.Unpin()
	result := l.cuCtxGetDevice.Call(uintptr(unsafe.Pointer(&device)))
	if err := l.result("cuCtxGetDevice", result); err != nil {
		return 0, err
	}
	uuid, err := l.DeviceUUID(device)
	if err != nil {
		return 0, err
	}
	err = processcontrol.ResourceTransaction(uuid, func() error {
		free, _, err := l.MemInfo()
		if err != nil {
			return err
		}
		if bytes > free {
			// Under a share the memory may be another run's, which the share's holder reads (processcontrol.CardRefused).
			return errors.Join(&ResultError{Operation: "physical GPU memory admission", Code: cudaErrorOutOfMemory,
				Name: "insufficient device capacity", Message: fmt.Sprintf("requested %d bytes; available %d", bytes, free)},
				processcontrol.NoteCardRefusal(CardTurn(uuid)))
		}
		// A process that shares the card holds its memory in parts of the card, and takes more only of those that are
		// free (processcontrol.HoldCardMemory): past them the allocation is out of memory, as on a card that is full.
		if err := processcontrol.HoldCardMemory(CardTurn(uuid), processCurrentBytes.Load()+bytes); errors.Is(err, processcontrol.ErrCardShare) {
			return &ResultError{Operation: "shared GPU memory admission", Code: cudaErrorOutOfMemory,
				Name: "insufficient share of the device", Message: fmt.Sprintf("requested %d bytes; %v", bytes, err)}
		} else if err != nil {
			return err
		}
		// Windows charges a card allocation to the machine's commit as it does a pinned one.
		l.handOver(bytes)
		result := l.cuMemAlloc.Call(uintptr(unsafe.Pointer(&pointer)), uintptr(bytes))
		if err := l.result("cuMemAlloc_v2", result); err != nil {
			return err
		}
		l.accountAllocation(pointer, bytes, kind)
		return nil
	})
	if err != nil {
		return 0, err
	}
	return pointer, nil
}

// MemInfo: returns free and total device memory of the current context
// (cuMemGetInfo_v2) -- driver-reported bytes, the basis for measured resident
// capacity and real peak sampling (never a synthetic accounting sum).
//   - under a declared device budget (devicebudget.Environment), as a card of the budget's size reports them: every
//     placement, residency and admission decision, and MemAlloc's own admission, reads its capacity here, so each sees
//     the smaller card with no limiter of its own (card-budgets/declared-budget)
func (l *Library) MemInfo() (free, total uint64, err error) {
	free, total, err = l.deviceMemInfo()
	if err != nil {
		return 0, 0, err
	}
	budget, err := declaredBudget()
	if err != nil {
		return 0, 0, err
	}
	free, total = devicebudget.Bound(free, total, budget)
	return free, total, nil
}

// declaredBudget is the process's declared device budget, read once: the environment a process starts with.
var declaredBudget = sync.OnceValues(devicebudget.Declared)

// deviceMemInfo is free and total device memory as the card reports them.
func (l *Library) deviceMemInfo() (free, total uint64, err error) {
	var f, t uint64
	var pinned runtime.Pinner
	pinned.Pin(&f)
	pinned.Pin(&t)
	defer pinned.Unpin()
	result := l.cuMemGetInfo.Call(
		uintptr(unsafe.Pointer(&f)),
		uintptr(unsafe.Pointer(&t)),
	)
	if e := l.result("cuMemGetInfo_v2", result); e != nil {
		return 0, 0, e
	}
	return f, t, nil
}

// MemFree: frees device allocation
func (l *Library) MemFree(pointer DevicePtr) error {
	if pointer == 0 {
		return nil
	}
	if envsetting.Neutral("OVERGO_LEDGER_TRACE", "prints the device ledger's trace") == "1" {
		l.allocationMu.Lock()
		_, live := l.allocations[pointer]
		l.allocationMu.Unlock()
		if l.freeTraces == nil {
			l.freeTraces = map[DevicePtr]string{}
		}
		l.freeTraces[pointer] = fmt.Sprintf("live=%v\n%s", live, debug.Stack())
	}
	result := l.cuMemFree.Call(uintptr(pointer))
	if err := l.result("cuMemFree_v2", result); err != nil {
		return err
	}
	l.accountFree(pointer)
	return nil
}

// accountFree removes one allocation from the ledger, lowering the live
// total; the peak, its crossing size, and its ledger snapshot are
// high-water marks and stay.
func (l *Library) accountFree(pointer DevicePtr) {
	l.allocationMu.Lock()
	if bytes, ok := l.allocations[pointer]; ok {
		delete(l.allocations, pointer)
		if kind, expert := l.expertSlots[pointer]; expert {
			delete(l.expertSlots, pointer)
			l.expertBytes -= bytes
			if kind == fillingExperts {
				l.fillingBytes -= bytes
			}
		}
		l.currentBytes -= bytes
		processCurrentBytes.Add(-bytes)
		if l.liveSizes[bytes] <= 1 {
			delete(l.liveSizes, bytes)
		} else {
			l.liveSizes[bytes]--
		}
	}
	l.allocationMu.Unlock()
}

// accountAllocation records one allocation in the ledger and raises the
// peak, capturing the size of the allocation that set a new high-water
// and a snapshot of the live size histogram at that crossing, so a
// peak-over-budget finding is diagnosed from evidence: one oversized
// class names a buffer; many small classes are genuinely diffuse.
func (l *Library) accountAllocation(pointer DevicePtr, bytes uint64, kind allocationKind) {
	l.allocationMu.Lock()
	if l.allocations == nil {
		l.allocations = make(map[DevicePtr]uint64)
		l.liveSizes = make(map[uint64]uint64)
	}
	l.allocations[pointer] = bytes
	l.currentBytes += bytes
	if kind != ordinary {
		if l.expertSlots == nil {
			l.expertSlots = make(map[DevicePtr]allocationKind)
		}
		l.expertSlots[pointer] = kind
		l.expertBytes += bytes
		if kind == fillingExperts {
			l.hadFillingExperts = true
			l.fillingBytes += bytes
		}
	}
	// The two peaks may occur at different allocations, including before the first expert was placed.
	l.peakWithoutFillingExperts = max(l.peakWithoutFillingExperts, l.currentBytes-l.fillingBytes)
	l.liveSizes[bytes]++
	if l.currentBytes > l.peakBytes {
		l.peakBytes = l.currentBytes
		l.peakAllocationBytes = bytes
		l.peakSizes = make(map[uint64]uint64, len(l.liveSizes))
		maps.Copy(l.peakSizes, l.liveSizes)
	}
	// The process's total moves with the library's own, under its lock, so
	// it is always the sum of what the libraries hold.
	current := processCurrentBytes.Add(bytes)
	raise(&processPeakBytes, current)
	raise(&stagePeakBytes, current)
	l.allocationMu.Unlock()
}

// ResetPeakBytes lowers the tracked allocation high-water to the current live
// bytes, so a caller can measure the peak of one bounded phase (e.g. one training
// step) rather than the library-lifetime high-water. It returns the ledger of the
// phase it ends, read under the same lock, so no allocation falls between the two.
func (l *Library) ResetPeakBytes() devicestats.MemoryStats {
	if l == nil {
		return devicestats.MemoryStats{}
	}
	l.allocationMu.Lock()
	defer l.allocationMu.Unlock()
	ended := l.memoryStatsLocked()
	l.peakBytes = l.currentBytes
	l.peakWithoutFillingExperts = l.currentBytes - l.fillingBytes
	l.hadFillingExperts = l.fillingBytes != 0
	l.peakAllocationBytes = 0
	l.peakSizes = nil
	return ended
}

func (l *Library) MemoryStats() devicestats.MemoryStats {
	if l == nil {
		return devicestats.MemoryStats{}
	}
	l.allocationMu.Lock()
	defer l.allocationMu.Unlock()
	return l.memoryStatsLocked()
}

// memoryStatsLocked is MemoryStats with allocationMu held.
func (l *Library) memoryStatsLocked() devicestats.MemoryStats {
	var largest uint64
	for _, bytes := range l.allocations {
		largest = max(largest, bytes)
	}
	ledger := make([]devicestats.AllocationSizeClass, 0, len(l.peakSizes))
	for size, count := range l.peakSizes {
		ledger = append(ledger, devicestats.AllocationSizeClass{Bytes: size, Count: count})
	}
	slices.SortFunc(ledger, func(left, right devicestats.AllocationSizeClass) int {
		return cmp.Or(cmp.Compare(right.Bytes*right.Count, left.Bytes*left.Count), cmp.Compare(right.Bytes, left.Bytes))
	})
	var workingPeak uint64
	if l.hadFillingExperts {
		workingPeak = l.peakWithoutFillingExperts
	}
	return devicestats.MemoryStats{
		ExpertBytes: l.expertBytes, PeakWithoutFillingExperts: workingPeak,
		CurrentBytes:        l.currentBytes,
		PeakBytes:           l.peakBytes,
		Allocations:         uint64(len(l.allocations)),
		PeakAllocationBytes: l.peakAllocationBytes,
		LargestLiveBytes:    largest,
		PeakLedger:          ledger,
		PinnedHostBytes:     l.pinnedBytes,
		PeakPinnedHostBytes: l.peakPinnedBytes,
	}
}

func (l *Library) ExecutionStats() devicestats.ExecutionStats {
	if l == nil {
		return devicestats.ExecutionStats{}
	}
	return devicestats.ExecutionStats{
		KernelLaunches:          l.kernelLaunches.Load(),
		StreamSynchronizations:  l.streamSynchronizations.Load(),
		ContextSynchronizations: l.contextSynchronizations.Load(),
		HostToDeviceCopies:      l.hostToDeviceCopies.Load(),
		HostToDeviceBytes:       l.hostToDeviceBytes.Load(),
		DeviceToHostCopies:      l.deviceToHostCopies.Load(),
		DeviceToHostBytes:       l.deviceToHostBytes.Load(),
		DeviceToDeviceCopies:    l.deviceToDeviceCopies.Load(),
		DeviceToDeviceBytes:     l.deviceToDeviceBytes.Load(),
		DeviceMemsets:           l.deviceMemsets.Load(),
		DeviceMemsetBytes:       l.deviceMemsetBytes.Load(),
		GraphInstantiations:     l.graphInstantiations.Load(),
		GraphUpdates:            l.graphUpdates.Load(),
		GraphLaunches:           l.graphLaunches.Load(),
	}
}

// MemcpyHtoD: copies host byte slice into device memory
func (l *Library) MemcpyHtoD(destination DevicePtr, source []byte) error {
	return l.memcpyHtoD(l.cuMemcpyHtoD, destination, source)
}

// MemcpyHtoDAsync queues the copy on stream and returns before it runs, so source stays unchanged
// until the stream passes it; from MemHostAlloc's pinned memory it runs beside kernels on other streams.
func (l *Library) MemcpyHtoDAsync(destination DevicePtr, source []byte, stream Stream) error {
	return l.memcpyHtoD(l.cuMemcpyHtoDAsync, destination, source, uintptr(stream))
}

// memcpyHtoD copies source into destination through proc, given an asynchronous copy's stream.
func (l *Library) memcpyHtoD(proc *dynlib.Proc, destination DevicePtr, source []byte, stream ...uintptr) error {
	if len(source) == 0 {
		return nil
	}
	if !l.ownsDeviceRange(destination, uint64(len(source))) {
		if trace, ok := l.freeTraces[destination]; ok {
			return fmt.Errorf("%s: destination range is not allocated; pointer %#x last freed (%s)", proc.Name, destination, trace)
		}
		l.allocationMu.Lock()
		live := len(l.allocations)
		l.allocationMu.Unlock()
		return fmt.Errorf("%s: destination range is not allocated; pointer=%#x bytes=%d live_allocations=%d never_freed_here", proc.Name, destination, len(source), live)
	}
	var pinned runtime.Pinner
	pinned.Pin(&source[0])
	defer pinned.Unpin()
	result := proc.Call(append([]uintptr{uintptr(destination), uintptr(unsafe.Pointer(&source[0])), uintptr(len(source))}, stream...)...)
	runtime.KeepAlive(source)
	if err := l.result(proc.Name, result); err != nil {
		return err
	}
	l.hostToDeviceCopies.Add(1)
	l.hostToDeviceBytes.Add(uint64(len(source)))
	processUploads.Add(uint64(len(source)))
	return nil
}

// MemcpyDtoH: copies device memory into host byte slice
func (l *Library) MemcpyDtoH(destination []byte, source DevicePtr) error {
	return l.memcpyDtoH(l.cuMemcpyDtoH, destination, source)
}

// MemcpyDtoHAsync queues a copy of device memory into pinned host memory on
// stream; the bytes are the device's once the stream reaches the copy.
func (l *Library) MemcpyDtoHAsync(destination []byte, source DevicePtr, stream Stream) error {
	return l.memcpyDtoH(l.cuMemcpyDtoHAsync, destination, source, uintptr(stream))
}

// memcpyDtoH copies source into destination through proc, given an asynchronous copy's stream.
func (l *Library) memcpyDtoH(proc *dynlib.Proc, destination []byte, source DevicePtr, stream ...uintptr) error {
	if len(destination) == 0 {
		return nil
	}
	if !l.ownsDeviceRange(source, uint64(len(destination))) {
		return fmt.Errorf("%s: source range is not allocated", proc.Name)
	}
	var pinned runtime.Pinner
	pinned.Pin(&destination[0])
	defer pinned.Unpin()
	result := proc.Call(append([]uintptr{uintptr(unsafe.Pointer(&destination[0])), uintptr(source), uintptr(len(destination))}, stream...)...)
	runtime.KeepAlive(destination)
	if err := l.result(proc.Name, result); err != nil {
		return err
	}
	l.deviceToHostCopies.Add(1)
	l.deviceToHostBytes.Add(uint64(len(destination)))
	processDownloads.Add(uint64(len(destination)))
	return nil
}

// MemcpyDtoD: copies bytes between two allocations in current CUDA
// context; Source and destination ranges must not overlap
func (l *Library) MemcpyDtoD(
	destination, source DevicePtr,
	bytes uint64,
) error {
	if bytes == 0 {
		return nil
	}
	if !l.ownsDeviceRange(destination, bytes) || !l.ownsDeviceRange(source, bytes) {
		return errors.New("cuMemcpyDtoD_v2: source or destination range is not allocated")
	}
	result := l.cuMemcpyDtoD.Call(
		uintptr(destination),
		uintptr(source),
		uintptr(bytes),
	)
	if err := l.result("cuMemcpyDtoD_v2", result); err != nil {
		return err
	}
	l.deviceToDeviceCopies.Add(1)
	l.deviceToDeviceBytes.Add(bytes)
	return nil
}

// MemcpyDtoDAsync enqueues a copy of bytes between two device addresses on stream: under capture, a memcpy node.
func (l *Library) MemcpyDtoDAsync(destination, source DevicePtr, bytes uint64, stream Stream) error {
	if bytes == 0 {
		return nil
	}
	result := l.cuMemcpyDtoDAsync.Call(uintptr(destination), uintptr(source), uintptr(bytes), uintptr(stream))
	if err := l.result("cuMemcpyDtoDAsync_v2", result); err != nil {
		return err
	}
	l.deviceToDeviceCopies.Add(1)
	l.deviceToDeviceBytes.Add(bytes)
	return nil
}

// MemsetD32Async: enqueues 32-bit device fill in stream
func (l *Library) MemsetD32Async(
	destination DevicePtr,
	value uint32,
	count uint64,
	stream Stream,
) error {
	if count == 0 {
		return nil
	}
	if count > ^uint64(0)/4 || !l.ownsDeviceRange(destination, count*4) {
		return errors.New("cuMemsetD32Async: destination range is not allocated")
	}
	result := l.cuMemsetD32Async.Call(
		uintptr(destination),
		uintptr(value),
		uintptr(count),
		uintptr(stream),
	)
	if err := l.result("cuMemsetD32Async", result); err != nil {
		return err
	}
	l.deviceMemsets.Add(1)
	l.deviceMemsetBytes.Add(count * 4)
	return nil
}

// cuMemHostAlloc flags of the CUDA Driver API: PORTABLE pins the pages for
// every context, DEVICEMAP maps them into the device's address space.
const (
	hostAllocPortable  = 0x01
	hostAllocDeviceMap = 0x02
)

// eventDisableTiming is cuEventCreate's CU_EVENT_DISABLE_TIMING: an event that only orders work records faster.
const eventDisableTiming = 0x02

// MemHostAlloc pins bytes of host memory and maps them into the device: the
// host fills the returned slice and kernels read the returned address over
// the bus. The pages stay pinned until MemFreeHost.
func (l *Library) MemHostAlloc(bytes uint64) ([]byte, DevicePtr, error) {
	if bytes == 0 || bytes > math.MaxInt {
		return nil, 0, errors.New("cuMemHostAlloc: allocation size is invalid")
	}
	var host unsafe.Pointer
	var pointer DevicePtr
	var pinned runtime.Pinner
	pinned.Pin(&host)
	pinned.Pin(&pointer)
	defer pinned.Unpin()
	l.handOver(bytes)
	result := l.cuMemHostAlloc.Call(uintptr(unsafe.Pointer(&host)), uintptr(bytes), hostAllocPortable|hostAllocDeviceMap)
	if err := l.result("cuMemHostAlloc", result); err != nil {
		commit, commitErr := MachineCommit()
		l.allocationMu.Lock()
		pinnedBytes, cardBytes := l.pinnedBytes, l.currentBytes
		l.allocationMu.Unlock()
		return nil, 0, errors.Join(fmt.Errorf("pinning %d bytes of host memory, with %d pinned and %d on the card by this library already, "+
			"the machine at %s: %w", bytes, pinnedBytes, cardBytes, commit, err), commitErr)
	}
	result = l.cuMemHostDevice.Call(uintptr(unsafe.Pointer(&pointer)), uintptr(host), 0)
	if err := l.result("cuMemHostGetDevicePointer_v2", result); err != nil {
		freed := l.cuMemFreeHost.Call(uintptr(host))
		return nil, 0, errors.Join(err, l.result("cuMemFreeHost", freed))
	}
	l.allocationMu.Lock()
	if l.pinned == nil {
		l.pinned = map[uintptr]uint64{}
	}
	l.pinned[uintptr(host)] = bytes
	l.pinnedBytes += bytes
	l.peakPinnedBytes = max(l.peakPinnedBytes, l.pinnedBytes)
	l.allocationMu.Unlock()
	return unsafe.Slice((*byte)(host), bytes), pointer, nil
}

// MemFreeHost releases host memory MemHostAlloc returned, after the device
// has finished reading it.
func (l *Library) MemFreeHost(data []byte) error {
	if len(data) == 0 {
		return nil
	}
	address := uintptr(unsafe.Pointer(&data[0]))
	if err := l.call(l.cuMemFreeHost, address); err != nil {
		return err
	}
	l.allocationMu.Lock()
	l.pinnedBytes -= l.pinned[address]
	delete(l.pinned, address)
	l.allocationMu.Unlock()
	return nil
}

func (l *Library) ownsDeviceRange(pointer DevicePtr, bytes uint64) bool {
	if l == nil || pointer == 0 || bytes == 0 {
		return false
	}
	l.allocationMu.Lock()
	capacity, found := l.allocations[pointer]
	l.allocationMu.Unlock()
	if found {
		return bytes <= capacity
	}
	if l.cuMemGetAddressRange != nil {
		// The driver names the allocation a pointer lies in, so an interior
		// pointer is checked against that one allocation of the ledger.
		var base DevicePtr
		var size uint64
		var pinned runtime.Pinner
		pinned.Pin(&base)
		pinned.Pin(&size)
		result := l.cuMemGetAddressRange.Call(uintptr(unsafe.Pointer(&base)), uintptr(unsafe.Pointer(&size)), uintptr(pointer))
		pinned.Unpin()
		if result != 0 {
			return false
		}
		l.allocationMu.Lock()
		capacity, found = l.allocations[base]
		l.allocationMu.Unlock()
		offset := uint64(pointer - base)
		return found && offset <= capacity && bytes <= capacity-offset
	}
	l.allocationMu.Lock()
	defer l.allocationMu.Unlock()
	for base, capacity := range l.allocations {
		if pointer < base {
			continue
		}
		offset := uint64(pointer - base)
		if offset <= capacity && bytes <= capacity-offset {
			return true
		}
	}
	return false
}

// ModuleLoadData: loads PTX or CUDA binary module from memory
func (l *Library) ModuleLoadData(image []byte) (Module, error) {
	if len(image) == 0 {
		return 0, errors.New("cuModuleLoadData: empty module image")
	}
	data := image
	if image[len(image)-1] != 0 {
		data = make([]byte, len(image)+1)
		copy(data, image)
	}
	var module Module
	var pinned runtime.Pinner
	pinned.Pin(&module)
	pinned.Pin(&data[0])
	defer pinned.Unpin()
	result := l.cuModuleLoadData.Call(
		uintptr(unsafe.Pointer(&module)),
		uintptr(unsafe.Pointer(&data[0])),
	)
	runtime.KeepAlive(data)
	if err := l.result("cuModuleLoadData", result); err != nil {
		return 0, err
	}
	return module, nil
}

// ModuleUnload: unloads CUDA module
func (l *Library) ModuleUnload(module Module) error {
	if module == 0 {
		return nil
	}
	return l.call(l.cuModuleUnload, uintptr(module))
}

// ModuleFunction: resolves kernel function by name
func (l *Library) ModuleFunction(module Module, name string) (Function, error) {
	if strings.IndexByte(name, 0) >= 0 {
		return 0, errors.New("cuModuleGetFunction: function name contains NUL")
	}
	nameBytes := append([]byte(name), 0)
	var function Function
	var pinned runtime.Pinner
	pinned.Pin(&function)
	pinned.Pin(&nameBytes[0])
	defer pinned.Unpin()
	result := l.cuModuleGetFunction.Call(
		uintptr(unsafe.Pointer(&function)),
		uintptr(module),
		uintptr(unsafe.Pointer(&nameBytes[0])),
	)
	runtime.KeepAlive(nameBytes)
	if err := l.result("cuModuleGetFunction", result); err != nil {
		return 0, err
	}
	return function, nil
}

// funcAttributeMaxDynamicSharedBytes: CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
const funcAttributeMaxDynamicSharedBytes = 8

// FuncSetMaxDynamicShared: opts a kernel into dynamic shared memory above
// the 48KB default (sm_89 permits up to 99KB per block).
func (l *Library) FuncSetMaxDynamicShared(function Function, bytes uint32) error {
	result := l.cuFuncSetAttribute.Call(
		uintptr(function),
		uintptr(funcAttributeMaxDynamicSharedBytes),
		uintptr(bytes),
	)
	return l.result("cuFuncSetAttribute", result)
}

// funcAttributePreferredSharedCarveout: CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT.
const funcAttributePreferredSharedCarveout = 9

// FuncSetPreferredSharedCarveout sets the share of the L1/shared split, in percent, a kernel prefers for shared memory.
func (l *Library) FuncSetPreferredSharedCarveout(function Function, percent uint32) error {
	result := l.cuFuncSetAttribute.Call(
		uintptr(function),
		uintptr(funcAttributePreferredSharedCarveout),
		uintptr(percent),
	)
	return l.result("cuFuncSetAttribute", result)
}

// LaunchKernel: launches CUDA kernel; Each argument must point to storage
// containing one kernel parameter value and must stay live until this method
// returns
func (l *Library) LaunchKernel(
	function Function,
	grid Dim3,
	block Dim3,
	sharedMemoryBytes uint32,
	stream Stream,
	arguments []unsafe.Pointer,
) error {
	if grid.X == 0 || grid.Y == 0 || grid.Z == 0 {
		return errors.New("cuLaunchKernel: grid dimensions must be nonzero")
	}
	if block.X == 0 || block.Y == 0 || block.Z == 0 {
		return errors.New("cuLaunchKernel: block dimensions must be nonzero")
	}
	var argumentPointer uintptr
	var pinned runtime.Pinner
	if len(arguments) > 0 {
		pinned.Pin(&arguments[0])
		defer pinned.Unpin()
		for _, argument := range arguments {
			if argument == nil {
				return errors.New("cuLaunchKernel: kernel argument is nil")
			}
			pinned.Pin(argument)
		}
		argumentPointer = uintptr(unsafe.Pointer(&arguments[0]))
	}
	result := l.cuLaunchKernel.Call(
		uintptr(function),
		uintptr(grid.X),
		uintptr(grid.Y),
		uintptr(grid.Z),
		uintptr(block.X),
		uintptr(block.Y),
		uintptr(block.Z),
		uintptr(sharedMemoryBytes),
		uintptr(stream),
		argumentPointer,
		0,
	)
	runtime.KeepAlive(arguments)
	if err := l.result("cuLaunchKernel", result); err != nil {
		return err
	}
	l.kernelLaunches.Add(1)
	return nil
}

// DeviceProfile: returns the two device fields a torch.cuda distribution kernel
// needs to size its Philox launch -- SM count and max resident threads per SM.
// These bound the grid so the counter-advance geometry matches PyTorch's.
func (l *Library) DeviceProfile(device Device) (smCount, maxThreadsPerSM int, err error) {
	smCount, err = l.deviceAttribute(device, attributeMultiprocessorCount)
	if err != nil {
		return 0, 0, err
	}
	maxThreadsPerSM, err = l.deviceAttribute(device, attributeMaxThreadsPerMultiproc)
	if err != nil {
		return 0, 0, err
	}
	return smCount, maxThreadsPerSM, nil
}

// CurrentDevice returns the CUDA device bound to the calling thread's current context.
func (l *Library) CurrentDevice() (Device, error) {
	var device Device
	var pinned runtime.Pinner
	pinned.Pin(&device)
	defer pinned.Unpin()
	result := l.cuCtxGetDevice.Call(uintptr(unsafe.Pointer(&device)))
	if err := l.result("cuCtxGetDevice", result); err != nil {
		return 0, err
	}
	return device, nil
}

// ComputeCapability returns the device's compute capability.
func (l *Library) ComputeCapability(device Device) (major, minor int, err error) {
	if major, err = l.deviceAttribute(device, attributeComputeCapabilityMajor); err != nil {
		return 0, 0, err
	}
	minor, err = l.deviceAttribute(device, attributeComputeCapabilityMinor)
	return major, minor, err
}

func (l *Library) deviceAttribute(device Device, attribute int) (int, error) {
	value, err := l.int32Out(l.cuDeviceGetAttribute, uintptr(attribute), uintptr(device))
	return int(value), err
}

// int32Out calls proc with a pinned int32 the driver writes as its first argument, then arguments, and returns the
// value, or zero where the call fails.
func (l *Library) int32Out(proc *dynlib.Proc, arguments ...uintptr) (int32, error) {
	var value int32
	var pinned runtime.Pinner
	pinned.Pin(&value)
	defer pinned.Unpin()
	if err := l.call(proc, append([]uintptr{uintptr(unsafe.Pointer(&value))}, arguments...)...); err != nil {
		return 0, err
	}
	return value, nil
}

// call calls proc with arguments that hold no movable Go pointer, and reports its result.
func (l *Library) call(proc *dynlib.Proc, arguments ...uintptr) error {
	result := proc.Call(arguments...)
	return l.result(proc.Name, result)
}

func (l *Library) result(operation string, value uintptr) error {
	code := int32(value)
	if code == 0 {
		return nil
	}

	err := &ResultError{Operation: operation, Code: code}
	var namePtr uintptr
	var pinned runtime.Pinner
	pinned.Pin(&namePtr)
	defer pinned.Unpin()
	if result := l.cuGetErrorName.Call(uintptr(code), uintptr(unsafe.Pointer(&namePtr))); int32(result) == 0 {
		err.Name = ReadCString(namePtr, cudaDeviceNameBytes)
	}
	var messagePtr uintptr
	pinned.Pin(&messagePtr)
	if result := l.cuGetErrorString.Call(uintptr(code), uintptr(unsafe.Pointer(&messagePtr))); int32(result) == 0 {
		err.Message = ReadCString(messagePtr, 1024)
	}
	return err
}

// ReadCString is a bounded copy of a C string a library owns: the driver's
// error texts, and NVIDIA's Video Effects runtime's (internal/cuda/nvvfx).
func ReadCString(pointer uintptr, limit int) string {
	return dynlib.ReadCString(pointer, limit)
}
