package device

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"

	"overgo/internal/cuda/driver"
	"overgo/internal/devicestats"
)

// State: contains resources that are valid only on Worker's locked OS thread
type State struct {
	Driver  *driver.Library
	Device  driver.Device
	Context driver.Context
	Stream  driver.Stream
	// Trace: optional launch recorder; launch sites append their
	// configuration and skip device work while Trace.Probe is set.
	Trace *LaunchTrace
	// Profile, where set, times each kernel launched on Stream (LaunchProfile); nil, as in serving, times nothing.
	Profile *LaunchProfile
}

type request struct {
	ctx      context.Context
	function func(*State) error
	result   chan error
}

// Worker: owns one CUDA context and serializes access to it on locked OS
// thread
type Worker struct {
	requests chan request
	stop     chan chan error
	done     chan struct{}
	close    func() error
	// handing admits one caller through completion and keeps Spin from switching modes
	// during a handoff. Setting handed publishes function, clearing it publishes result.
	spinning atomic.Bool
	handing  sync.Mutex
	handed   atomic.Bool
	function func(*State) error
	result   error
	// ledger and stream are the opened State's driver library and compute stream, set once before Start returns: an
	// accounting read (MemoryStats, ExecutionStats) takes them on the caller's thread.
	ledger *driver.Library
	stream driver.Stream
}

// workerPolls is the polls of handed a spinning worker, or a caller waiting on its request, makes between looks at
// its channels.
const workerPolls = 1 << 8

// New: starts CUDA worker for device ordinal
func New(ordinal int) (*Worker, error) {
	return Start(func() (*State, error) { return initialize(ordinal) }, shutdown)
}

// Start runs a worker on a thread of its own: open makes the State its requests run with, and stop ends it as the
// worker closes. A host worker (hostworker) opens an empty State, so a test drives a worker's callers without a card.
func Start(open func() (*State, error), stop func(*State) error) (*Worker, error) {
	worker := &Worker{
		requests: make(chan request),
		stop:     make(chan chan error),
		done:     make(chan struct{}),
	}
	worker.close = sync.OnceValue(worker.stopAndWait)
	initialized := make(chan error, 1)
	go worker.run(open, stop, initialized)
	if err := <-initialized; err != nil {
		<-worker.done
		return nil, err
	}
	return worker, nil
}

// Do: executes function on worker's locked CUDA thread
func (w *Worker) Do(ctx context.Context, function func(*State) error) error {
	if function == nil {
		return errors.New("CUDA worker: nil function")
	}
	if w.spinning.Load() {
		if err := ctx.Err(); err != nil {
			return err
		}
		w.handing.Lock()
		if w.spinning.Load() {
			defer func() {
				w.function, w.result = nil, nil
				w.handing.Unlock()
			}()
			w.function = function
			w.handed.Store(true)
			for polls := 1; w.handed.Load(); polls++ {
				if polls%workerPolls == 0 {
					select {
					case <-w.done:
						return errors.New("CUDA worker closed before request completed")
					default:
					}
				}
			}
			return w.result
		}
		w.handing.Unlock()
	}
	result := make(chan error, 1)
	req := request{ctx: ctx, function: function, result: result}
	select {
	case w.requests <- req:
	case <-ctx.Done():
		return ctx.Err()
	case <-w.done:
		return errors.New("CUDA worker is closed")
	}
	select {
	case err := <-result:
		return err
	case <-w.done:
		return errors.New("CUDA worker closed before request completed")
	}
}

// Cleanup runs function on the worker's thread whatever the caller's context says: a release or close is how device
// memory, a module or a stream returns, and one a cancelled request skipped held it until the process ended (SQA-782).
// Every release and close goes through it, so none can be handed a context that cancels it.
func (w *Worker) Cleanup(function func(*State) error) error {
	return w.Do(context.Background(), function)
}

// Spin starts or stops the worker polling for requests in place of waiting on its channel, as a decode loop's host
// thread calls the driver itself (Strata's verify): a request then reaches the worker and its answer the caller
// without either waiting for its thread to be woken, about 10 to 40 us a call, several a decode window. A spinning
// worker holds a processor; the caller stops it once its loop ends.
func (w *Worker) Spin(ctx context.Context, on bool) error {
	if !on {
		w.handing.Lock()
		w.spinning.Store(false)
		w.handing.Unlock()
		return nil
	}
	if w.spinning.Load() {
		return nil
	}
	// Only the awake worker can invite handoffs. A cancelled request can
	// leave it waiting on requests, where it cannot see handed.
	return w.Do(ctx, func(*State) error {
		w.spinning.Store(true)
		return nil
	})
}

// Close synchronizes and destroys worker's CUDA resources
func (w *Worker) Close() error {
	return w.close()
}

func (w *Worker) stopAndWait() error {
	result := make(chan error, 1)
	select {
	case w.stop <- result:
		return <-result
	case <-w.done:
		return nil
	}
}

// MemoryStats is the worker's allocation ledger (driver.Library.MemoryStats). An accounting read takes no context and
// no turn of the worker's thread: the ledger is the driver library's own state behind its own lock, read on the
// caller's thread, so no cancelled request can fail it and no busy or hung card can block it. A request's context had
// failed every read taken after its request ended, and a runtime's peak with it. A closed worker reads none.
func (w *Worker) MemoryStats() (devicestats.MemoryStats, error) {
	return accountingRead(w, (*driver.Library).MemoryStats)
}

// ExecutionStats is the worker's launch, copy and synchronization counters (driver.Library.ExecutionStats), its
// compute stream's synchronizations among them: an accounting read, taken as MemoryStats is.
func (w *Worker) ExecutionStats() (devicestats.ExecutionStats, error) {
	return accountingRead(w, func(ledger *driver.Library) devicestats.ExecutionStats {
		result := ledger.ExecutionStats()
		if ledger != nil {
			// A host worker (hostworker) opens no driver library, and counts nothing.
			result.ComputeStreamSynchronizations = ledger.StreamSynchronizations(w.stream)
		}
		return result
	})
}

// ResetPeakBytes lowers the worker's allocation high-water to its live bytes (driver.Library.ResetPeakBytes), so a
// caller reads the peak of one bounded phase, and returns the ledger of the phase it ends: an accounting write, taken
// as MemoryStats is, on the ledger's own lock.
func (w *Worker) ResetPeakBytes() (devicestats.MemoryStats, error) {
	return accountingRead(w, (*driver.Library).ResetPeakBytes)
}

// accountingRead takes read of the worker's ledger on the caller's thread, refused once the worker is closed.
func accountingRead[T any](w *Worker, read func(*driver.Library) T) (T, error) {
	var none T
	if w == nil {
		return none, errors.New("CUDA worker is closed")
	}
	select {
	case <-w.done:
		return none, errors.New("CUDA worker is closed")
	default:
		return read(w.ledger), nil
	}
}

func (w *Worker) run(open func() (*State, error), stop func(*State) error, initialized chan<- error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	defer close(w.done)

	state, err := open()
	if err != nil {
		initialized <- err
		return
	}
	w.ledger, w.stream = state.Driver, state.Stream
	initialized <- nil

	serve := func(req request) {
		if err := req.ctx.Err(); err != nil {
			req.result <- err
			return
		}
		req.result <- callSafely(req.function, state)
	}
	for polls := 1; ; polls++ {
		// A spinning worker runs what is handed to it, and looks at its channels now and then; it runs a request still
		// handed over before it stops.
		if w.spinning.Load() {
			if w.handed.Load() {
				w.result = callSafely(w.function, state)
				w.handed.Store(false)
				continue
			}
			if polls%workerPolls != 0 {
				continue
			}
			select {
			case req := <-w.requests:
				serve(req)
			case result := <-w.stop:
				result <- stop(state)
				return
			default:
			}
			continue
		}
		select {
		case req := <-w.requests:
			serve(req)
		case result := <-w.stop:
			result <- stop(state)
			return
		}
	}
}

func initialize(ordinal int) (*State, error) {
	lib, err := driver.Open()
	if err != nil {
		return nil, err
	}
	fail := func(cause error) (*State, error) {
		return nil, errors.Join(cause, lib.Close())
	}
	if err := lib.Init(); err != nil {
		return fail(err)
	}
	device, err := lib.Device(ordinal)
	if err != nil {
		return fail(err)
	}
	cudaContext, err := lib.ContextCreate(device, 0)
	if err != nil {
		return fail(err)
	}
	if err := lib.ContextSetCurrent(cudaContext); err != nil {
		return fail(errors.Join(err, lib.ContextDestroy(cudaContext)))
	}
	stream, err := lib.StreamCreate(0)
	if err != nil {
		return fail(errors.Join(err, lib.ContextDestroy(cudaContext)))
	}
	return &State{
		Driver:  lib,
		Device:  device,
		Context: cudaContext,
		Stream:  stream,
	}, nil
}

func shutdown(state *State) error {
	var errs []error
	if err := state.Driver.StreamSynchronize(state.Stream); err != nil {
		errs = append(errs, err)
	}
	if err := state.Driver.StreamDestroy(state.Stream); err != nil {
		errs = append(errs, err)
	}
	if err := state.Driver.ContextDestroy(state.Context); err != nil {
		errs = append(errs, err)
	}
	if err := state.Driver.Close(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

func callSafely(function func(*State) error, state *State) (err error) {
	defer func() {
		if value := recover(); value != nil {
			err = fmt.Errorf("panic in CUDA worker request: %v", value)
		}
	}()
	return function(state)
}
