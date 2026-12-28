// Package modelswap serves many models from one endpoint by swapping
// which child server runs -- llama-swap is the reference for the
// lifecycle, overgo authorities are the configuration: the store's
// servable catalog says what can run, and one child runs at a time
// because the store's writer lock admits one serving process.
package modelswap

import (
	"context"
	"errors"
	"fmt"
	"log"
	"sync"
	"time"

	"overgo/internal/processcontrol"
)

// Servable names one launchable model: the display name requests
// route by, the on-disk artifact, and its store identity.
type Servable struct {
	Name     string
	Location string
	Model    string
}

// Process is one running child server.
type Process interface {
	// URL is the child's base address.
	URL() string
	// Ready blocks until the child answers health or the context ends.
	Ready(ctx context.Context) error
	// Stop terminates the child.
	Stop() error
	// Exited closes when the child has ended, by itself or stopped.
	Exited() <-chan struct{}
}

// Launcher starts a child server for one servable.
type Launcher interface {
	Launch(ctx context.Context, servable Servable) (Process, error)
}

type upstream struct {
	servable   Servable
	process    Process
	refs       int
	admissions uint64
	// held counts the refs that are subscriptions a page holds open for its own life: they keep the child
	// resident, but a swap does not wait for them.
	held     int
	idleStop *time.Timer
}

// SwapTimes is what each part of a swap cost the request that caused it: the wait for the old child's
// requests to drain, stopping it, launching the new one and its becoming ready. All are zero when the
// child asked for was already running.
type SwapTimes struct {
	// Launched is true for the request that launched a child, whether or not it replaced one.
	Launched                   bool
	Drain, Stop, Launch, Ready time.Duration
}

// String is the swap as a header value: each part in milliseconds.
func (swap SwapTimes) String() string {
	return fmt.Sprintf("drain=%d;stop=%d;launch=%d;ready=%d", swap.Drain.Milliseconds(), swap.Stop.Milliseconds(), swap.Launch.Milliseconds(), swap.Ready.Milliseconds())
}

// Lease is one request's hold on the running child.
type Lease struct {
	// Target is the child's base address.
	Target string
	// Swap is what the swap this request caused cost.
	Swap SwapTimes
	// held and released are guarded by the supervisor's lock.
	held, released bool
	release, hold  func()
}

// Release ends the hold. It may be called more than once.
func (lease *Lease) Release() { lease.release() }

// HoldOpen marks the request as a subscription the page keeps open for as long as it listens: it still
// keeps the child resident, but a swap no longer waits for it to end.
func (lease *Lease) HoldOpen() { lease.hold() }

// Supervisor owns the exclusive child lifecycle: Acquire hands out the
// running child's address for the requested model, swapping when a
// different model is asked for -- in-flight requests on the old child
// drain to their end before it stops, callers for the new
// model queue on the swap, and an idle child past the timeout stops so
// the device frees.
type Supervisor struct {
	mu       sync.Mutex
	drained  *sync.Cond
	launcher Launcher
	idle     time.Duration
	current  *upstream
	// loading is the load outside the lock bringing a child up: the device has room for one.
	loading *pendingLoad
	// unstopped is a child whose Stop failed: it may still hold the device, so no child launches until a Stop of it
	// succeeds, and Close reports it.
	unstopped *upstream
	closed    bool
}

// pendingLoad is one load of a servable, and, once it is over, the refusal it ended in: requests that queued on it take
// that refusal rather than launching the servable again.
type pendingLoad struct {
	servable Servable
	refusal  error
}

// New binds a supervisor to its launcher. A zero idle timeout keeps an
// idle child resident until the next swap or Close.
func New(launcher Launcher, idle time.Duration) (*Supervisor, error) {
	if launcher == nil {
		return nil, errors.New("model swap: a launcher is required")
	}
	supervisor := &Supervisor{launcher: launcher, idle: idle}
	supervisor.drained = sync.NewCond(&supervisor.mu)
	return supervisor, nil
}

// Acquire returns the lease on the running child for the servable,
// launching or swapping as needed, which the caller MUST release when its
// request completes: releases drive draining and the idle clock. Callers
// block while a different model drains and starts, and queue behind a load
// in progress. A child that has exited is launched again.
func (s *Supervisor) Acquire(ctx context.Context, servable Servable) (*Lease, error) {
	if ctx == nil {
		return nil, errors.New("model swap: nil acquire context")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	wake := context.AfterFunc(ctx, func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.drained.Broadcast()
	})
	defer wake()
	var swap SwapTimes
	var queued *pendingLoad
	draining := time.Now()
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if s.closed {
			return nil, errors.New("model swap: supervisor is closed")
		}
		// The refusal of the load this request queued on is read first: a newer load begun before it woke is not the
		// one it waited on.
		if queued != nil && queued.servable == servable {
			if queued.refusal != nil {
				return nil, queued.refusal
			}
		}
		if s.loading != nil {
			queued = s.loading
			s.drained.Wait()
			continue
		}
		s.dropExitedLocked()
		if err := s.stopUnstoppedLocked(); err != nil {
			return nil, err
		}
		if s.current != nil && s.current.servable == servable {
			return s.leaseLocked(swap), nil
		}
		if s.current == nil {
			break
		}
		// A different model is running: wait for its in-flight requests to end, each when its requester ends it, then
		// stop it and fall through to launch. No clock cuts a request short: a 15-second grace had stopped the old child
		// under a local stream still answering (no-clocks/local-serving). The streams that declare themselves held open
		// (the workbench's activity stream, open for the page's life) are not waited for at all.
		if s.current.refs-s.current.held > 0 {
			s.drained.Wait()
			continue
		}
		idle, err := s.checkIdleLocked(ctx, s.current)
		if err != nil {
			return nil, err
		}
		if !idle {
			continue
		}
		swap.Drain = time.Since(draining)
		stopping := time.Now()
		err = s.stopCurrentLocked()
		swap.Stop = time.Since(stopping)
		if err != nil {
			return nil, err
		}
		break
	}
	swap.Launched = true
	pending := &pendingLoad{servable: servable}
	s.loading = pending
	s.mu.Unlock()
	process, err := s.load(ctx, servable, &swap)
	s.mu.Lock()
	s.loading = nil
	s.drained.Broadcast()
	if err != nil {
		// A load its own request gave up on refused nothing: a request that queued on it launches its own.
		if ctx.Err() == nil {
			pending.refusal = err
		}
		return nil, err
	}
	if s.closed {
		s.unstopped = &upstream{servable: servable, process: process}
		return nil, errors.Join(errors.New("model swap: supervisor is closed"), s.stopUnstoppedLocked())
	}
	s.current = &upstream{servable: servable, process: process}
	return s.leaseLocked(swap), nil
}

// load brings a child up outside the lock, so Status answers through a load that can take minutes.
func (s *Supervisor) load(ctx context.Context, servable Servable, swap *SwapTimes) (Process, error) {
	launching := time.Now()
	process, err := s.launcher.Launch(ctx, servable)
	if err != nil {
		return nil, fmt.Errorf("model swap: launch %q: %w", servable.Name, err)
	}
	swap.Launch = time.Since(launching)
	readying := time.Now()
	if err := process.Ready(ctx); err != nil {
		err = fmt.Errorf("model swap: %q did not become ready: %w", servable.Name, err)
		// Stopped outside the lock, as it loaded; one that refuses to stop is kept.
		if stopErr := process.Stop(); stopErr != nil {
			s.mu.Lock()
			s.unstopped = &upstream{servable: servable, process: process}
			s.mu.Unlock()
			err = errors.Join(err, fmt.Errorf("model swap: %q did not stop: %w", servable.Name, stopErr))
		}
		return nil, err
	}
	swap.Ready = time.Since(readying)
	return process, nil
}

// dropExitedLocked lets go of a child that has ended, whose address answers nothing: a device fault no longer needs a
// restart by hand or a different model to clear.
func (s *Supervisor) dropExitedLocked() {
	if s.current == nil {
		return
	}
	select {
	case <-s.current.process.Exited():
		// A child that refuses to stop even so is kept, and the next acquire stops it again.
		_ = s.stopCurrentLocked()
	default:
	}
}

// leaseLocked retains the running child for one request and hands back its lease.
func (s *Supervisor) leaseLocked(swap SwapTimes) *Lease {
	owner := s.current
	lease := &Lease{Target: s.retainLocked(), Swap: swap}
	lease.release = s.releaseFunc(owner, lease)
	lease.hold = s.holdFunc(owner, lease)
	return lease
}

// Status reports the running child, or the one a load is bringing up, if any: a request with no model of its own queues
// on a load rather than reaching the idle shell.
func (s *Supervisor) Status() (Servable, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.loading != nil {
		return s.loading.servable, true
	}
	s.dropExitedLocked()
	if s.current == nil {
		return Servable{}, false
	}
	return s.current.servable, true
}

// Close stops the child and refuses further acquires. A child that does not stop is named in its error.
func (s *Supervisor) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closed = true
	s.drained.Broadcast()
	return s.stopCurrentLocked()
}

func (s *Supervisor) retainLocked() string {
	s.current.admissions++
	s.current.refs++
	if s.current.idleStop != nil {
		s.current.idleStop.Stop()
		s.current.idleStop = nil
	}
	return s.current.process.URL()
}

// releaseFunc returns the one-shot release for a specific upstream:
// a release after that upstream was already swapped away is a no-op,
// so a slow caller cannot decrement the NEXT model's requests.
func (s *Supervisor) releaseFunc(owner *upstream, lease *Lease) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			s.mu.Lock()
			defer s.mu.Unlock()
			lease.released = true
			if s.current != owner {
				return
			}
			owner.refs--
			if lease.held {
				owner.held--
			}
			// A swap waits only for the requests that are not held open, so it wakes when the last of those ends.
			if owner.refs-owner.held == 0 {
				s.drained.Broadcast()
			}
			if owner.refs > 0 {
				return
			}
			if s.idle > 0 {
				owner.idleStop = time.AfterFunc(s.idle, func() { s.stopIfIdle(owner) })
			}
		})
	}
}

// holdFunc returns the hold-open for a lease on a specific upstream: it moves the
// lease's ref from the ones a swap waits for to the ones it does not, and wakes a
// drain that was waiting on it. A hold after the release, or after the upstream
// was swapped away, does nothing.
func (s *Supervisor) holdFunc(owner *upstream, lease *Lease) func() {
	return func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.current != owner || lease.released || lease.held {
			return
		}
		lease.held = true
		owner.held++
		s.drained.Broadcast()
	}
}

// Check outside the lock so other requests can inspect or cancel a job.
// A request that started and finished during the check may itself have
// submitted work. Discard the result even when the ref count is unchanged.
func (s *Supervisor) checkIdleLocked(ctx context.Context, owner *upstream) (bool, error) {
	checker, ok := owner.process.(interface{ CheckIdle(context.Context) error })
	if !ok {
		return true, nil
	}
	generation := owner.admissions
	s.mu.Unlock()
	err := checker.CheckIdle(ctx)
	s.mu.Lock()
	if ctx.Err() != nil {
		return false, ctx.Err()
	}
	if s.current != owner || owner.admissions != generation {
		return false, nil
	}
	return err == nil, err
}

// stopIfIdle stops the upstream only when it is still current and
// still unreferenced: an acquire between the timer firing and the lock
// keeps the child alive.
func (s *Supervisor) stopIfIdle(owner *upstream) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.current != owner || owner.refs > 0 {
		return
	}
	idle, err := s.checkIdleLocked(context.Background(), owner)
	if err != nil {
		if !errors.Is(err, processcontrol.ErrResourceBusy) {
			log.Printf("model swap: retaining %q after idle check: %v", owner.servable.Name, err)
		}
		owner.idleStop = time.AfterFunc(s.idle, func() { s.stopIfIdle(owner) })
		return
	}
	if !idle {
		return
	}
	// A child that refuses to stop is kept, and the next acquire or Close stops it again.
	_ = s.stopCurrentLocked()
}

// stopCurrentLocked stops the running child, and one an earlier Stop left running.
func (s *Supervisor) stopCurrentLocked() error {
	if s.current != nil {
		if s.current.idleStop != nil {
			s.current.idleStop.Stop()
		}
		s.unstopped, s.current = s.current, nil
	}
	return s.stopUnstoppedLocked()
}

// stopUnstoppedLocked stops the child a Stop left running, which is then let go; one that refuses again is kept.
func (s *Supervisor) stopUnstoppedLocked() error {
	if s.unstopped == nil {
		return nil
	}
	if err := s.unstopped.process.Stop(); err != nil {
		return fmt.Errorf("model swap: %q did not stop: %w", s.unstopped.servable.Name, err)
	}
	s.unstopped = nil
	return nil
}
