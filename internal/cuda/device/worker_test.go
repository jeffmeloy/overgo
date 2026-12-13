package device

import (
	"context"
	"errors"
	"sync"
	"testing"

	"overgo/internal/testcheck"
)

// cancelAtService cancels a request when the worker checks it after receipt.
type cancelAtService struct {
	context.Context
	cancel context.CancelFunc
}

func (c cancelAtService) Err() error {
	c.cancel()
	return c.Context.Err()
}

func TestCancelledSpinLeavesWorkerAvailable(t *testing.T) {
	t.Parallel()
	worker := testcheck.Must(Start(func() (*State, error) { return &State{}, nil }, func(*State) error { return nil }))(t)
	defer func() { testcheck.NoError(t, worker.Close()) }()
	check := func(err error) {
		t.Helper()
		if !errors.Is(err, context.Canceled) || worker.spinning.Load() {
			t.Fatalf("cancelled wake-up returned %v with spinning=%v, want cancellation and channel service", err, worker.spinning.Load())
		}
		// A handoff to a parked worker would wait forever. Check the mode first.
		called := 0
		run := func(*State) error { called++; return nil }
		testcheck.NoError(t, worker.Do(t.Context(), run))
		testcheck.NoError(t, worker.Cleanup(run))
		testcheck.NoError(t, worker.Spin(t.Context(), false))
		if called != 2 {
			t.Fatalf("Do and Cleanup executed %d calls", called)
		}
	}

	// Keep the worker busy so the cancelled send cannot win the select.
	busy, release := make(chan struct{}), make(chan struct{})
	finished := make(chan error)
	go func() {
		finished <- worker.Cleanup(func(*State) error {
			close(busy)
			<-release
			return nil
		})
	}()
	<-busy
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	err := worker.Spin(ctx, true)
	close(release)
	testcheck.NoError(t, <-finished)
	check(err)

	ctx, cancel = context.WithCancel(t.Context())
	defer cancel()
	check(worker.Spin(cancelAtService{ctx, cancel}, true))
}

func TestWorkerCloseMemoizesShutdownError(t *testing.T) {
	want := errors.New("shutdown failed")
	worker := &Worker{
		stop: make(chan chan error),
		done: make(chan struct{}),
	}
	worker.close = sync.OnceValue(worker.stopAndWait)
	go func() {
		result := <-worker.stop
		result <- want
	}()

	if got := worker.Close(); !errors.Is(got, want) {
		t.Fatalf("first Close() error = %v, want %v", got, want)
	}
	if got := worker.Close(); !errors.Is(got, want) {
		t.Fatalf("second Close() error = %v, want memoized %v", got, want)
	}
}

// TestWorkerHandoffCost checks spinning requests reuse storage without sharing their results.
func TestWorkerHandoffCost(t *testing.T) {
	worker := testcheck.Must(Start(func() (*State, error) { return &State{}, nil }, func(*State) error { return nil }))(t)
	defer func() { testcheck.NoError(t, worker.Close()) }()
	ctx := t.Context()
	testcheck.NoError(t, worker.Spin(ctx, true))
	nothing := func(*State) error { return nil }
	allocations := testing.AllocsPerRun(5, func() {
		testcheck.NoError(t, worker.Do(ctx, nothing))
	})
	if allocations != 0 {
		t.Errorf("a spinning handoff allocates %g objects, want zero", allocations)
	}
	var calls sync.WaitGroup
	for _, want := range []error{nil, errors.New("first caller"), errors.New("second caller")} {
		calls.Go(func() {
			if got := worker.Do(ctx, func(*State) error { return want }); got != want {
				t.Errorf("handoff returned %v, want %v", got, want)
			}
		})
	}
	calls.Wait()
	testcheck.NoError(t, worker.Spin(ctx, false))
	testcheck.NoError(t, worker.Do(ctx, nothing))
}
